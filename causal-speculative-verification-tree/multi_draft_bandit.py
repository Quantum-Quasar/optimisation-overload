"""SpecBandit-Router: Zero-Overhead Discounted-UCB Multi-Draft Ensemble Router
+ Heterogeneous Mixed-Stream (Code / Math / Prose) Simulator.

Models piecewise-stationary mixed token-entropy streams where:
  - Domain switches between Code, Math, and Prose spans.
  - Entropy switches between deterministic boilerplate (alpha_1 ~ 0.92-0.96)
    and high-entropy branching (alpha_1 ~ 0.42-0.48, p_2 > p_1^2).
  - M = 3 specialized draft heads (`code`, `math`, `prose`) compete against
    a single general draft head (`general`) and a parallel all-M ensemble.

`SpecBanditRouter` uses Discounted-UCB (D-UCB) with an abrupt change-point
drop detector to select EXACTLY ONE draft head per step (1x draft latency,
zero extra neural forward passes), paired with `EntropyMorph-SpecTree` to
morph tree width/depth/budget on the fly while preserving exact TVD = 0.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple
import numpy as np

from entropy_morph import (
    H100_SXM5,
    LLAMA3_70B,
    HardwareSpec,
    ModelSpec,
    OnlineEntropyEstimator,
    draft_step_latency_ms,
    morph_optimal_tree_hardware_aware,
    target_verify_latency_ms,
)
from tree_verification import SpecTree, make_chain_tree, make_static_wide_tree


@dataclass(frozen=True)
class RegimeProfile:
    name: str
    domain: str               # "code" | "math" | "prose"
    entropy_nats: float       # Mean token entropy H_t
    # Rank-acceptance vectors p_1..p_8 for each draft head
    head_probs: Dict[str, Tuple[float, ...]]


REGIMES: Dict[str, RegimeProfile] = {
    "code_boilerplate": RegimeProfile(
        name="code_boilerplate",
        domain="code",
        entropy_nats=0.18,
        head_probs={
            "code":    (0.96, 0.025, 0.008, 0.003, 0.001, 0.0005, 0.0002, 0.0001),
            "math":    (0.56, 0.16,  0.08,  0.04,  0.02,  0.01,   0.005,  0.002),
            "prose":   (0.48, 0.17,  0.09,  0.05,  0.025, 0.012,  0.006,  0.003),
            "general": (0.78, 0.10,  0.05,  0.025, 0.012, 0.006,  0.003,  0.001),
        },
    ),
    "code_branching": RegimeProfile(
        name="code_branching",
        domain="code",
        entropy_nats=1.75,
        head_probs={
            "code":    (0.48, 0.27, 0.13, 0.06, 0.03, 0.015, 0.007, 0.003),
            "math":    (0.36, 0.20, 0.11, 0.06, 0.03, 0.015, 0.007, 0.003),
            "prose":   (0.34, 0.19, 0.10, 0.05, 0.03, 0.015, 0.007, 0.003),
            "general": (0.40, 0.22, 0.11, 0.05, 0.025, 0.012, 0.006, 0.003),
        },
    ),
    "math_algebra": RegimeProfile(
        name="math_algebra",
        domain="math",
        entropy_nats=0.25,
        head_probs={
            "code":    (0.52, 0.17, 0.09, 0.05, 0.025, 0.012, 0.006, 0.003),
            "math":    (0.95, 0.03, 0.01, 0.004, 0.002, 0.001, 0.0005, 0.0002),
            "prose":   (0.46, 0.17, 0.09, 0.05, 0.025, 0.012, 0.006, 0.003),
            "general": (0.76, 0.11, 0.05, 0.025, 0.012, 0.006, 0.003, 0.001),
        },
    ),
    "math_proof_branch": RegimeProfile(
        name="math_proof_branch",
        domain="math",
        entropy_nats=1.85,
        head_probs={
            "code":    (0.34, 0.19, 0.10, 0.05, 0.025, 0.012, 0.006, 0.003),
            "math":    (0.45, 0.28, 0.14, 0.07, 0.03,  0.015, 0.007, 0.003),
            "prose":   (0.32, 0.18, 0.10, 0.05, 0.025, 0.012, 0.006, 0.003),
            "general": (0.38, 0.22, 0.11, 0.05, 0.025, 0.012, 0.006, 0.003),
        },
    ),
    "prose_fluent": RegimeProfile(
        name="prose_fluent",
        domain="prose",
        entropy_nats=0.42,
        head_probs={
            "code":    (0.44, 0.17, 0.09, 0.05, 0.025, 0.012, 0.006, 0.003),
            "math":    (0.46, 0.17, 0.09, 0.05, 0.025, 0.012, 0.006, 0.003),
            "prose":   (0.92, 0.045, 0.018, 0.008, 0.004, 0.002, 0.001, 0.0005),
            "general": (0.75, 0.11, 0.05, 0.025, 0.012, 0.006, 0.003, 0.001),
        },
    ),
    "prose_creative": RegimeProfile(
        name="prose_creative",
        domain="prose",
        entropy_nats=2.05,
        head_probs={
            "code":    (0.28, 0.18, 0.11, 0.06, 0.03, 0.015, 0.007, 0.003),
            "math":    (0.30, 0.18, 0.11, 0.06, 0.03, 0.015, 0.007, 0.003),
            "prose":   (0.42, 0.27, 0.15, 0.08, 0.04, 0.02,  0.01,  0.005),
            "general": (0.35, 0.21, 0.12, 0.06, 0.03, 0.015, 0.007, 0.003),
        },
    ),
}

SPECIALIZED_HEADS: Tuple[str, ...] = ("code", "math", "prose")


def build_mixed_stream(n_steps: int = 360, segment_len: int = 30) -> List[RegimeProfile]:
    """Deterministic piecewise-stationary mixed stream alternating code/math/prose & low/high entropy."""
    order = [
        "code_boilerplate",
        "code_branching",
        "math_algebra",
        "math_proof_branch",
        "prose_fluent",
        "prose_creative",
        "code_boilerplate",
        "prose_creative",
        "math_algebra",
        "code_branching",
        "prose_fluent",
        "math_proof_branch",
    ]
    stream: List[RegimeProfile] = []
    idx = 0
    while len(stream) < n_steps:
        reg = REGIMES[order[idx % len(order)]]
        for _ in range(min(segment_len, n_steps - len(stream))):
            stream.append(reg)
        idx += 1
    return stream


class SpecBanditRouter:
    """Zero-overhead Discounted-UCB + Change-Point Multi-Draft Bandit Router.

    Selects exactly ONE draft head m_t in {0..M-1} per verification step using:
      1. Discounted counts N_t(m) and discounted rewards X_t(m) (forgetting factor gamma).
      2. Abrupt drop detector: if observed reward drops below `drop_ratio * running_mean`,
         applies a fast discount shock so the router switches heads within 2-3 steps.
      3. Per-head OnlineEntropyEstimator tracking each head's local rank acceptance vector.
    """

    def __init__(
        self,
        heads: Sequence[str] = SPECIALIZED_HEADS,
        discount: float = 0.78,
        ucb_c: float = 0.28,
        drop_ratio: float = 0.65,
    ) -> None:
        self.heads = list(heads)
        self.m = len(self.heads)
        self.discount = discount
        self.ucb_c = ucb_c
        self.drop_ratio = drop_ratio

        self.disc_counts = np.zeros(self.m, dtype=np.float64)
        self.disc_rewards = np.zeros(self.m, dtype=np.float64)
        self.ewma_reward = np.zeros(self.m, dtype=np.float64)
        self.estimators = {h: OnlineEntropyEstimator(ewma_alpha=0.55) for h in self.heads}
        self.t = 0

    def select_head(self) -> int:
        """Select exactly 1 draft head index (O(M) scalar ops, zero neural overhead)."""
        self.t += 1
        # Initial round-robin warm-up
        for i in range(self.m):
            if self.disc_counts[i] < 1e-9:
                return i

        total_n = float(np.sum(self.disc_counts))
        log_n = math.log(max(total_n, 1.0) + 1.0)
        best_i = 0
        best_score = -1e30
        for i in range(self.m):
            mean_r = self.disc_rewards[i] / max(self.disc_counts[i], 1e-9)
            bonus = self.ucb_c * math.sqrt(log_n / max(self.disc_counts[i], 1e-9))
            score = mean_r + bonus
            if score > best_score:
                best_score = score
                best_i = i
        return best_i

    def update(
        self,
        head_idx: int,
        reward_tps_norm: float,
        observed_rank_probs: Sequence[float],
        observed_entropy: float,
    ) -> None:
        """Update discounted bandit statistics and per-head entropy estimator."""
        # Detect abrupt regime shift (drop in reward for currently active arm)
        if self.disc_counts[head_idx] > 1.2 and reward_tps_norm < self.drop_ratio * self.ewma_reward[head_idx]:
            # Fast forgetting shock on regime change
            self.disc_counts *= 0.25
            self.disc_rewards *= 0.25

        self.disc_counts *= self.discount
        self.disc_rewards *= self.discount
        self.disc_counts[head_idx] += 1.0
        self.disc_rewards[head_idx] += reward_tps_norm
        if self.ewma_reward[head_idx] == 0.0:
            self.ewma_reward[head_idx] = reward_tps_norm
        else:
            self.ewma_reward[head_idx] = 0.6 * self.ewma_reward[head_idx] + 0.4 * reward_tps_norm

        head_name = self.heads[head_idx]
        self.estimators[head_name].update(observed_rank_probs, observed_entropy)


@dataclass
class StreamEvalResult:
    policy_name: str
    batch_size: int
    total_tokens: float
    total_time_ms: float
    tps_per_seq: float
    total_tps: float
    speedup_vs_ar: float
    mean_accepted_per_step: float
    mean_budget: float
    mean_depth: float
    head_accuracy: float
    per_regime_tps: Dict[str, float]


def evaluate_policy_on_stream(
    policy: str,
    stream: Sequence[RegimeProfile],
    hw: HardwareSpec = H100_SXM5,
    model: ModelSpec = LLAMA3_70B,
    batch_size: int = 8,
    max_budget: int = 32,
    max_depth: int = 16,
    prefix_len: int = 2048,
    tp: int = 4,
) -> StreamEvalResult:
    """Deterministically evaluate a speculative decoding policy on a mixed entropy stream."""
    # Precompute AR baseline per-step latency
    t_ver_ar = target_verify_latency_ms(hw, model, batch_size, 1, prefix_len, tp)
    ar_tps_seq = 1.0 / (t_ver_ar * 1e-3)

    # Precompute stationary general-draft Sequoia tree (calibrated to stream-average probs)
    avg_gen_probs = np.mean([np.array(r.head_probs["general"]) for r in stream], axis=0)
    static_sequoia_res = morph_optimal_tree_hardware_aware(
        avg_gen_probs, hw, model, batch_size, max_budget=max_budget, max_depth=max_depth, prefix_len=prefix_len, tp=tp
    )

    # Static wide tree (Dead End 1): N=16, D=2, W=8
    static_wide_tree = make_static_wide_tree(n_nodes=16, max_depth=2, branch_factor=8)
    t_ver_wide = target_verify_latency_ms(hw, model, batch_size, static_wide_tree.size, prefix_len, tp)
    t_draft_wide = draft_step_latency_ms(hw, batch_size, static_wide_tree.max_depth, 1, tp=tp)

    # Static deep chain (Dead End 2): N=16, D=15, W=1
    static_chain_tree = make_chain_tree(n_nodes=16)
    t_ver_chain = target_verify_latency_ms(hw, model, batch_size, static_chain_tree.size, prefix_len, tp)
    t_draft_chain = draft_step_latency_ms(hw, batch_size, static_chain_tree.max_depth, 1, tp=tp)

    router = SpecBanditRouter(SPECIALIZED_HEADS)
    single_gen_est = OnlineEntropyEstimator(ewma_alpha=0.55)

    # Cache morphing results by quantized rank-prob tuple to keep evaluation fast (<1s)
    morph_cache: Dict[Tuple[int, ...], object] = {}

    def cached_morph(probs: Sequence[float], n_active: int = 1):
        key = (n_active,) + tuple(int(round(p * 50.0)) for p in probs[:6])
        if key not in morph_cache:
            morph_cache[key] = morph_optimal_tree_hardware_aware(
                probs,
                hw,
                model,
                batch_size,
                max_budget=max_budget,
                max_depth=max_depth,
                prefix_len=prefix_len,
                tp=tp,
                n_active_draft_models=n_active,
            )
        return morph_cache[key]

    total_tokens = 0.0
    total_time_ms = 0.0
    total_budget = 0.0
    total_depth = 0.0
    correct_head_steps = 0
    reg_tokens: Dict[str, float] = {}
    reg_time: Dict[str, float] = {}

    for reg in stream:
        oracle_head = reg.domain  # best specialized head matches domain

        if policy == "autoregressive":
            exp_tok = 1.0
            step_ms = t_ver_ar
            budget = 1
            depth = 0
            chosen_head = "none"

        elif policy == "static_sequoia_general":
            tree = static_sequoia_res.tree
            exp_tok = tree.expected_accepted_tokens(reg.head_probs["general"])
            step_ms = static_sequoia_res.t_draft_ms + static_sequoia_res.t_ver_ms
            budget = tree.size
            depth = tree.max_depth
            chosen_head = "general"

        elif policy == "static_wide_dead_end":
            # Static wide tree (D=2, N=16) using general draft head
            exp_tok = static_wide_tree.expected_accepted_tokens(reg.head_probs["general"])
            step_ms = t_draft_wide + t_ver_wide
            budget = static_wide_tree.size
            depth = static_wide_tree.max_depth
            chosen_head = "general"

        elif policy == "static_deep_chain_dead_end":
            # Static deep chain (D=15, N=16) using general draft head
            exp_tok = static_chain_tree.expected_accepted_tokens(reg.head_probs["general"])
            step_ms = t_draft_chain + t_ver_chain
            budget = static_chain_tree.size
            depth = static_chain_tree.max_depth
            chosen_head = "general"

        elif policy == "parallel_all_m_dead_end":
            # Runs ALL M=3 specialized heads every step (3x draft latency!), picking best output
            m_res = cached_morph(reg.head_probs[oracle_head], n_active=len(SPECIALIZED_HEADS))
            exp_tok = m_res.tree.expected_accepted_tokens(reg.head_probs[oracle_head])
            step_ms = m_res.t_draft_ms + m_res.t_ver_ms
            budget = m_res.budget
            depth = m_res.depth
            chosen_head = oracle_head

        elif policy == "entropy_morph_single_general":
            m_res = cached_morph(single_gen_est.probs, n_active=1)
            exp_tok = m_res.tree.expected_accepted_tokens(reg.head_probs["general"])
            step_ms = m_res.t_draft_ms + m_res.t_ver_ms
            budget = m_res.budget
            depth = m_res.depth
            chosen_head = "general"
            single_gen_est.update(reg.head_probs["general"], reg.entropy_nats)

        elif policy == "entropy_morph_spec_bandit":
            h_idx = router.select_head()
            chosen_head = SPECIALIZED_HEADS[h_idx]
            est_probs = router.estimators[chosen_head].probs
            m_res = cached_morph(est_probs, n_active=1)
            true_probs = reg.head_probs[chosen_head]
            exp_tok = m_res.tree.expected_accepted_tokens(true_probs)
            step_ms = m_res.t_draft_ms + m_res.t_ver_ms
            budget = m_res.budget
            depth = m_res.depth
            # Normalized reward = speedup over AR (dimensionless, ~[0.5, 6.0])
            step_tps = exp_tok / (step_ms * 1e-3)
            router.update(h_idx, step_tps / ar_tps_seq, true_probs, reg.entropy_nats)

        elif policy == "oracle_upper_bound":
            m_res = cached_morph(reg.head_probs[oracle_head], n_active=1)
            exp_tok = m_res.tree.expected_accepted_tokens(reg.head_probs[oracle_head])
            step_ms = m_res.t_draft_ms + m_res.t_ver_ms
            budget = m_res.budget
            depth = m_res.depth
            chosen_head = oracle_head

        else:
            raise ValueError(f"Unknown policy: {policy}")

        total_tokens += exp_tok
        total_time_ms += step_ms
        total_budget += budget
        total_depth += depth
        if chosen_head == oracle_head:
            correct_head_steps += 1
        reg_tokens[reg.name] = reg_tokens.get(reg.name, 0.0) + exp_tok
        reg_time[reg.name] = reg_time.get(reg.name, 0.0) + step_ms

    n = len(stream)
    tps_per_seq = total_tokens / (total_time_ms * 1e-3)
    per_regime_tps = {k: reg_tokens[k] / (reg_time[k] * 1e-3) for k in reg_tokens}

    return StreamEvalResult(
        policy_name=policy,
        batch_size=batch_size,
        total_tokens=total_tokens,
        total_time_ms=total_time_ms,
        tps_per_seq=tps_per_seq,
        total_tps=batch_size * tps_per_seq,
        speedup_vs_ar=tps_per_seq / ar_tps_seq,
        mean_accepted_per_step=total_tokens / n,
        mean_budget=total_budget / n,
        mean_depth=total_depth / n,
        head_accuracy=correct_head_steps / n,
        per_regime_tps=per_regime_tps,
    )
