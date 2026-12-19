"""Wave 59 Lab 5: Memory-Budget-Constrained Speculative Tree Pruning.

Models high-concurrency tree-structured speculative decoding under a strict GPU
KV-cache block budget. Evaluates Lagrange-Budget-TreePruner and
PressureAware-Hysteresis-WidthCap against Static-FullTree-NoBudgetGuard,
Hard-Cutoff-SpecDisable-75pct, and NoSpec-AR-Baseline.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class TreeBudgetConfig:
    n_steps: int = 800
    n_sessions: int = 48
    kv_budget_blocks: int = 96000     # Total GPU KV-cache token blocks
    max_tree_width: int = 32          # Max speculative tree nodes per session
    base_step_ms: float = 16.0        # Base target verification step latency (ms)
    tree_node_ms: float = 0.0045      # Incremental compute per extra tree node (ms)
    oom_recompute_penalty_ms: float = 42.0  # Preemption + KV swap/recompute stall on OOM
    ctx_min: int = 1000
    ctx_max: int = 2350


@dataclass(frozen=True)
class SessionState:
    session_id: int
    gain_coeff: float    # Concave tree acceptance slope (high for code/JSON, lower for prose)
    beta: float          # Tree branching efficiency
    ctx_len: int


@dataclass(frozen=True)
class TreeBudgetMetrics:
    policy: str
    goodput_tok_per_s: float
    speedup_vs_ar_x: float
    oom_events: int
    preemptions_total: int
    mean_tree_width: float
    mean_kv_util_pct: float
    p99_step_ms: float
    spec_efficiency_pct: float


def expected_accepted(gain: float, beta: float, width: int) -> float:
    """Concave expected accepted tokens per step as a function of tree width w >= 1.

    At w=1 (AR, no speculation), returns exactly 1.0 token.
    For w > 1, E[acc(w)] = 1 + gain * ln(1 + beta * (w - 1)), strictly increasing & concave.
    """
    if width <= 1:
        return 1.0
    return 1.0 + gain * math.log(1.0 + beta * (width - 1))


def allocate_lagrange_tree_widths(
    sessions: Sequence[SessionState],
    free_kv_blocks: int,
    max_width: int,
) -> List[int]:
    """Exact discrete marginal-utility water-filling for concave tree acceptance curves.

    Maximizes sum_i E[acc_i(w_i)] subject to sum_i w_i <= free_kv_blocks and 1 <= w_i <= max_width.
    """
    n = len(sessions)
    # Every session needs at least w_i = 1 (base AR token)
    widths = [1] * n
    rem = max(0, free_kv_blocks - n)
    if rem == 0:
        return widths

    # Greedy marginal gain allocation (exact optimum because each E[acc_i(w)] is strictly concave)
    # Use step-size 1 incremental gains
    marg = [
        expected_accepted(s.gain_coeff, s.beta, 2) - expected_accepted(s.gain_coeff, s.beta, 1)
        for s in sessions
    ]
    while rem > 0:
        best_i = -1
        best_g = 0.0
        for i in range(n):
            if widths[i] < max_width and marg[i] > best_g:
                best_g = marg[i]
                best_i = i
        if best_i < 0:
            break
        widths[best_i] += 1
        rem -= 1
        w = widths[best_i]
        if w < max_width:
            s = sessions[best_i]
            marg[best_i] = expected_accepted(s.gain_coeff, s.beta, w + 1) - expected_accepted(
                s.gain_coeff, s.beta, w
            )
        else:
            marg[best_i] = 0.0
    return widths


def build_sessions(cfg: TreeBudgetConfig, seed: int) -> List[SessionState]:
    rng = random.Random(seed)
    sessions: List[SessionState] = []
    for i in range(cfg.n_sessions):
        # 3 heterogeneity classes: code/structured (high gain), QA (med), creative (low)
        cls = i % 3
        if cls == 0:
            gain, beta = 0.92, 0.42
        elif cls == 1:
            gain, beta = 0.62, 0.34
        else:
            gain, beta = 0.30, 0.25
        ctx = rng.randint(cfg.ctx_min, cfg.ctx_max)
        sessions.append(SessionState(session_id=i, gain_coeff=gain, beta=beta, ctx_len=ctx))
    return sessions


def _percentile(vals: Sequence[float], pct: float) -> float:
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return s[idx]


def simulate_tree_policy(
    policy: str, cfg: TreeBudgetConfig, seed: int
) -> TreeBudgetMetrics:
    rng = random.Random(seed + 505)
    sessions = build_sessions(cfg, seed=seed)
    ctx_lens = [s.ctx_len for s in sessions]

    total_committed = 0.0
    total_time_ms = 0.0
    oom_events = 0
    preemptions = 0
    width_sum = 0
    util_sum = 0.0
    step_latencies: List[float] = []

    for step in range(cfg.n_steps):
        # Modulate KV pressure smoothly across the run (high-concurrency wave: 84% -> 99.2% util)
        wave = 0.5 * (1.0 - math.cos(2.0 * math.pi * step / 200.0))
        target_ctx_total = int(cfg.kv_budget_blocks * (0.86 + 0.132 * wave))
        cur_sum = sum(ctx_lens)
        if cur_sum > 0:
            scale = target_ctx_total / cur_sum
            ctx_lens = [max(512, int(c * scale)) for c in ctx_lens]
        used_kv = sum(ctx_lens)
        # Keep committed KV strictly below budget by at least n_sessions (1 token per session)
        if used_kv > cfg.kv_budget_blocks - cfg.n_sessions:
            excess = used_kv - (cfg.kv_budget_blocks - cfg.n_sessions)
            ctx_lens[0] = max(512, ctx_lens[0] - excess)
            used_kv = sum(ctx_lens)

        free_kv = cfg.kv_budget_blocks - used_kv
        kv_util = used_kv / cfg.kv_budget_blocks

        if policy == "Lagrange-Budget-TreePruner":
            cur_sessions = [
                SessionState(s.session_id, s.gain_coeff, s.beta, ctx_lens[i])
                for i, s in enumerate(sessions)
            ]
            widths = allocate_lagrange_tree_widths(cur_sessions, free_kv, cfg.max_tree_width)
        elif policy == "PressureAware-Hysteresis-WidthCap":
            # O(1) uniform cap guaranteed <= free_kv // n_sessions
            safe_cap = max(1, min(cfg.max_tree_width, free_kv // cfg.n_sessions))
            if kv_util < 0.72:
                w = cfg.max_tree_width
            elif kv_util < 0.96:
                w = safe_cap
            else:
                w = max(1, min(safe_cap, 2))
            widths = [w] * cfg.n_sessions
        elif policy == "Static-FullTree-NoBudgetGuard":
            widths = [cfg.max_tree_width] * cfg.n_sessions
        elif policy == "Hard-Cutoff-SpecDisable-75pct":
            if kv_util >= 0.75:
                widths = [1] * cfg.n_sessions
            else:
                widths = [cfg.max_tree_width] * cfg.n_sessions
        elif policy == "NoSpec-AR-Baseline":
            widths = [1] * cfg.n_sessions
        else:
            raise ValueError(f"Unknown policy: {policy}")

        tree_kv = sum(widths)
        total_kv_req = used_kv + tree_kv

        step_ms = cfg.base_step_ms + cfg.tree_node_ms * tree_kv
        if total_kv_req > cfg.kv_budget_blocks:
            # KV OOM! Must preempt/evict sessions until total_kv_req <= kv_budget_blocks
            oom_events += 1
            overflow = total_kv_req - cfg.kv_budget_blocks
            # Each preempted session frees ~ctx_len + W blocks but incurs recompute stall
            avg_sess_kv = max(1, total_kv_req // cfg.n_sessions)
            n_preempt = max(1, int(math.ceil(overflow / avg_sess_kv)))
            preemptions += n_preempt
            step_ms += cfg.oom_recompute_penalty_ms * (1.0 + 0.35 * n_preempt)
            active_frac = max(0.25, (cfg.n_sessions - n_preempt) / cfg.n_sessions)
        else:
            active_frac = 1.0

        # Expected committed tokens across surviving sessions
        step_tok = sum(
            expected_accepted(sessions[i].gain_coeff, sessions[i].beta, widths[i])
            for i in range(cfg.n_sessions)
        ) * active_frac

        total_committed += step_tok
        total_time_ms += step_ms
        step_latencies.append(step_ms)
        width_sum += tree_kv
        util_sum += min(100.0, 100.0 * total_kv_req / cfg.kv_budget_blocks)

    goodput = total_committed / (total_time_ms / 1000.0)
    mean_w = width_sum / (cfg.n_steps * cfg.n_sessions)
    mean_u = util_sum / cfg.n_steps
    p99 = _percentile(step_latencies, 99.0)
    # Speculative efficiency: committed tokens / total tree nodes allocated
    spec_eff = 100.0 * total_committed / max(1, width_sum)

    return TreeBudgetMetrics(
        policy=policy,
        goodput_tok_per_s=goodput,
        speedup_vs_ar_x=1.0,  # filled in run_benchmark
        oom_events=oom_events,
        preemptions_total=preemptions,
        mean_tree_width=mean_w,
        mean_kv_util_pct=mean_u,
        p99_step_ms=p99,
        spec_efficiency_pct=spec_eff,
    )


def run_benchmark(seed: int = 42, cfg: TreeBudgetConfig | None = None) -> Dict[str, TreeBudgetMetrics]:
    cfg = cfg or TreeBudgetConfig()
    policies = [
        "Lagrange-Budget-TreePruner",
        "PressureAware-Hysteresis-WidthCap",
        "Static-FullTree-NoBudgetGuard",
        "Hard-Cutoff-SpecDisable-75pct",
        "NoSpec-AR-Baseline",
    ]
    raw = {p: simulate_tree_policy(p, cfg, seed=seed) for p in policies}
    ar_gp = raw["NoSpec-AR-Baseline"].goodput_tok_per_s
    out: Dict[str, TreeBudgetMetrics] = {}
    for p, m in raw.items():
        out[p] = TreeBudgetMetrics(
            policy=m.policy,
            goodput_tok_per_s=m.goodput_tok_per_s,
            speedup_vs_ar_x=m.goodput_tok_per_s / ar_gp,
            oom_events=m.oom_events,
            preemptions_total=m.preemptions_total,
            mean_tree_width=m.mean_tree_width,
            mean_kv_util_pct=m.mean_kv_util_pct,
            p99_step_ms=m.p99_step_ms,
            spec_efficiency_pct=m.spec_efficiency_pct,
        )
    return out


if __name__ == "__main__":
    res = run_benchmark(seed=42)
    for k, m in res.items():
        print(
            f"{k:36s} | gp={m.goodput_tok_per_s:6.1f} tok/s ({m.speedup_vs_ar_x:4.2f}x) | "
            f"OOM={m.oom_events:3d} (preempt={m.preemptions_total:3d}) | "
            f"avgW={m.mean_tree_width:4.1f} | p99={m.p99_step_ms:5.1f}ms | util={m.mean_kv_util_pct:5.1f}%"
        )
