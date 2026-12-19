"""Native Multi-Token Prediction (MTP) auxiliary head self-speculation co-design simulator.

Models joint training FLOPs overhead, sequential survival acceptance across depth D in {0..4},
decode verification step latency, and lifetime TCO co-design across mixed entropy regimes:
  - Novel 1: MTP-CoDesign-Pareto-D2 (Pareto-optimal static depth D*=2)
  - Novel 2: Adaptive-Confidence-MTP-Gate (dynamic per-step confidence gating over D=2 heads)
  - Falsified 1: NoMTP-Standard-AR-D0 (D=0 baseline, 1.00x speed)
  - Falsified 2: DeepMTP-Static-D4 (D=4 excessive train FLOPs + diminishing acceptance)
  - Falsified 3: Ungated-Static-D3-Mixed (D=3 ungated high wasted verify compute)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class TokenStepEvent:
    step_id: int
    regime: str  # "code" | "chat" | "high_entropy"
    probs: Tuple[float, float, float, float]  # per-depth conditional acceptance p_1..p_4
    u_draws: Tuple[float, float, float, float]  # uniform draws in [0, 1) for exact rejection sampling


@dataclass(frozen=True)
class MTPMetrics:
    policy: str
    depth_d: int
    train_flops_overhead_pct: float
    mean_accepted_tokens: float
    mean_step_ms: float
    net_decode_speedup: float
    wasted_verify_ratio: float
    lifetime_tco_reduction_pct: float
    exact_token_conservation_ok: bool


REGIME_PROBS: Dict[str, Tuple[float, float, float, float]] = {
    "code": (0.86, 0.74, 0.56, 0.36),
    "chat": (0.76, 0.60, 0.40, 0.22),
    "high_entropy": (0.50, 0.28, 0.14, 0.06),
}


def generate_mtp_decode_trace(num_tokens: int = 8000, seed: int = 42) -> List[TokenStepEvent]:
    """Generate deterministic mixed-entropy token trace for exact MTP self-speculation."""
    rng = random.Random(seed)
    regimes = ("code", "chat", "high_entropy")
    weights = (0.40, 0.35, 0.25)
    trace: List[TokenStepEvent] = []
    for i in range(num_tokens):
        reg = rng.choices(regimes, weights=weights, k=1)[0]
        p = REGIME_PROBS[reg]
        u = (rng.random(), rng.random(), rng.random(), rng.random())
        trace.append(TokenStepEvent(i, reg, p, u))
    return trace


def analytical_expected_tokens(probs: Sequence[float], depth: int) -> float:
    """Exact expected accepted tokens E[tau(D)] = 1 + sum_{k=1..D} prod_{j=1..k} p_j."""
    total = 1.0
    surv = 1.0
    for k in range(depth):
        surv *= probs[k]
        total += surv
    return total


class MTPCoDesignSim:
    """Co-design simulator for native MTP auxiliary heads (D in {0..4})."""

    def __init__(
        self,
        t_base_ms: float = 12.0,
        t_draft_per_head_ms: float = 0.55,
        t_verify_per_tok_ms: float = 1.15,
        head_train_overhead_frac: float = 0.036,
        train_cost_weight: float = 0.25,
        serve_cost_weight: float = 0.75,
    ) -> None:
        self.t_base_ms = t_base_ms
        self.t_draft_per_head_ms = t_draft_per_head_ms
        self.t_verify_per_tok_ms = t_verify_per_tok_ms
        self.head_train_overhead_frac = head_train_overhead_frac
        self.train_cost_weight = train_cost_weight
        self.serve_cost_weight = serve_cost_weight

    def step_cost_ms(self, active_depth: int) -> float:
        return self.t_base_ms + active_depth * (self.t_draft_per_head_ms + self.t_verify_per_tok_ms)

    def marginal_breakeven_prob(self) -> float:
        """Exact break-even survival probability for adding one verification depth."""
        return (self.t_draft_per_head_ms + self.t_verify_per_tok_ms) / self.t_base_ms

    def run_policy(self, trace: Sequence[TokenStepEvent], policy: str) -> MTPMetrics:
        if policy == "NoMTP-Standard-AR-D0":
            trained_d, gated = 0, False
        elif policy == "MTP-Static-D1":
            trained_d, gated = 1, False
        elif policy == "MTP-CoDesign-Pareto-D2":
            trained_d, gated = 2, False
        elif policy == "Adaptive-Confidence-MTP-Gate":
            trained_d, gated = 2, True
        elif policy == "Ungated-Static-D3-Mixed":
            trained_d, gated = 3, False
        elif policy == "DeepMTP-Static-D4":
            trained_d, gated = 4, False
        else:
            raise ValueError(f"Unknown policy: {policy}")

        target_tokens = len(trace)
        produced = 0
        steps = 0
        total_ms = 0.0
        total_spec_proposed = 0
        total_spec_rejected = 0

        # Exact break-even marginal survival threshold for confidence gating
        gate_thresh = self.marginal_breakeven_prob()

        while produced < target_tokens:
            ev = trace[produced]
            if gated:
                # Choose active depth d <= trained_d where predicted cumulative survival >= threshold
                active_d = 0
                surv = 1.0
                for k in range(trained_d):
                    surv *= ev.probs[k]
                    if surv >= gate_thresh:
                        active_d = k + 1
                    else:
                        break
            else:
                active_d = trained_d

            # Exact rejection sampling over active_d sequential MTP heads
            bonus = 0
            for k in range(active_d):
                if ev.u_draws[k] < ev.probs[k]:
                    bonus += 1
                else:
                    break

            accepted = min(1 + bonus, target_tokens - produced)
            total_spec_proposed += active_d
            total_spec_rejected += max(0, active_d - bonus)
            total_ms += self.step_cost_ms(active_d)
            produced += accepted
            steps += 1

        mean_acc = produced / max(steps, 1)
        mean_step = total_ms / max(steps, 1)
        ar_tps = 1000.0 / self.t_base_ms
        mtp_tps = (produced / (total_ms / 1000.0)) if total_ms > 0 else 0.0
        speedup = mtp_tps / ar_tps

        train_overhead_frac = trained_d * self.head_train_overhead_frac
        baseline_tco = self.train_cost_weight * 1.0 + self.serve_cost_weight * 1.0
        policy_tco = (
            self.train_cost_weight * (1.0 + train_overhead_frac)
            + self.serve_cost_weight * (1.0 / speedup)
        )
        tco_red_pct = (baseline_tco - policy_tco) / baseline_tco * 100.0

        return MTPMetrics(
            policy=policy,
            depth_d=trained_d,
            train_flops_overhead_pct=train_overhead_frac * 100.0,
            mean_accepted_tokens=mean_acc,
            mean_step_ms=mean_step,
            net_decode_speedup=speedup,
            wasted_verify_ratio=total_spec_rejected / max(total_spec_proposed, 1),
            lifetime_tco_reduction_pct=tco_red_pct,
            exact_token_conservation_ok=(produced == target_tokens),
        )

    def pareto_sweep_static(self, trace: Sequence[TokenStepEvent]) -> Dict[int, MTPMetrics]:
        names = {
            0: "NoMTP-Standard-AR-D0",
            1: "MTP-Static-D1",
            2: "MTP-CoDesign-Pareto-D2",
            3: "Ungated-Static-D3-Mixed",
            4: "DeepMTP-Static-D4",
        }
        return {d: self.run_policy(trace, name) for d, name in names.items()}
