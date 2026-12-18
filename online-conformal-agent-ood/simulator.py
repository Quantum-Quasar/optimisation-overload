"""Non-stationary multi-agent RAG + SemCache + 3-tier cascade simulator.

Models a 3-stage risk-bearing production agent pipeline under 4 non-stationary
OOD distribution shift streams:
  1. abrupt_shift     - sudden regime change from 5% OOD to 65% OOD, then 20% OOD
  2. gradual_drift    - monotonic drift from 5% OOD to 70% OOD
  3. bursty_ood       - 5% OOD baseline with three 85% OOD adversarial bursts
  4. periodic_diurnal - sinusoidal diurnal oscillation between 5% and 60% OOD

Stage cost parameters are grounded in verified lab contracts:
  - multi-agent-routing-cascades/claim.json:
      Small-8B ($0.0851/1K), Mid-70B ($0.6809/1K), Frontier-400B ($8.5107/1K)
  - e2e-agentic-rag-stack-sim/claim.json:
      Hybrid retrieval ($0.020/1K pruned vs $0.140/1K exact),
      SemCache ($0.005/1K hit vs $0.015/1K miss lookup).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np


# Verified per-1K-query costs (USD per 1,000 queries)
COST_RET_PRUNED = 0.020
COST_RET_EXACT = 0.140
COST_CACHE_HIT = 0.005
COST_CACHE_MISS_LOOKUP = 0.015
COST_8B = 0.0851
COST_70B = 0.6809
COST_400B = 8.5107

STREAM_NAMES = (
    "abrupt_shift",
    "gradual_drift",
    "bursty_ood",
    "periodic_diurnal",
)


@dataclass(frozen=True)
class QuerySample:
    """Single query realization with observable scores and counterfactual stage outcomes."""

    t: int
    is_ood: bool
    ood_prob: float
    # Observable non-conformity / uncertainty scores in [0, 1] (lower = more confident)
    s_ret: float
    s_cache: float
    s_8b: float
    s_70b: float
    # Counterfactual binary error indicators if accepted at that fast/cheap path
    err_ret_pruned: int
    err_cache_hit: int
    err_8b: int
    err_70b: int


@dataclass(frozen=True)
class StepOutcome:
    """Realized execution outcome of a 3-stage pipeline action on a QuerySample."""

    loss_ret: int
    loss_cache: int
    loss_casc: int
    loss_e2e: int  # 1 - prod(1 - loss_i), bounded in {0, 1}
    cost_per_1k: float
    used_exact_ret: bool
    used_cache_hit: bool
    cascade_tier: int  # 0=cache_hit, 1=8B, 2=70B, 3=400B


def stream_ood_schedule(stream_name: str, T: int) -> np.ndarray:
    """Return deterministic OOD probability schedule p_ood(t) for t in [0, T)."""
    t = np.arange(T, dtype=np.float64)
    if stream_name == "abrupt_shift":
        p = np.full(T, 0.05, dtype=np.float64)
        p[int(0.30 * T) : int(0.75 * T)] = 0.65
        p[int(0.75 * T) :] = 0.20
        return p
    if stream_name == "gradual_drift":
        return 0.05 + 0.65 * (t / max(1.0, T - 1.0))
    if stream_name == "bursty_ood":
        p = np.full(T, 0.05, dtype=np.float64)
        for frac_start, frac_end in ((0.20, 0.275), (0.50, 0.575), (0.80, 0.875)):
            p[int(frac_start * T) : int(frac_end * T)] = 0.85
        return p
    if stream_name == "periodic_diurnal":
        period = max(1.0, T / 5.0)
        return 0.325 - 0.275 * np.cos(2.0 * math.pi * t / period)
    raise ValueError(f"Unknown stream_name: {stream_name}")


def generate_stream(
    stream_name: str,
    T: int = 2000,
    seed: int = 20261218,
    fixed_ood_prob: float | None = None,
) -> List[QuerySample]:
    """Generate a deterministic stream of QuerySamples with realistic OOD miscalibration.

    Under ID queries (is_ood=False):
      - Scores are well-calibrated: low uncertainty strongly predicts low error.
    Under OOD queries (is_ood=True):
      - Retrieval embedding alignment drops, SemCache false-positive rate jumps even
        at low cosine distance, and 8B/70B exhibit severe overconfidence (high error
        even at moderate/low s_8b, s_70b).
    """
    rng = np.random.default_rng(seed)
    if fixed_ood_prob is not None:
        p_ood = np.full(T, float(fixed_ood_prob), dtype=np.float64)
    else:
        p_ood = stream_ood_schedule(stream_name, T)

    is_ood_arr = rng.random(T) < p_ood

    # Draw observable non-conformity scores in [0, 1]
    s_ret = np.where(
        is_ood_arr,
        rng.beta(2.2, 2.5, size=T),
        rng.beta(1.2, 5.5, size=T),
    )
    s_cache = np.where(
        is_ood_arr,
        rng.beta(1.8, 3.0, size=T),
        rng.beta(1.5, 3.2, size=T),
    )
    s_8b = np.where(
        is_ood_arr,
        # Overconfident under OOD: scores shift slightly up but still concentrate low-mid
        rng.beta(1.6, 3.2, size=T),
        rng.beta(1.3, 4.2, size=T),
    )
    s_70b = np.where(
        is_ood_arr,
        rng.beta(1.5, 3.4, size=T),
        rng.beta(1.1, 5.2, size=T),
    )

    # Counterfactual error probabilities if accepted at each fast path
    # Calibrated ID vs miscalibrated OOD (monotonic in score)
    p_err_ret = np.where(
        is_ood_arr,
        np.clip(0.06 + 0.55 * (s_ret ** 1.2), 0.0, 0.95),
        np.clip(0.002 + 0.16 * (s_ret ** 1.8), 0.0, 0.60),
    )
    p_err_cache = np.where(
        is_ood_arr,
        np.clip(0.12 + 0.70 * (s_cache ** 1.1), 0.0, 0.98),
        np.clip(0.003 + 0.25 * (s_cache ** 2.2), 0.0, 0.70),
    )
    p_err_8b = np.where(
        is_ood_arr,
        np.clip(0.18 + 0.68 * (s_8b ** 1.0), 0.0, 0.98),
        np.clip(0.005 + 0.34 * (s_8b ** 2.0), 0.0, 0.75),
    )
    p_err_70b = np.where(
        is_ood_arr,
        np.clip(0.09 + 0.52 * (s_70b ** 1.1), 0.0, 0.92),
        np.clip(0.002 + 0.18 * (s_70b ** 2.1), 0.0, 0.55),
    )

    err_ret = (rng.random(T) < p_err_ret).astype(np.int64)
    err_cache = (rng.random(T) < p_err_cache).astype(np.int64)
    err_8b = (rng.random(T) < p_err_8b).astype(np.int64)
    err_70b = (rng.random(T) < p_err_70b).astype(np.int64)

    samples: List[QuerySample] = []
    for i in range(T):
        samples.append(
            QuerySample(
                t=i,
                is_ood=bool(is_ood_arr[i]),
                ood_prob=float(p_ood[i]),
                s_ret=float(s_ret[i]),
                s_cache=float(s_cache[i]),
                s_8b=float(s_8b[i]),
                s_70b=float(s_70b[i]),
                err_ret_pruned=int(err_ret[i]),
                err_cache_hit=int(err_cache[i]),
                err_8b=int(err_8b[i]),
                err_70b=int(err_70b[i]),
            )
        )
    return samples


def execute_pipeline(
    sample: QuerySample,
    tau_ret: float,
    tau_cache: float,
    tau_casc: float,
) -> StepOutcome:
    """Execute the 3-stage pipeline given stage acceptance thresholds in [0, 1].

    Lower threshold = stricter/safer (0.0 => full safe fallback with 0 controllable error).
      - Stage 1 (Retrieval): accept fast pruned if s_ret < tau_ret, else exact retrieval.
      - Stage 2 (SemCache):  serve cache hit if s_cache < tau_cache, else miss to cascade.
      - Stage 3 (Cascade):   if cache miss, try 8B (accept if s_8b < tau_casc),
                             else 70B (accept if s_70b < min(1.0, 1.35 * tau_casc) and tau_casc > 0),
                             else 400B (0 controllable error).
    """
    # Stage 1: Retrieval
    if tau_ret > 0.0 and sample.s_ret < tau_ret:
        used_exact_ret = False
        loss_ret = sample.err_ret_pruned
        cost = COST_RET_PRUNED
    else:
        used_exact_ret = True
        loss_ret = 0
        cost = COST_RET_EXACT

    # Stage 2: Semantic Cache
    if tau_cache > 0.0 and sample.s_cache < tau_cache:
        used_cache_hit = True
        loss_cache = sample.err_cache_hit
        loss_casc = 0
        cost += COST_CACHE_HIT
        cascade_tier = 0
    else:
        used_cache_hit = False
        loss_cache = 0
        cost += COST_CACHE_MISS_LOOKUP
        # Stage 3: 3-tier Cascade (8B -> 70B -> 400B)
        if tau_casc <= 0.0:
            # Direct safe fallback to 400B (skip wasted 8B/70B when fully safe)
            loss_casc = 0
            cost += COST_400B
            cascade_tier = 3
        elif sample.s_8b < tau_casc:
            loss_casc = sample.err_8b
            cost += COST_8B
            cascade_tier = 1
        else:
            cost += COST_8B
            tau_70b = min(1.0, 1.35 * tau_casc)
            if sample.s_70b < tau_70b:
                loss_casc = sample.err_70b
                cost += COST_70B
                cascade_tier = 2
            else:
                loss_casc = 0
                cost += COST_70B + COST_400B
                cascade_tier = 3

    loss_e2e = 1 if (loss_ret or loss_cache or loss_casc) else 0
    return StepOutcome(
        loss_ret=loss_ret,
        loss_cache=loss_cache,
        loss_casc=loss_casc,
        loss_e2e=loss_e2e,
        cost_per_1k=cost,
        used_exact_ret=used_exact_ret,
        used_cache_hit=used_cache_hit,
        cascade_tier=cascade_tier,
    )
