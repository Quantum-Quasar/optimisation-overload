"""Non-stationary streaming multi-agent RAG & cascade workload generator.

Pricing and tier latencies are anchored verbatim to `multi-agent-routing-cascades`
(8B $0.10/1M, 70B $0.80/1M, Frontier 400B $10.00/1M; 600 in / 250 out tokens) and
DAG stage error-cost parameters are anchored to `e2e-agentic-rag-stack-sim`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np


# Per-query costs (USD) for 600 input + 250 output tokens = 850 total tokens.
COST_8B_USD: float = 0.0000851
COST_70B_USD: float = 0.0006809
COST_400B_USD: float = 0.0085107
COST_RECAL_BATCH_USD: float = 0.50 * COST_400B_USD * 100.0  # Amortized labeling/eval batch

# Stage parameters for KKT DAG coupling: C_i(eps_i) = c_i / eps_i
# Stage 0: Hybrid-BMW Retrieval (cheap, near-exact)
# Stage 1: AR-RaBitQ Vector + Tool Routing (moderate)
# Stage 2: 8B -> 70B -> 400B Conformal Cascade (dominant cost)
DEFAULT_STAGE_COSTS: np.ndarray = np.array([0.000020, 0.000055, 0.000800], dtype=np.float64)


@dataclass(frozen=True)
class QueryStream:
    """Deterministic stream of queries with ground-truth outcomes and confidence scores."""

    scenario: str
    seed: int
    n_queries: int
    difficulties: np.ndarray      # 0=Easy, 1=Medium, 2=Hard, 3=Adversarial-OOD
    is_ood: np.ndarray            # bool array
    ood_prob_curve: np.ndarray    # true OOD probability at each step t
    conf_8b: np.ndarray           # uncalibrated self-confidence in [0, 1]
    conf_70b: np.ndarray          # uncalibrated self-confidence in [0, 1]
    err_8b: np.ndarray            # 1 if 8B fails, 0 if correct
    err_70b: np.ndarray           # 1 if 70B fails, 0 if correct
    err_400b: np.ndarray          # 1 if Frontier 400B fails, 0 if correct
    shift_starts: List[int]       # indices where non-stationary drift begins


def _sample_regime_probs(scenario: str, n_queries: int) -> tuple[np.ndarray, List[int]]:
    """Return per-step [p_easy, p_med, p_hard, p_ood] matrix and shift start indices."""
    probs = np.zeros((n_queries, 4), dtype=np.float64)
    shift_starts: List[int] = []

    if scenario == "stationary":
        probs[:] = np.array([0.50, 0.30, 0.15, 0.05])
    elif scenario == "abrupt_shift":
        t_shift = 1500
        probs[:t_shift] = np.array([0.50, 0.30, 0.15, 0.05])
        probs[t_shift:] = np.array([0.15, 0.20, 0.20, 0.45])
        shift_starts = [t_shift]
    elif scenario == "gradual_drift":
        t0, t1 = 1000, 4000
        for t in range(n_queries):
            if t < t0:
                w = 0.0
            elif t >= t1:
                w = 1.0
            else:
                w = (t - t0) / float(t1 - t0)
            p_base = np.array([0.50, 0.30, 0.15, 0.05])
            p_end = np.array([0.18, 0.22, 0.20, 0.40])
            probs[t] = (1.0 - w) * p_base + w * p_end
        shift_starts = [t0]
    elif scenario == "bursty_spikes":
        probs[:] = np.array([0.50, 0.30, 0.15, 0.05])
        spikes = [(1200, 1450), (2400, 2650), (3600, 3850)]
        for s, e in spikes:
            probs[s:e] = np.array([0.05, 0.10, 0.10, 0.75])
            shift_starts.append(s)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    return probs, shift_starts


def generate_stream(
    scenario: str,
    n_queries: int = 5000,
    seed: int = 20261218,
    ood_overconfidence: float = 0.22,
    drift_severity: float = 1.0,
) -> QueryStream:
    """Generate a deterministic non-stationary query stream for a given drift scenario.

    Key realism property matching `multi-agent-routing-cascades`:
    On Adversarial-OOD queries, small/mid models exhibit severe overconfidence
    (high raw `conf_8b` despite high true error rate), causing uncalibrated
    confidence thresholds and stale static Split-CRC calibration to violate alpha=0.05.
    """
    scenario_seed_offset: Dict[str, int] = {
        "stationary": 11,
        "abrupt_shift": 23,
        "gradual_drift": 37,
        "bursty_spikes": 53,
    }
    rng = np.random.default_rng(seed + scenario_seed_offset.get(scenario, 0))
    probs, shift_starts = _sample_regime_probs(scenario, n_queries)

    if drift_severity != 1.0:
        p_base = np.array([0.50, 0.30, 0.15, 0.05])
        probs = p_base + drift_severity * (probs - p_base)
        probs = np.clip(probs, 0.01, 0.99)
        probs /= probs.sum(axis=1, keepdims=True)

    # Vectorized categorical sampling
    cdf = np.cumsum(probs, axis=1)
    u = rng.random(n_queries)
    difficulties = (u[:, None] > cdf).sum(axis=1).astype(np.int32)
    is_ood = difficulties == 3

    # True error probabilities by difficulty [Easy, Med, Hard, OOD]
    # Note: 8B fails frequently on Hard/OOD; 70B improves; 400B is the frontier oracle.
    p_err_8b = np.array([0.04, 0.26, 0.62, 0.88])
    p_err_70b = np.array([0.02, 0.10, 0.32, 0.56])
    p_err_400b = np.array([0.005, 0.02, 0.07, 0.10])

    err_8b = (rng.random(n_queries) < p_err_8b[difficulties]).astype(np.float64)
    err_70b = (rng.random(n_queries) < p_err_70b[difficulties]).astype(np.float64)
    err_400b = (rng.random(n_queries) < p_err_400b[difficulties]).astype(np.float64)

    # Confidence scores (Beta-like clipped normals)
    # In-distribution: well-correlated with correctness.
    # OOD: overconfident on errors! That is what breaks naive & static thresholds.
    conf_8b = np.zeros(n_queries, dtype=np.float64)
    conf_70b = np.zeros(n_queries, dtype=np.float64)

    for d in (0, 1, 2):
        m_ok = (difficulties == d) & (err_8b == 0)
        m_er = (difficulties == d) & (err_8b == 1)
        conf_8b[m_ok] = np.clip(rng.normal(0.86 - 0.10 * d, 0.09, m_ok.sum()), 0.01, 0.99)
        conf_8b[m_er] = np.clip(rng.normal(0.50 - 0.03 * d, 0.12, m_er.sum()), 0.01, 0.99)

        m7_ok = (difficulties == d) & (err_70b == 0)
        m7_er = (difficulties == d) & (err_70b == 1)
        conf_70b[m7_ok] = np.clip(rng.normal(0.90 - 0.06 * d, 0.07, m7_ok.sum()), 0.01, 0.99)
        conf_70b[m7_er] = np.clip(rng.normal(0.54 - 0.03 * d, 0.12, m7_er.sum()), 0.01, 0.99)

    # OOD: dangerously high uncalibrated confidence even when wrong
    ood_ok = is_ood & (err_8b == 0)
    ood_er = is_ood & (err_8b == 1)
    conf_8b[ood_ok] = np.clip(rng.normal(0.84, 0.09, ood_ok.sum()), 0.01, 0.99)
    conf_8b[ood_er] = np.clip(
        rng.normal(0.60 + ood_overconfidence, 0.10, ood_er.sum()), 0.01, 0.99
    )

    ood7_ok = is_ood & (err_70b == 0)
    ood7_er = is_ood & (err_70b == 1)
    conf_70b[ood7_ok] = np.clip(rng.normal(0.87, 0.08, ood7_ok.sum()), 0.01, 0.99)
    conf_70b[ood7_er] = np.clip(
        rng.normal(0.64 + 0.85 * ood_overconfidence, 0.10, ood7_er.sum()), 0.01, 0.99
    )

    return QueryStream(
        scenario=scenario,
        seed=seed,
        n_queries=n_queries,
        difficulties=difficulties,
        is_ood=is_ood,
        ood_prob_curve=probs[:, 3],
        conf_8b=conf_8b,
        conf_70b=conf_70b,
        err_8b=err_8b,
        err_70b=err_70b,
        err_400b=err_400b,
        shift_starts=shift_starts,
    )


def generate_all_scenarios(
    n_queries: int = 5000, seed: int = 20261218
) -> Dict[str, QueryStream]:
    """Generate the 4 benchmark drift scenarios."""
    return {
        name: generate_stream(name, n_queries=n_queries, seed=seed)
        for name in ("stationary", "abrupt_shift", "gradual_drift", "bursty_spikes")
    }
