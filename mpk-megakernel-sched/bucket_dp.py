"""Pathway C: Optimal Dynamic-Programming Piecewise CUDA Graph Bucketization.

Formulates and solves via exact Dynamic Programming (both O(K M log M) Divide-and-Conquer
DP exploiting the Quadrangle Inequality and O(K M^2) reference DP) the optimal bucket
selection problem under a VRAM / graph-count cap K.

Compares:
  1. DP-Optimal Buckets (exact global minimum padding waste)
  2. Naive Power-of-2 Buckets
  3. Linear (Uniform) Buckets
  4. vLLM-Style Hybrid Heuristic Buckets
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class BucketEvalResult:
    strategy: str
    num_buckets: int
    buckets: List[int]
    expected_tokens: float
    expected_padded_tokens: float
    expected_wasted_tokens: float
    padding_waste_pct: float  # E[b(x) - x] / E[x] * 100
    mean_relative_waste_pct: float  # E[(b(x) - x) / x] * 100
    p95_relative_waste_pct: float
    vram_overhead_gb: float


def generate_token_distribution(
    regime: str = "mixed_serving",
    max_tokens: int = 8192,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic discrete request token-count distributions over [1, max_tokens].

    Regimes:
      - 'mixed_serving': 50% small decode batches (log-normal ~12), 35% chunked prefill+decode
        (log-normal ~400), 15% bursty long-prefill spikes (heavy tail ~2000-8192).
      - 'decode_heavy': 85% decode batches (1-64) + 15% medium chunked batches (65-1024).
      - 'prefill_bursty': Bursty log-normal prefill workload (64-8192) with periodic spikes.
    """
    x = np.arange(1, max_tokens + 1, dtype=np.float64)
    log_x = np.log(x)

    def lognorm_pmf(mu: float, sigma: float) -> np.ndarray:
        pdf = np.exp(-0.5 * ((log_x - mu) / sigma) ** 2) / (x * sigma * math.sqrt(2.0 * math.pi))
        return pdf / pdf.sum()

    if regime == "mixed_serving":
        p_decode = lognorm_pmf(math.log(12.0), 0.85)
        p_chunked = lognorm_pmf(math.log(420.0), 0.70)
        p_burst = lognorm_pmf(math.log(2800.0), 0.55)
        # Add discrete realistic prompt-length spikes (e.g., 512, 1024, 2048, 4160, 6144)
        p_spikes = np.zeros_like(x)
        for center, weight in [(512, 0.20), (1024, 0.25), (2048, 0.20), (4160, 0.20), (6144, 0.15)]:
            if center <= max_tokens:
                p_spikes += weight * np.exp(-0.5 * ((x - center) / max(8.0, 0.03 * center)) ** 2)
        if p_spikes.sum() > 0:
            p_spikes /= p_spikes.sum()
            p = 0.48 * p_decode + 0.30 * p_chunked + 0.12 * p_burst + 0.10 * p_spikes
        else:
            p = 0.55 * p_decode + 0.33 * p_chunked + 0.12 * p_burst
    elif regime == "decode_heavy":
        p_small = lognorm_pmf(math.log(8.0), 0.75)
        p_med = lognorm_pmf(math.log(96.0), 0.65)
        p = 0.85 * p_small + 0.15 * p_med
    elif regime == "prefill_bursty":
        p_main = lognorm_pmf(math.log(1024.0), 0.90)
        p_tail = lognorm_pmf(math.log(4096.0), 0.45)
        p = 0.70 * p_main + 0.30 * p_tail
    else:
        raise ValueError(f"Unknown distribution regime: {regime}")

    p = p / p.sum()
    return x.astype(np.int64), p


def estimate_bucket_vram_gb(
    buckets: List[int],
    vram_base_mb_per_graph: float = 22.0,
    vram_act_mb_per_token: float = 0.08,
    shared_pool_reuse: float = 0.65,
) -> float:
    """Estimate total VRAM overhead (GB) for capturing K Piecewise CUDA Graphs.

    In vLLM V1 / PyTorch CUDA Graph capture:
      - Each captured graph holds private metadata, kernel params, and workspace (~20-25 MB).
      - Activation memory pools can be partially shared across buckets via a single
        memory pool handle, while private intermediate buffers scale with bucket size.
    """
    if not buckets:
        return 0.0
    max_b = max(buckets)
    # Shared pool sized to max bucket + unshared per-bucket private workspace/buffers
    shared_mb = shared_pool_reuse * vram_act_mb_per_token * max_b
    private_mb = sum(
        vram_base_mb_per_graph + (1.0 - shared_pool_reuse) * vram_act_mb_per_token * b
        for b in buckets
    )
    return (shared_mb + private_mb) / 1024.0


def _prefix_arrays(x: np.ndarray, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute 1-indexed prefix sums P[j] = sum_{m<=j} p_m and Q[j] = sum_{m<=j} p_m * x_m."""
    m = len(x)
    P = np.zeros(m + 1, dtype=np.float64)
    Q = np.zeros(m + 1, dtype=np.float64)
    P[1:] = np.cumsum(p)
    Q[1:] = np.cumsum(p * x)
    return P, Q


def solve_buckets_dp_exact_dnc(
    x: np.ndarray,
    p: np.ndarray,
    num_buckets: int,
) -> Tuple[List[int], float]:
    """Exact O(K M log M) Divide-and-Conquer DP for optimal K-bucket partition.

    Minimizes expected wasted tokens:
        sum_{k=1}^K sum_{x_m in (b_{k-1}, b_k]} p(x_m) * (b_k - x_m)
    where b_K = x[-1].

    Proof of Quadrangle Inequality (Monge property):
        cost(i, j) = x_j * (P_j - P_i) - (Q_j - Q_i)
        For i1 < i2 < j1 < j2:
            cost(i1, j1) + cost(i2, j2) - cost(i1, j2) - cost(i2, j1)
            = (x_{j1} - x_{j2}) * (P_{i2} - P_{i1}) <= 0
        Hence opt(k, j) is monotonically non-decreasing in j, guaranteeing that
        Divide-and-Conquer DP finds the exact global optimum in O(K M log M) time.
    """
    m = len(x)
    k_eff = min(num_buckets, m)
    if k_eff <= 0:
        raise ValueError("num_buckets must be >= 1")

    x_f = x.astype(np.float64)
    P, Q = _prefix_arrays(x_f, p)

    # dp_prev[j] = min cost to cover 1..j (1-indexed) with k-1 buckets
    dp_prev = np.full(m + 1, np.inf, dtype=np.float64)
    dp_prev[0] = 0.0
    # Base case k = 1: single bucket ending at x[j-1]
    dp_cur = x_f * P[1:] - Q[1:]
    dp_prev = np.empty(m + 1, dtype=np.float64)
    dp_prev[0] = np.inf
    dp_prev[1:] = dp_cur

    parent = np.zeros((k_eff + 1, m + 1), dtype=np.int32)

    for k in range(2, k_eff + 1):
        dp_next = np.full(m + 1, np.inf, dtype=np.float64)

        def compute(j_lo: int, j_hi: int, opt_lo: int, opt_hi: int) -> None:
            if j_lo > j_hi:
                return
            j_mid = (j_lo + j_hi) // 2
            hi_i = min(opt_hi, j_mid - 1)
            lo_i = max(opt_lo, k - 1)
            if lo_i > hi_i:
                return

            # Vectorized evaluation over i in [lo_i, hi_i]
            i_idx = np.arange(lo_i, hi_i + 1)
            xj = x_f[j_mid - 1]
            costs = dp_prev[i_idx] + xj * (P[j_mid] - P[i_idx]) - (Q[j_mid] - Q[i_idx])
            best_rel = int(np.argmin(costs))
            best_i = lo_i + best_rel
            dp_next[j_mid] = float(costs[best_rel])
            parent[k, j_mid] = best_i

            compute(j_lo, j_mid - 1, opt_lo, best_i)
            compute(j_mid + 1, j_hi, best_i, opt_hi)

        compute(k, m, k - 1, m - 1)
        dp_prev = dp_next

    # Backtrack optimal bucket upper bounds
    buckets_idx: List[int] = []
    cur_j = m
    for k in range(k_eff, 0, -1):
        buckets_idx.append(cur_j)
        cur_j = int(parent[k, cur_j])
    buckets_idx.reverse()

    buckets = [int(x[idx - 1]) for idx in buckets_idx]
    return buckets, float(dp_prev[m])


def solve_buckets_dp_balanced_dnc(
    x: np.ndarray,
    p: np.ndarray,
    num_buckets: int,
    rel_weight: float = 0.25,
) -> Tuple[List[int], float]:
    """Exact O(K M log M) D&C DP with latency-balanced weights w(x) = p(x) * ((1-a) + a * E[x]/x).

    Preserves the Quadrangle Inequality exactly (since w(x) >= 0) while protecting
    small decode batches from excessive relative padding waste.
    """
    x_f = x.astype(np.float64)
    e_x = float(np.sum(p * x_f))
    w = p * ((1.0 - rel_weight) + rel_weight * (e_x / x_f))
    w = w / w.sum()
    return solve_buckets_dp_exact_dnc(x, w, num_buckets)


def solve_buckets_dp_quadratic(
    x: np.ndarray,
    p: np.ndarray,
    num_buckets: int,
) -> Tuple[List[int], float]:
    """Reference O(K M^2) exact DP for unit-test verification against D&C DP."""
    m = len(x)
    k_eff = min(num_buckets, m)
    x_f = x.astype(np.float64)
    P, Q = _prefix_arrays(x_f, p)

    dp = np.full((k_eff + 1, m + 1), np.inf, dtype=np.float64)
    parent = np.zeros((k_eff + 1, m + 1), dtype=np.int32)
    dp[1, 1:] = x_f * P[1:] - Q[1:]

    for k in range(2, k_eff + 1):
        for j in range(k, m + 1):
            i_idx = np.arange(k - 1, j)
            costs = dp[k - 1, i_idx] + x_f[j - 1] * (P[j] - P[i_idx]) - (Q[j] - Q[i_idx])
            best_rel = int(np.argmin(costs))
            dp[k, j] = float(costs[best_rel])
            parent[k, j] = (k - 1) + best_rel

    buckets_idx: List[int] = []
    cur_j = m
    for k in range(k_eff, 0, -1):
        buckets_idx.append(cur_j)
        cur_j = int(parent[k, cur_j])
    buckets_idx.reverse()
    return [int(x[idx - 1]) for idx in buckets_idx], float(dp[k_eff, m])


def make_power_of_2_buckets(max_tokens: int, num_buckets: Optional[int] = None) -> List[int]:
    """Generate power-of-2 buckets up to max_tokens; optionally subsample/densify to num_buckets."""
    p2: List[int] = []
    v = 1
    while v < max_tokens:
        p2.append(v)
        v *= 2
    p2.append(max_tokens)
    if num_buckets is None or num_buckets == len(p2):
        return p2
    if num_buckets < len(p2):
        # Keep evenly spaced powers of 2 ending at max_tokens
        idx = np.unique(np.round(np.linspace(0, len(p2) - 1, num_buckets)).astype(int))
        res = [p2[i] for i in idx]
        if res[-1] != max_tokens:
            res[-1] = max_tokens
        return res
    # If num_buckets > len(p2), use log-spaced integer buckets (natural generalization of power-of-2)
    raw = np.unique(np.round(np.geomspace(1, max_tokens, num_buckets)).astype(int)).tolist()
    if raw[-1] != max_tokens:
        raw[-1] = max_tokens
    return raw


def make_linear_buckets(max_tokens: int, num_buckets: int) -> List[int]:
    """Generate uniformly spaced linear buckets ending at max_tokens."""
    if num_buckets <= 1:
        return [max_tokens]
    step = max_tokens / num_buckets
    buckets = sorted(set(max(1, min(max_tokens, int(round(step * k)))) for k in range(1, num_buckets + 1)))
    if buckets[-1] != max_tokens:
        buckets[-1] = max_tokens
    return buckets


def make_vllm_heuristic_buckets(max_tokens: int, num_buckets: int) -> List[int]:
    """vLLM-style piecewise capture schedule (fine at small decode batches, coarser at large)."""
    cand = (
        list(range(1, min(9, max_tokens + 1)))
        + list(range(16, min(65, max_tokens + 1), 8))
        + list(range(80, min(257, max_tokens + 1), 16))
        + list(range(320, min(1025, max_tokens + 1), 64))
        + list(range(1280, max_tokens + 1, 256))
    )
    cand = sorted(set(c for c in cand if 1 <= c <= max_tokens))
    if not cand or cand[-1] != max_tokens:
        cand.append(max_tokens)
    if len(cand) <= num_buckets:
        return cand
    # Subsample evenly across candidate index space while always keeping max_tokens
    idx = np.unique(np.round(np.linspace(0, len(cand) - 1, num_buckets)).astype(int))
    res = [cand[i] for i in idx]
    if res[-1] != max_tokens:
        res[-1] = max_tokens
    return res


def evaluate_buckets(
    strategy: str,
    buckets: List[int],
    x: np.ndarray,
    p: np.ndarray,
) -> BucketEvalResult:
    """Compute exact expected padding waste, relative waste, p95 waste, and VRAM overhead."""
    b_arr = np.asarray(sorted(buckets), dtype=np.int64)
    assert b_arr[-1] >= x[-1], "Largest bucket must cover max_tokens"

    idx = np.searchsorted(b_arr, x, side="left")
    padded = b_arr[idx].astype(np.float64)
    x_f = x.astype(np.float64)
    waste = padded - x_f
    rel_waste = waste / x_f

    e_x = float(np.sum(p * x_f))
    e_pad = float(np.sum(p * padded))
    e_waste = float(np.sum(p * waste))
    waste_pct = 100.0 * e_waste / e_x
    mean_rel_pct = 100.0 * float(np.sum(p * rel_waste))

    # Weighted p95 of relative waste
    order = np.argsort(rel_waste)
    cdf = np.cumsum(p[order])
    p95_idx = int(np.searchsorted(cdf, 0.95))
    p95_rel_pct = 100.0 * float(rel_waste[order[min(p95_idx, len(order) - 1)]])

    vram_gb = estimate_bucket_vram_gb(buckets)

    return BucketEvalResult(
        strategy=strategy,
        num_buckets=len(buckets),
        buckets=[int(b) for b in b_arr],
        expected_tokens=e_x,
        expected_padded_tokens=e_pad,
        expected_wasted_tokens=e_waste,
        padding_waste_pct=waste_pct,
        mean_relative_waste_pct=mean_rel_pct,
        p95_relative_waste_pct=p95_rel_pct,
        vram_overhead_gb=vram_gb,
    )


def run_bucketization_benchmark(
    regime: str = "mixed_serving",
    max_tokens: int = 8192,
    k_values: Optional[List[int]] = None,
) -> Dict[str, object]:
    """Compare DP-Optimal vs Power-of-2 vs Linear vs vLLM-Heuristic across K."""
    if k_values is None:
        k_values = [8, 14, 16, 24, 32, 48]

    x, p = generate_token_distribution(regime=regime, max_tokens=max_tokens)
    rows: List[Dict[str, object]] = []

    for k in k_values:
        dp_b, _ = solve_buckets_dp_exact_dnc(x, p, k)
        dp_bal_b, _ = solve_buckets_dp_balanced_dnc(x, p, k, rel_weight=0.25)
        p2_b = make_power_of_2_buckets(max_tokens, num_buckets=k)
        lin_b = make_linear_buckets(max_tokens, num_buckets=k)
        vllm_b = make_vllm_heuristic_buckets(max_tokens, num_buckets=k)

        for name, b_list in [
            ("DP-Optimal", dp_b),
            ("DP-Balanced", dp_bal_b),
            ("Power-of-2/Geom", p2_b),
            ("Linear", lin_b),
            ("vLLM-Heuristic", vllm_b),
        ]:
            ev = evaluate_buckets(name, b_list, x, p)
            rows.append(
                {
                    "K": k,
                    "actual_K": ev.num_buckets,
                    "strategy": ev.strategy,
                    "padding_waste_pct": round(ev.padding_waste_pct, 3),
                    "mean_relative_waste_pct": round(ev.mean_relative_waste_pct, 3),
                    "p95_relative_waste_pct": round(ev.p95_relative_waste_pct, 3),
                    "vram_overhead_gb": round(ev.vram_overhead_gb, 3),
                    "buckets_sample": ev.buckets[:8] + (["..."] + ev.buckets[-3:] if len(ev.buckets) > 11 else ev.buckets[8:]),
                }
            )

    return {
        "regime": regime,
        "max_tokens": max_tokens,
        "expected_tokens": float(np.sum(p * x)),
        "results": rows,
    }
