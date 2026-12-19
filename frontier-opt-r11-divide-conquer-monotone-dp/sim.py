"""
Frontier Algorithmic Optimization (Round 11):
Divide-and-Conquer Monotone-Optima DP (O(K N^2) -> O(K N log N))
for Optimal K-Stage LLM Pipeline / Layer Partitioning.

Implements:
  1. Naive O(K N^2) K-Stage Partition DP
  2. Divide-and-Conquer O(K N log N) Monotone-Optima DP
  3. Greedy Equal-Sum Heuristic Baseline (for graveyard suboptimality comparison)
  4. Quadrangle cost models: L2 squared-load, L2 + linear activation/comm overhead,
     and non-quadrangle concave capped cost (graveyard monotonicity counterexample)
  5. Exact cost parity (< 1e-11), 100% split monotonicity check, state-transition
     count collapse, and real wall-clock speedup across N = 256, 512, 1024 and K = 8, 16, 32.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class PartitionResult:
    method: str
    optimal_cost: float
    boundaries: Tuple[int, ...]   # length K + 1: (0, b_1, ..., N)
    transitions: int
    elapsed_ms: float
    opt_table: np.ndarray | None = None


@dataclass(frozen=True)
class BenchRow:
    N: int
    K: int
    naive_cost: float
    dc_cost: float
    abs_cost_diff: float
    naive_transitions: int
    dc_transitions: int
    transition_collapse: float
    naive_ms: float
    dc_ms: float
    wall_speedup: float
    monotone_100pct: bool


def _stage_cost_scalar(
    load: float,
    length: int,
    cost_mode: str,
    alpha: float,
    beta: float,
    cap: float,
) -> float:
    if cost_mode == "l2":
        return load * load
    if cost_mode == "l2_comm":
        return load * load + alpha * length + beta
    if cost_mode == "concave_cap":
        return load if load < cap else cap
    raise ValueError(f"Unknown cost_mode: {cost_mode}")


def _reconstruct_boundaries(opt: np.ndarray, K: int, N: int) -> Tuple[int, ...]:
    bounds = [N]
    cur = N
    for k in range(K, 1, -1):
        cur = int(opt[k, cur])
        bounds.append(cur)
    bounds.append(0)
    bounds.reverse()
    return tuple(bounds)


def validate_partition(boundaries: Tuple[int, ...], K: int, N: int) -> bool:
    """Verify exact contiguous non-empty K-stage partition covering [0..N)."""
    if len(boundaries) != K + 1:
        return False
    if boundaries[0] != 0 or boundaries[-1] != N:
        return False
    for idx in range(K):
        if boundaries[idx] >= boundaries[idx + 1]:
            return False
    return sum(boundaries[i + 1] - boundaries[i] for i in range(K)) == N


def evaluate_partition_cost(
    weights: np.ndarray,
    boundaries: Tuple[int, ...],
    cost_mode: str = "l2",
    alpha: float = 0.0,
    beta: float = 0.0,
    cap: float = 10.0,
) -> float:
    pref = [0.0] + np.cumsum(weights, dtype=np.float64).tolist()
    total = 0.0
    for idx in range(len(boundaries) - 1):
        l, r = boundaries[idx], boundaries[idx + 1]
        total += _stage_cost_scalar(pref[r] - pref[l], r - l, cost_mode, alpha, beta, cap)
    return total


# ---------------------------------------------------------------------------
# 1. Naive O(K N^2) Partition DP
# ---------------------------------------------------------------------------

def partition_dp_naive(
    weights: np.ndarray,
    K: int,
    cost_mode: str = "l2",
    alpha: float = 0.0,
    beta: float = 0.0,
    cap: float = 10.0,
    record_opt: bool = True,
) -> PartitionResult:
    """Exact O(K N^2) DP scanning all valid splits j in [k-1, i)."""
    N = len(weights)
    if K < 1 or K > N:
        raise ValueError(f"Require 1 <= K <= N, got K={K}, N={N}")

    t0 = time.perf_counter()
    pref = [0.0] + np.cumsum(weights, dtype=np.float64).tolist()
    opt = np.zeros((K + 1, N + 1), dtype=np.int64)
    transitions = 0
    INF = 1e300

    # k = 1 base stage
    dp_prev = [INF] * (N + 1)
    dp_prev[0] = 0.0
    for i in range(1, N + 1):
        dp_prev[i] = _stage_cost_scalar(pref[i], i, cost_mode, alpha, beta, cap)
        opt[1, i] = 0
        transitions += 1

    is_l2 = cost_mode == "l2"
    for k in range(2, K + 1):
        dp_cur = [INF] * (N + 1)
        opt_row = opt[k]
        j_start = k - 1
        for i in range(k, N + 1):
            pi = pref[i]
            best = INF
            best_j = j_start
            if is_l2:
                for j in range(j_start, i):
                    d = pi - pref[j]
                    v = dp_prev[j] + d * d
                    if v < best:
                        best = v
                        best_j = j
            else:
                for j in range(j_start, i):
                    v = dp_prev[j] + _stage_cost_scalar(pi - pref[j], i - j, cost_mode, alpha, beta, cap)
                    if v < best:
                        best = v
                        best_j = j
            dp_cur[i] = best
            opt_row[i] = best_j
            transitions += (i - j_start)
        dp_prev = dp_cur

    bounds = _reconstruct_boundaries(opt, K, N)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PartitionResult(
        method="Naive O(K N^2) DP",
        optimal_cost=float(dp_prev[N]),
        boundaries=bounds,
        transitions=transitions,
        elapsed_ms=elapsed_ms,
        opt_table=opt if record_opt else None,
    )


# ---------------------------------------------------------------------------
# 2. Divide-and-Conquer O(K N log N) Monotone-Optima DP
# ---------------------------------------------------------------------------

def partition_dp_dc(
    weights: np.ndarray,
    K: int,
    cost_mode: str = "l2",
    alpha: float = 0.0,
    beta: float = 0.0,
    cap: float = 10.0,
) -> PartitionResult:
    """
    Exact O(K N log N) Divide-and-Conquer Monotone-Optima DP.
    Exploits opt[k][m1] <= opt[k][m2] for m1 <= m2 under quadrangle stage costs.
    """
    N = len(weights)
    if K < 1 or K > N:
        raise ValueError(f"Require 1 <= K <= N, got K={K}, N={N}")

    t0 = time.perf_counter()
    pref = [0.0] + np.cumsum(weights, dtype=np.float64).tolist()
    opt = np.zeros((K + 1, N + 1), dtype=np.int64)
    transitions = 0
    INF = 1e300

    # k = 1 base stage
    dp_prev = [INF] * (N + 1)
    dp_prev[0] = 0.0
    for i in range(1, N + 1):
        dp_prev[i] = _stage_cost_scalar(pref[i], i, cost_mode, alpha, beta, cap)
        opt[1, i] = 0
        transitions += 1

    is_l2 = cost_mode == "l2"
    for k in range(2, K + 1):
        dp_cur = [INF] * (N + 1)
        opt_row = opt[k]
        k_minus_1 = k - 1
        stack: List[Tuple[int, int, int, int]] = [(k, N, k_minus_1, N - 1)]

        while stack:
            lo, hi, opt_lo, opt_hi = stack.pop()
            if lo > hi:
                continue
            mid = (lo + hi) >> 1
            j_lo = opt_lo if opt_lo > k_minus_1 else k_minus_1
            j_hi = (opt_hi if opt_hi < mid - 1 else mid - 1) + 1
            pm = pref[mid]
            best = INF
            best_j = j_lo
            if is_l2:
                for j in range(j_lo, j_hi):
                    d = pm - pref[j]
                    v = dp_prev[j] + d * d
                    if v < best:
                        best = v
                        best_j = j
            else:
                for j in range(j_lo, j_hi):
                    v = dp_prev[j] + _stage_cost_scalar(pm - pref[j], mid - j, cost_mode, alpha, beta, cap)
                    if v < best:
                        best = v
                        best_j = j
            dp_cur[mid] = best
            opt_row[mid] = best_j
            transitions += (j_hi - j_lo)

            if lo < mid:
                stack.append((lo, mid - 1, opt_lo, best_j))
            if mid < hi:
                stack.append((mid + 1, hi, best_j, opt_hi))

        dp_prev = dp_cur

    bounds = _reconstruct_boundaries(opt, K, N)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PartitionResult(
        method="D&C O(K N log N) DP",
        optimal_cost=float(dp_prev[N]),
        boundaries=bounds,
        transitions=transitions,
        elapsed_ms=elapsed_ms,
        opt_table=opt,
    )


# ---------------------------------------------------------------------------
# 3. Greedy Equal-Sum Heuristic (Graveyard Baseline)
# ---------------------------------------------------------------------------

def partition_greedy_equal_sum(weights: np.ndarray, K: int, cost_mode: str = "l2") -> PartitionResult:
    """Naive greedy equal-sum partitioner: cuts a stage whenever running load >= target."""
    N = len(weights)
    t0 = time.perf_counter()
    target = float(np.sum(weights)) / float(K)
    bounds = [0]
    acc = 0.0
    for i in range(N):
        acc += float(weights[i])
        remaining_layers = N - 1 - i
        remaining_stages = K - len(bounds)
        if remaining_stages > 0 and (acc >= target or remaining_layers == remaining_stages - 1):
            bounds.append(i + 1)
            acc = 0.0
    if bounds[-1] != N:
        bounds.append(N)
    b_tup = tuple(bounds[:K] + [N])
    cost = evaluate_partition_cost(weights, b_tup, cost_mode=cost_mode)
    return PartitionResult(
        method="Greedy Equal-Sum",
        optimal_cost=cost,
        boundaries=b_tup,
        transitions=N,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def verify_split_monotonicity(opt: np.ndarray, K: int, N: int) -> Tuple[bool, int]:
    """Check opt[k, m] <= opt[k, m+1] for all 2 <= k <= K and k <= m < N."""
    violations = 0
    for k in range(2, K + 1):
        row = opt[k, k : N + 1]
        violations += int(np.sum(row[:-1] > row[1:]))
    return violations == 0, violations


def make_heterogeneous_llm_layers(N: int, seed: int = 42) -> np.ndarray:
    """
    Realistic heterogeneous transformer layer compute weights:
    heavy embedding (layer 0), alternating MoE/dense layers with jitter, heavy LM head (layer N-1).
    """
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.8, 1.4, size=N).astype(np.float64)
    w[::4] *= 2.8    # MoE / heavy attention layers
    w[0] = 6.5       # Embedding layer
    w[-1] = 8.0      # LM head + cross-entropy loss
    return w


def run_full_benchmark(seed: int = 42) -> Dict[str, object]:
    configs = [(256, 8), (512, 16), (1024, 32)]
    rows: List[BenchRow] = []

    for N, K in configs:
        w = make_heterogeneous_llm_layers(N, seed=seed + N)
        res_naive = partition_dp_naive(w, K, cost_mode="l2", record_opt=True)
        res_dc = partition_dp_dc(w, K, cost_mode="l2")

        assert validate_partition(res_naive.boundaries, K, N)
        assert validate_partition(res_dc.boundaries, K, N)
        assert res_naive.opt_table is not None
        is_mono, _ = verify_split_monotonicity(res_naive.opt_table, K, N)

        rows.append(
            BenchRow(
                N=N,
                K=K,
                naive_cost=res_naive.optimal_cost,
                dc_cost=res_dc.optimal_cost,
                abs_cost_diff=abs(res_naive.optimal_cost - res_dc.optimal_cost),
                naive_transitions=res_naive.transitions,
                dc_transitions=res_dc.transitions,
                transition_collapse=res_naive.transitions / float(res_dc.transitions),
                naive_ms=res_naive.elapsed_ms,
                dc_ms=res_dc.elapsed_ms,
                wall_speedup=res_naive.elapsed_ms / max(res_dc.elapsed_ms, 1e-9),
                monotone_100pct=is_mono,
            )
        )

    # Adversarial / Graveyard benchmarks
    w_bimodal = np.array([1.0] * 56 + [12.0] * 8, dtype=np.float64)
    opt_bi = partition_dp_dc(w_bimodal, 8, cost_mode="l2")
    greedy_bi = partition_greedy_equal_sum(w_bimodal, 8, cost_mode="l2")
    greedy_penalty_pct = 100.0 * (greedy_bi.optimal_cost - opt_bi.optimal_cost) / opt_bi.optimal_cost

    rng_adv = np.random.default_rng(7)
    w_adv = rng_adv.uniform(1.0, 5.0, size=48)
    naive_cap = partition_dp_naive(w_adv, 6, cost_mode="concave_cap", cap=12.0, record_opt=True)
    dc_cap = partition_dp_dc(w_adv, 6, cost_mode="concave_cap", cap=12.0)
    assert naive_cap.opt_table is not None
    cap_mono, cap_violations = verify_split_monotonicity(naive_cap.opt_table, 6, 48)

    return {
        "rows": rows,
        "adversarial": {
            "greedy_bimodal_opt_cost": opt_bi.optimal_cost,
            "greedy_bimodal_cost": greedy_bi.optimal_cost,
            "greedy_penalty_pct": greedy_penalty_pct,
            "concave_cap_monotone": cap_mono,
            "concave_cap_violations": cap_violations,
            "concave_cap_naive_cost": naive_cap.optimal_cost,
            "concave_cap_dc_cost": dc_cap.optimal_cost,
        },
    }


def main() -> None:
    rep = run_full_benchmark()
    print("=== Divide-and-Conquer O(K N log N) vs Naive O(K N^2) Pipeline Partition DP ===")
    print(
        f"{'N':>5} {'K':>3} {'CostDiff':>10} {'Mono':>5} "
        f"{'NaiveTrans':>11} {'DCTrans':>9} {'Collapse':>9} "
        f"{'Naive(ms)':>10} {'DC(ms)':>8} {'Speedup':>8}"
    )
    for r in rep["rows"]:
        assert isinstance(r, BenchRow)
        print(
            f"{r.N:>5d} {r.K:>3d} {r.abs_cost_diff:>10.2e} {str(r.monotone_100pct):>5} "
            f"{r.naive_transitions:>11,d} {r.dc_transitions:>9,d} {r.transition_collapse:>8.2f}x "
            f"{r.naive_ms:>10.2f} {r.dc_ms:>8.2f} {r.wall_speedup:>7.2f}x"
        )

    adv = rep["adversarial"]
    print("\n=== Adversarial / Graveyard Regimes ===")
    print(
        f"  Greedy Equal-Sum on bimodal layers (N=64, K=8): cost={adv['greedy_bimodal_cost']:.1f} "
        f"vs Optimal={adv['greedy_bimodal_opt_cost']:.1f} (+{adv['greedy_penalty_pct']:.1f}% worse!)"
    )
    print(
        f"  Concave capped cost (non-quadrangle): monotone={adv['concave_cap_monotone']} "
        f"({adv['concave_cap_violations']} split-monotonicity violations), "
        f"naive={adv['concave_cap_naive_cost']:.2f} vs D&C={adv['concave_cap_dc_cost']:.2f}"
    )


if __name__ == "__main__":
    main()
