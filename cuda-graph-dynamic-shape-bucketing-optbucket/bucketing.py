"""CUDA Graph dynamic shape bucketing solvers and baselines.

Implements:
1. Eager execution baseline (no CUDA Graphs, CPU launch-bound at small B).
2. Linear uniform bucketing baseline.
3. Power-of-2 geometric bucketing baseline (up to 50% padding FLOP waste).
4. Unbounded per-shape capture (graveyard baseline: hits HBM OOM when N > K_max).
5. Novel `OptBucket-CUDAGraph`: exact O(K N^2) Dynamic Programming bucket boundary
   solver under a strict HBM memory cap M_graph + optimal eager fallback for tail shapes.
6. Brute-force exhaustive subset solver for exactness parity verification on small N.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import time
from typing import Sequence

from hardware_model import HardwareSpec
from workloads import ShapeDistribution


@dataclass(frozen=True)
class BucketPlan:
    """Captured CUDA Graph bucket boundaries and fallback policy."""

    policy_name: str
    buckets: tuple[int, ...]
    allow_eager_fallback: bool
    solve_time_ms: float = 0.0


@dataclass(frozen=True)
class EvalResult:
    """Exact analytical evaluation metrics for a BucketPlan on a ShapeDistribution."""

    policy_name: str
    workload_name: str
    buckets: tuple[int, ...]
    num_captured_graphs: int
    mean_latency_us: float
    p50_latency_us: float
    p95_latency_us: float
    p99_latency_us: float
    mean_padding_waste_pct: float
    max_padding_waste_pct: float
    eager_fallback_rate_pct: float
    graph_hbm_mb: float
    total_hbm_gb: float
    hbm_oom: bool
    solve_time_ms: float


def _discrete_quantile(pairs: Sequence[tuple[float, float]], q: float) -> float:
    """Exact discrete quantile from (value, prob) pairs."""
    ordered = sorted(pairs, key=lambda x: x[0])
    cum = 0.0
    for val, prob in ordered:
        cum += prob
        if cum + 1e-12 >= q:
            return val
    return ordered[-1][0]


def evaluate_plan(
    dist: ShapeDistribution,
    spec: HardwareSpec,
    plan: BucketPlan,
) -> EvalResult:
    """Compute exact expected latency, quantiles, padding waste, and HBM footprint."""
    buckets = plan.buckets
    n = dist.num_shapes
    b_idx = 0
    num_b = len(buckets)

    mean_lat = 0.0
    mean_waste = 0.0
    max_waste = 0.0
    eager_mass = 0.0
    lat_probs: list[tuple[float, float]] = []

    for i in range(n):
        x = dist.shapes[i]
        p = dist.probs[i]
        kv = dist.kv_context_tokens(i)
        t_eager = spec.eager_step_latency_us(x, kv)

        while b_idx < num_b and buckets[b_idx] < x:
            b_idx += 1

        if b_idx < num_b:
            b = buckets[b_idx]
            t_graph = spec.graph_step_latency_us(b, kv)
            if plan.allow_eager_fallback and t_eager < t_graph:
                lat = t_eager
                waste = 0.0
                eager_mass += p
            else:
                lat = t_graph
                waste = spec.padding_flop_waste_fraction(x, b)
        else:
            lat = t_eager
            waste = 0.0
            eager_mass += p

        mean_lat += p * lat
        mean_waste += p * waste
        if waste > max_waste:
            max_waste = waste
        lat_probs.append((lat, p))

    k = len(buckets)
    return EvalResult(
        policy_name=plan.policy_name,
        workload_name=dist.name,
        buckets=buckets,
        num_captured_graphs=k,
        mean_latency_us=mean_lat,
        p50_latency_us=_discrete_quantile(lat_probs, 0.50),
        p95_latency_us=_discrete_quantile(lat_probs, 0.95),
        p99_latency_us=_discrete_quantile(lat_probs, 0.99),
        mean_padding_waste_pct=100.0 * mean_waste,
        max_padding_waste_pct=100.0 * max_waste,
        eager_fallback_rate_pct=100.0 * eager_mass,
        graph_hbm_mb=spec.graph_pool_hbm_mb(k),
        total_hbm_gb=spec.total_hbm_gb(k),
        hbm_oom=spec.is_oom(k),
        solve_time_ms=plan.solve_time_ms,
    )


def solve_eager(dist: ShapeDistribution, spec: HardwareSpec) -> BucketPlan:
    """Baseline 1: Pure eager execution (0 CUDA Graphs, 0 MB capture HBM)."""
    del dist, spec
    return BucketPlan(
        policy_name="eager",
        buckets=(),
        allow_eager_fallback=True,
        solve_time_ms=0.0,
    )


def solve_linear_uniform(
    dist: ShapeDistribution,
    spec: HardwareSpec,
    k_budget: int | None = None,
    allow_eager_fallback: bool = False,
) -> BucketPlan:
    """Baseline 2: K uniformly spaced linear buckets covering [x_min, x_max]."""
    t0 = time.perf_counter()
    k_cap = spec.max_captured_graphs if k_budget is None else min(k_budget, spec.max_captured_graphs)
    k = max(1, min(k_cap, dist.num_shapes))
    x_max = dist.shapes[-1]
    if k == 1:
        buckets = (x_max,)
    else:
        step = x_max / float(k)
        raw = [max(1, int(math.ceil((i + 1) * step))) for i in range(k)]
        raw[-1] = x_max
        buckets = tuple(sorted(set(raw)))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return BucketPlan(
        policy_name="linear_uniform",
        buckets=buckets,
        allow_eager_fallback=allow_eager_fallback,
        solve_time_ms=dt_ms,
    )


def solve_power_of_2(
    dist: ShapeDistribution,
    spec: HardwareSpec,
    k_budget: int | None = None,
    allow_eager_fallback: bool = False,
) -> BucketPlan:
    """Baseline 3: Geometric power-of-2 buckets {1, 2, 4, ..., 2^m >= x_max}."""
    t0 = time.perf_counter()
    k_cap = spec.max_captured_graphs if k_budget is None else min(k_budget, spec.max_captured_graphs)
    x_max = dist.shapes[-1]
    pows: list[int] = []
    val = 1
    while val < x_max:
        pows.append(val)
        val *= 2
    pows.append(val)
    # Trim smallest powers if HBM cap is tighter than log2(x_max)+1
    if len(pows) > k_cap:
        pows = pows[-k_cap:]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return BucketPlan(
        policy_name="power_of_2",
        buckets=tuple(pows),
        allow_eager_fallback=allow_eager_fallback,
        solve_time_ms=dt_ms,
    )


def solve_unbounded_per_shape(
    dist: ShapeDistribution,
    spec: HardwareSpec,
) -> BucketPlan:
    """Graveyard Baseline: Unbounded per-shape CUDA Graph capture (ignores HBM cap)."""
    del spec
    return BucketPlan(
        policy_name="unbounded_per_shape",
        buckets=dist.shapes,
        allow_eager_fallback=False,
        solve_time_ms=0.0,
    )


def solve_opt_bucket_dp(
    dist: ShapeDistribution,
    spec: HardwareSpec,
    k_budget: int | None = None,
    allow_eager_fallback: bool = True,
) -> BucketPlan:
    """Novel `OptBucket-CUDAGraph`: Exact O(K N^2) DP bucket boundary solver.

    Globally minimizes expected step latency over all subsets of at most
    K = min(k_budget, floor(M_graph / m_graph)) bucket boundaries in `dist.shapes`,
    with optional eager fallback for shapes where eager beats padded replay or
    for uncovered ultra-rare tail shapes beyond the largest bucket.
    """
    t0 = time.perf_counter()
    n = dist.num_shapes
    k_cap = spec.max_captured_graphs if k_budget is None else min(k_budget, spec.max_captured_graphs)
    k_max = max(0, min(k_cap, n))

    shapes = dist.shapes
    probs = dist.probs
    kvs = [dist.kv_context_tokens(i) for i in range(n)]
    eager_costs = [spec.eager_step_latency_us(shapes[i], kvs[i]) for i in range(n)]

    # Pure eager (k = 0) baseline
    pure_eager_total = sum(probs[i] * eager_costs[i] for i in range(n))
    if k_max == 0:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return BucketPlan(
            policy_name="opt_bucket_dp",
            buckets=(),
            allow_eager_fallback=allow_eager_fallback,
            solve_time_ms=dt_ms,
        )

    # Precompute segment cost seg[l][j] for 0 <= l <= j < n:
    # Cost of serving shapes in indices [l .. j] when the smallest covering bucket is shapes[j].
    # Note: l is inclusive start index here (0 means prefix [0..j], prev_j + 1 means (prev_j..j]).
    seg: list[list[float]] = [[0.0] * n for _ in range(n)]
    for j in range(n):
        b = shapes[j]
        acc = 0.0
        for i in range(j, -1, -1):
            t_g = spec.graph_step_latency_us(b, kvs[i])
            c = min(eager_costs[i], t_g) if allow_eager_fallback else t_g
            acc += probs[i] * c
            seg[i][j] = acc

    # Suffix eager tail cost: tail[j] = sum_{i = j+1}^{n-1} p_i * eager_costs[i]
    tail = [0.0] * n
    acc_tail = 0.0
    for j in range(n - 1, -1, -1):
        tail[j] = acc_tail
        acc_tail += probs[j] * eager_costs[j]

    inf = float("inf")
    # dp[k][j] = min cost to serve shapes [0..j] using exactly k buckets, with largest bucket at j
    dp: list[list[float]] = [[inf] * n for _ in range(k_max + 1)]
    parent: list[list[int]] = [[-1] * n for _ in range(k_max + 1)]

    # Base case: k = 1
    for j in range(n):
        dp[1][j] = seg[0][j]

    # DP transitions: O(K N^2)
    for k in range(2, k_max + 1):
        prev_row = dp[k - 1]
        cur_row = dp[k]
        cur_par = parent[k]
        for j in range(k - 1, n):
            best_val = inf
            best_l = -1
            for l_idx in range(k - 2, j):
                cand = prev_row[l_idx] + seg[l_idx + 1][j]
                if cand < best_val:
                    best_val = cand
                    best_l = l_idx
            cur_row[j] = best_val
            cur_par[j] = best_l

    # Select optimal (k, j)
    best_total = pure_eager_total if allow_eager_fallback else inf
    best_k = 0
    best_j = -1

    for k in range(1, k_max + 1):
        if allow_eager_fallback:
            for j in range(k - 1, n):
                total = dp[k][j] + tail[j]
                if total < best_total - 1e-15:
                    best_total = total
                    best_k = k
                    best_j = j
        else:
            # Strict coverage requires largest bucket at j = n - 1
            j = n - 1
            total = dp[k][j]
            if total < best_total - 1e-15:
                best_total = total
                best_k = k
                best_j = j

    # Reconstruct optimal bucket indices
    chosen_indices: list[int] = []
    cur_k = best_k
    cur_j = best_j
    while cur_k >= 1 and cur_j >= 0:
        chosen_indices.append(cur_j)
        cur_j = parent[cur_k][cur_j]
        cur_k -= 1
    chosen_indices.reverse()

    buckets = tuple(shapes[idx] for idx in chosen_indices)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return BucketPlan(
        policy_name="opt_bucket_dp",
        buckets=buckets,
        allow_eager_fallback=allow_eager_fallback,
        solve_time_ms=dt_ms,
    )


def solve_brute_force_exact(
    dist: ShapeDistribution,
    spec: HardwareSpec,
    k_budget: int,
    allow_eager_fallback: bool = True,
) -> tuple[BucketPlan, float]:
    """Exhaustive subset search over all sum_{k=0}^{K} C(N, k) bucket plans.

    Used strictly for exactness parity verification against `solve_opt_bucket_dp`
    on small N (N <= 16).
    """
    t0 = time.perf_counter()
    n = dist.num_shapes
    k_max = max(0, min(k_budget, spec.max_captured_graphs, n))
    shapes = dist.shapes

    best_plan = BucketPlan("brute_force_exact", (), allow_eager_fallback, 0.0)
    best_cost = evaluate_plan(dist, spec, best_plan).mean_latency_us if allow_eager_fallback else float("inf")

    for k in range(1, k_max + 1):
        for comb in itertools.combinations(shapes, k):
            if not allow_eager_fallback and comb[-1] != shapes[-1]:
                continue
            cand_plan = BucketPlan("brute_force_exact", comb, allow_eager_fallback, 0.0)
            ev = evaluate_plan(dist, spec, cand_plan)
            if ev.mean_latency_us < best_cost - 1e-15:
                best_cost = ev.mean_latency_us
                best_plan = cand_plan

    dt_ms = (time.perf_counter() - t0) * 1000.0
    final_plan = BucketPlan(
        policy_name="brute_force_exact",
        buckets=best_plan.buckets,
        allow_eager_fallback=allow_eager_fallback,
        solve_time_ms=dt_ms,
    )
    return final_plan, best_cost
