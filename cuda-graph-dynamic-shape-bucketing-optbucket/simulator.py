"""Benchmark suite runner for cuda-graph-dynamic-shape-bucketing-optbucket."""

from __future__ import annotations

from dataclasses import dataclass

from bucketing import (
    EvalResult,
    evaluate_plan,
    solve_brute_force_exact,
    solve_eager,
    solve_linear_uniform,
    solve_opt_bucket_dp,
    solve_power_of_2,
    solve_unbounded_per_shape,
)
from hardware_model import DEFAULT_SPEC, HardwareSpec
from workloads import (
    ShapeDistribution,
    make_adversarial_pow2_peak_distribution,
    make_bimodal_rag_distribution,
    make_high_cardinality_2d_distribution,
    make_small_batch_decode_distribution,
    make_small_parity_distribution,
    make_uniform_distribution,
    make_zipfian_distribution,
)


@dataclass(frozen=True)
class ParityCheckResult:
    """Exactness parity result between O(K N^2) DP and brute-force enumeration."""

    workload_name: str
    num_shapes: int
    k_budget: int
    dp_latency_us: float
    brute_force_latency_us: float
    abs_diff_us: float
    dp_buckets: tuple[int, ...]
    bf_buckets: tuple[int, ...]


def evaluate_all_policies(
    dist: ShapeDistribution,
    spec: HardwareSpec = DEFAULT_SPEC,
    k_budget: int | None = None,
) -> dict[str, EvalResult]:
    """Run all 5 policies on a workload distribution under a given hardware spec."""
    plans = [
        solve_eager(dist, spec),
        solve_linear_uniform(dist, spec, k_budget=k_budget, allow_eager_fallback=False),
        solve_power_of_2(dist, spec, k_budget=k_budget, allow_eager_fallback=False),
        solve_unbounded_per_shape(dist, spec),
        solve_opt_bucket_dp(dist, spec, k_budget=k_budget, allow_eager_fallback=True),
    ]
    return {p.policy_name: evaluate_plan(dist, spec, p) for p in plans}


def run_benchmark_suite(
    seed: int = 42,
    spec: HardwareSpec = DEFAULT_SPEC,
) -> dict[str, dict[str, EvalResult]]:
    """Run the full deterministic benchmark matrix across all workloads and K budgets."""
    workloads = {
        "zipfian_k8": (make_zipfian_distribution(max_tokens=256, num_shapes=64, skew=1.45), 8),
        "zipfian_k16": (make_zipfian_distribution(max_tokens=256, num_shapes=64, skew=1.45), 16),
        "bimodal_rag_k8": (make_bimodal_rag_distribution(max_tokens=256), 8),
        "bimodal_rag_k16": (make_bimodal_rag_distribution(max_tokens=256), 16),
        "uniform_k8": (make_uniform_distribution(max_tokens=256, num_shapes=64), 8),
        "uniform_k16": (make_uniform_distribution(max_tokens=256, num_shapes=64), 16),
        "adversarial_pow2_peak": (make_adversarial_pow2_peak_distribution(), 8),
        "small_batch_decode": (make_small_batch_decode_distribution(), 8),
        "high_cardinality_2d": (make_high_cardinality_2d_distribution(), 16),
    }
    del seed  # All workload distributions above are analytically deterministic
    results: dict[str, dict[str, EvalResult]] = {}
    for key, (dist, k_budget) in workloads.items():
        results[key] = evaluate_all_policies(dist, spec=spec, k_budget=k_budget)
    return results


def run_dp_monotonicity_sweep(
    dist: ShapeDistribution,
    k_values: tuple[int, ...] = (0, 1, 2, 4, 6, 8, 12, 16),
    spec: HardwareSpec = DEFAULT_SPEC,
) -> list[tuple[int, EvalResult]]:
    """Sweep bucket budget K to verify non-increasing DP latency and linear HBM."""
    out: list[tuple[int, EvalResult]] = []
    for k in k_values:
        plan = solve_opt_bucket_dp(dist, spec, k_budget=k, allow_eager_fallback=True)
        out.append((k, evaluate_plan(dist, spec, plan)))
    return out


def run_exact_parity_suite(
    spec: HardwareSpec = DEFAULT_SPEC,
) -> list[ParityCheckResult]:
    """Check exact FP64 parity (<1e-12) between O(K N^2) DP and brute-force solver."""
    configs = [
        (12, 3, 42),
        (14, 4, 42),
        (14, 4, 101),
        (16, 4, 7),
    ]
    out: list[ParityCheckResult] = []
    for n, k, seed in configs:
        dist = make_small_parity_distribution(num_shapes=n, seed=seed)
        dp_plan = solve_opt_bucket_dp(dist, spec, k_budget=k, allow_eager_fallback=True)
        dp_ev = evaluate_plan(dist, spec, dp_plan)
        bf_plan, bf_cost = solve_brute_force_exact(dist, spec, k_budget=k, allow_eager_fallback=True)
        out.append(
            ParityCheckResult(
                workload_name=dist.name,
                num_shapes=n,
                k_budget=k,
                dp_latency_us=dp_ev.mean_latency_us,
                brute_force_latency_us=bf_cost,
                abs_diff_us=abs(dp_ev.mean_latency_us - bf_cost),
                dp_buckets=dp_plan.buckets,
                bf_buckets=bf_plan.buckets,
            )
        )
    return out
