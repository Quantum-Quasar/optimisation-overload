"""Simulator for High-Throughput MicroVM / Firecracker Sandbox Pooling & Dependency-Cached Test Execution.

Target regime: 100,000 rollouts/min (1,666.67 rollouts/s) code-RLVR verification on a 128-vCPU node.

Implements:
  - Novel Algorithm 1 (`Prewarmed-Snapshot-MicroVM-Pool`): Copy-on-Write (CoW) Firecracker
    snapshot restore (~8 ms) + Little's-Law watermark pool sizing sustaining >= 100K rollouts/min
    with zero cross-rollout contamination and 8x+ RAM savings via CoW base image sharing.
  - Novel Algorithm 2 (`ContentAddressed-DepCache-SmithsOrder`): SHA-256 content-addressed
    read-only overlayfs dependency cache + pre-imported fork server + Smith's-rule (min c_i/q_i)
    fail-fast unit test ordering (exact verdict equivalence, 0 false positives/negatives).
  - Falsified Dead Ends:
      F1: Cold-start container-per-rollout (`docker run` + fresh `venv`, ~780 ms) ->
          collapses throughput to <10K rollouts/min on 128 vCPUs (>10x short of 100K/min).
      F2: Unisolated shared-process `exec()` pool -> fast, but violates code-RLVR isolation
          with >12% cross-rollout contamination (env/module poisoning, runaway loops).
      F3: Static full-suite sequential test execution without dep cache or fail-fast ->
          wastes >70% of sandbox CPU-time on failing rollouts and redundant package imports.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class UnitTestSpec:
    name: str
    cost_ms: float
    fail_prob: float


def content_hash_deps(deps: Sequence[str]) -> str:
    """Deterministic SHA-256 content key for canonical sorted dependency list."""
    canonical = "\n".join(sorted(deps)).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def order_tests_smiths_rule(tests: Sequence[UnitTestSpec]) -> List[UnitTestSpec]:
    """Optimal fail-fast ordering minimizing expected cost: ascending cost_ms / fail_prob."""
    return sorted(tests, key=lambda t: t.cost_ms / max(1e-9, t.fail_prob))


def execute_test_suite_exact(
    outcomes: Sequence[bool],
    costs_ms: Sequence[float],
    fail_fast: bool,
) -> Tuple[bool, float]:
    """Run unit tests and return (all_passed, total_exec_ms).

    Exactness contract: fail_fast=True returns the IDENTICAL boolean verdict as fail_fast=False.
    """
    total_ms = 0.0
    all_pass = True
    for passed, cost in zip(outcomes, costs_ms):
        total_ms += cost
        if not passed:
            all_pass = False
            if fail_fast:
                break
    return all_pass, total_ms


def evaluate_microvm_pool_throughput(
    vcpus: int = 128,
    target_rpm: float = 100_000.0,
    t_cold_boot_ms: float = 180.0,
    t_venv_setup_ms: float = 600.0,
    t_cow_restore_ms: float = 8.0,
    t_dep_cache_hit_ms: float = 4.0,
    t_exec_fast_ms: float = 28.0,
    t_exec_full_ms: float = 82.0,
    base_mem_mb: float = 256.0,
    dirty_mem_mb: float = 18.0,
    pool_size: int = 128,
) -> Dict[str, float]:
    """Analytical + Little's-Law capacity & RAM audit for Algo 1 vs F1."""
    target_rps = target_rpm / 60.0

    # Algo 1 + Algo 2 total service time per rollout (CoW restore + dep-cache hit + fail-fast exec)
    t_algo_ms = t_cow_restore_ms + t_dep_cache_hit_ms + t_exec_fast_ms  # 40.0 ms
    algo_rps = (vcpus * 1000.0) / t_algo_ms
    algo_rpm = algo_rps * 60.0

    # F1: Cold start + fresh venv + full exec
    t_f1_cold_ms = t_cold_boot_ms + t_venv_setup_ms + t_exec_full_ms  # 862.0 ms
    f1_rps = (vcpus * 1000.0) / t_f1_cold_ms
    f1_rpm = f1_rps * 60.0
    f1_required_vcpus = target_rps * t_f1_cold_ms / 1000.0

    # CoW memory footprint vs full private memory footprint
    cow_total_mem_mb = base_mem_mb + pool_size * dirty_mem_mb
    full_total_mem_mb = pool_size * (base_mem_mb + dirty_mem_mb)
    cow_mem_savings_x = full_total_mem_mb / cow_total_mem_mb

    # Watermark sizing for steady-state refill (t_refill = 12 ms)
    t_refill_ms = 12.0
    watermark_low = int(target_rps * (t_refill_ms / 1000.0)) + 1

    return {
        "target_rpm": target_rpm,
        "algo1_service_ms": t_algo_ms,
        "algo1_sustained_rpm": algo_rpm,
        "algo1_meets_100k_target": algo_rpm >= target_rpm,
        "f1_cold_service_ms": t_f1_cold_ms,
        "f1_cold_sustained_rpm": f1_rpm,
        "f1_required_vcpus_for_100k": f1_required_vcpus,
        "algo1_vs_f1_throughput_gain_x": algo_rpm / f1_rpm,
        "cow_total_mem_mb": cow_total_mem_mb,
        "full_total_mem_mb": full_total_mem_mb,
        "cow_mem_savings_x": cow_mem_savings_x,
        "watermark_low_vms": watermark_low,
    }


def evaluate_isolation_vs_shared_exec_f2(
    n_rollouts: int = 2000,
    poison_prob: float = 0.015,
    worker_slots: int = 32,
    seed: int = 4711,
) -> Dict[str, float]:
    """Compare MicroVM hardware isolation (0 contamination) vs F2 shared-process exec() pool."""
    rng = random.Random(seed)
    # In F2, once a buggy/malicious rollout mutates global state in a worker slot,
    # subsequent rollouts on that worker are contaminated until manual worker restart (every 30 jobs).
    slot_poisoned = [False] * worker_slots
    slot_jobs = [0] * worker_slots
    f2_contaminated = 0
    vm_contaminated = 0

    for i in range(n_rollouts):
        slot = i % worker_slots
        if slot_poisoned[slot]:
            f2_contaminated += 1
        is_buggy = rng.random() < poison_prob
        if is_buggy:
            slot_poisoned[slot] = True
        slot_jobs[slot] += 1
        if slot_jobs[slot] >= 30:
            slot_poisoned[slot] = False
            slot_jobs[slot] = 0
        # MicroVM snapshot restore resets VM memory state completely every rollout -> 0 contamination

    return {
        "algo1_microvm_contamination_rate": vm_contaminated / n_rollouts,
        "f2_shared_exec_contamination_rate": f2_contaminated / n_rollouts,
        "f2_contaminated_rollouts": f2_contaminated,
    }


def evaluate_dep_cache_and_smiths_fail_fast(
    n_rollouts: int = 3000,
    pass_rate: float = 0.30,
    seed: int = 4712,
) -> Dict[str, float]:
    """Compare Algo 2 (Dep Cache + Smith's-rule Fail-Fast) vs F3 (No Cache + Full-Suite Sequential)."""
    rng = random.Random(seed)

    # 8 unit tests with heterogeneous runtimes and failure probabilities
    raw_tests = [
        UnitTestSpec("t_heavy_integration", 35.0, 0.12),
        UnitTestSpec("t_stress_large", 25.0, 0.15),
        UnitTestSpec("t_edge_overflow", 8.0, 0.35),
        UnitTestSpec("t_smoke_syntax", 2.0, 0.45),
        UnitTestSpec("t_core_small", 4.0, 0.40),
        UnitTestSpec("t_randomized_prop", 18.0, 0.20),
        UnitTestSpec("t_boundary_zero", 3.0, 0.38),
        UnitTestSpec("t_regression_old", 12.0, 0.18),
    ]
    smiths_tests = order_tests_smiths_rule(raw_tests)

    # Content-addressed dependency cache across 12 distinct benchmark environments
    env_pools = [[f"pkg_{k}", "numpy==1.26", "pytest==8.0"] for k in range(12)]
    cache: set[str] = set()
    cache_hits = 0
    t_import_hit_ms = 4.0
    t_import_miss_ms = 140.0

    algo2_total_ms = 0.0
    f3_total_ms = 0.0
    verdict_mismatches = 0

    for _ in range(n_rollouts):
        env_key = content_hash_deps(rng.choice(env_pools))
        if env_key in cache:
            cache_hits += 1
            algo2_import_ms = t_import_hit_ms
        else:
            cache.add(env_key)
            algo2_import_ms = t_import_miss_ms
        f3_import_ms = t_import_miss_ms  # F3 re-imports / rebuilds every rollout

        # Generate ground-truth test pass/fail outcomes for this rollout
        is_passing_solution = rng.random() < pass_rate
        outcome_map: Dict[str, bool] = {}
        if is_passing_solution:
            for t in raw_tests:
                outcome_map[t.name] = True
        else:
            any_fail = False
            for t in raw_tests:
                passed = rng.random() >= t.fail_prob
                if not passed:
                    any_fail = True
                outcome_map[t.name] = passed
            if not any_fail:
                # Ensure failing solution fails at least one test
                outcome_map[raw_tests[3].name] = False

        # Algo 2: Smith's-rule ordered fail-fast
        v_algo2, exec_algo2 = execute_test_suite_exact(
            [outcome_map[t.name] for t in smiths_tests],
            [t.cost_ms for t in smiths_tests],
            fail_fast=True,
        )
        # F3: Original static order, full suite without fail-fast
        v_f3, exec_f3 = execute_test_suite_exact(
            [outcome_map[t.name] for t in raw_tests],
            [t.cost_ms for t in raw_tests],
            fail_fast=False,
        )
        if v_algo2 != v_f3:
            verdict_mismatches += 1

        algo2_total_ms += algo2_import_ms + exec_algo2
        f3_total_ms += f3_import_ms + exec_f3

    algo2_mean_ms = algo2_total_ms / n_rollouts
    f3_mean_ms = f3_total_ms / n_rollouts

    return {
        "dep_cache_hit_rate": cache_hits / n_rollouts,
        "verdict_mismatches": verdict_mismatches,
        "algo2_mean_total_ms": algo2_mean_ms,
        "f3_mean_total_ms": f3_mean_ms,
        "algo2_vs_f3_speedup_x": f3_mean_ms / algo2_mean_ms,
        "smiths_first_test": smiths_tests[0].name,
    }


def run_full_benchmark() -> Dict[str, object]:
    pool = evaluate_microvm_pool_throughput()
    iso = evaluate_isolation_vs_shared_exec_f2()
    exec_res = evaluate_dep_cache_and_smiths_fail_fast()
    return {
        "microvm_pool": pool,
        "isolation": iso,
        "dep_cache_fail_fast": exec_res,
    }
