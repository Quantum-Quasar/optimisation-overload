"""Unit and parity tests for `triton-autotune-pruning-bandit`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    TritonConfig,
    build_search_space,
    default_workloads,
    exact_true_tflops,
    run_all_benchmarks,
    run_exhaustive_grid,
    run_greedy_coordinate_ascent,
    run_hyperband_surrogate_pruner,
    run_roofline_anchored_sha,
    run_uniform_random_sample,
    verify_sha_budget_conservation,
)


def test_smem_and_register_feasibility_exact() -> None:
    good = TritonConfig(128, 128, 64, 8, 3, 8)
    assert good.smem_bytes == 98304
    assert good.regs_per_thread == 120
    assert good.is_feasible()

    smem_bad = TritonConfig(256, 128, 128, 8, 5, 8)
    assert smem_bad.smem_bytes > 228 * 1024
    assert not smem_bad.is_feasible()

    reg_bad = TritonConfig(256, 128, 64, 4, 3, 8)
    assert reg_bad.regs_per_thread > 255
    assert not reg_bad.is_feasible()


def test_infeasible_config_has_zero_throughput() -> None:
    wl = default_workloads()[0]
    bad = TritonConfig(256, 128, 128, 8, 5, 8)
    assert exact_true_tflops(bad, wl) == 0.0


def test_sha_budget_conservation_exact() -> None:
    cons = verify_sha_budget_conservation(48, 2, (1, 2, 4, 8, 16))
    assert cons["sha_total_reps"] == 240.0
    assert cons["exhaustive_total_reps"] == 768.0
    assert cons["conservation_gap"] == 528.0


def test_roofline_sha_beats_exhaustive_budget_with_zero_infeasible() -> None:
    configs = build_search_space()
    wl = default_workloads()[0]
    d1 = run_exhaustive_grid(configs, wl, seed=42)
    a1 = run_roofline_anchored_sha(configs, wl, d1.total_eval_units, seed=42)
    assert a1.infeasible_selected == 0
    assert a1.efficiency_pct >= 99.0
    assert a1.budget_speedup >= 10.0


def test_hyperband_surrogate_beats_sha_budget() -> None:
    configs = build_search_space()
    wl = default_workloads()[2]
    d1 = run_exhaustive_grid(configs, wl, seed=42)
    a1 = run_roofline_anchored_sha(configs, wl, d1.total_eval_units, seed=42)
    a2 = run_hyperband_surrogate_pruner(configs, wl, d1.total_eval_units, seed=42)
    assert a2.efficiency_pct >= 99.0
    assert a2.budget_speedup > a1.budget_speedup


def test_dead_end_d2_random_fails_on_long_k() -> None:
    configs = build_search_space()
    wl = default_workloads()[2]
    d1 = run_exhaustive_grid(configs, wl, seed=42)
    effs = [
        run_uniform_random_sample(configs, wl, d1.total_eval_units, sample_k=8, seed=s).efficiency_pct
        for s in range(25)
    ]
    assert min(effs) < 85.0
    assert (sum(effs) / len(effs)) < 95.0


def test_dead_end_d3_coordinate_ascent_trapped_in_cliff() -> None:
    configs = build_search_space()
    for wl in default_workloads():
        d1 = run_exhaustive_grid(configs, wl, seed=42)
        d3 = run_greedy_coordinate_ascent(configs, wl, d1.total_eval_units, seed=42)
        assert d3.efficiency_pct < 75.0


def test_deterministic_reproducibility() -> None:
    r1 = run_all_benchmarks(seed=123)
    r2 = run_all_benchmarks(seed=123)
    assert r1 == r2
