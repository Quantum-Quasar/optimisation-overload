"""Unit and parity tests for `rejection-sampling-pass-at-k-opt`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    default_workloads,
    evaluate_workload,
    run_all_benchmarks,
    verify_waterfill_global_optimality_parity,
    waterfill_allocate,
)


def test_waterfill_exact_dp_global_optimality():
    p = verify_waterfill_global_optimality_parity(seed=7, trials=20)
    assert p["max_dp_parity_err"] < 1e-13


def test_zero_budget_violations():
    for r in run_all_benchmarks(seed=42):
        for k in ("alg1", "alg2", "d1", "d2", "d3"):
            assert not r[k].budget_violation
            assert r[k].total_samples_used <= r["budget"]


def test_waterfill_beats_all_dead_ends():
    for r in run_all_benchmarks(seed=42):
        assert r["alg1"].pass_rate > r["d1"].pass_rate + 0.04
        assert r["alg1"].pass_rate > r["d2"].pass_rate + 0.18
        assert r["alg1"].pass_rate > r["d3"].pass_rate + 0.14


def test_online_eb_early_stop_beats_offline_waterfill():
    for r in run_all_benchmarks(seed=42):
        assert r["alg2"].pass_rate > r["alg1"].pass_rate + 0.03
        assert r["alg2"].pass_rate > r["d1"].pass_rate + 0.08


def test_waterfill_allocates_less_to_saturated_easy():
    # Easy p=0.90 should get fewer samples than medium p=0.20 at budget=12
    alloc = waterfill_allocate([0.90, 0.20], budget=12)
    assert sum(alloc) == 12
    assert alloc[0] < alloc[1]


def test_deterministic_reproducibility():
    spec = default_workloads()[0]
    r1 = evaluate_workload(spec, seed=19)
    r2 = evaluate_workload(spec, seed=19)
    assert r1["alg2"] == r2["alg2"]
