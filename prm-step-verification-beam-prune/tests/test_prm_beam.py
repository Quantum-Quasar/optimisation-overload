"""Unit and parity tests for `prm-step-verification-beam-prune`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    compute_optimal_w_b,
    default_workloads,
    evaluate_workload,
    run_all_benchmarks,
    verify_log_prefix_scoring_parity,
)


def test_exact_log_prefix_scoring_parity():
    p = verify_log_prefix_scoring_parity(seed=99, trials=150)
    assert p["mismatches"] == 0.0
    assert p["max_log_err"] < 1e-13


def test_zero_budget_violations():
    for r in run_all_benchmarks(seed=42):
        for k in ("alg1", "alg2", "d1", "d2", "d3"):
            assert not r[k].budget_violation


def test_compute_optimal_beam_beats_dead_ends():
    for r in run_all_benchmarks(seed=42):
        assert r["alg1"].accuracy > r["d1"].accuracy + 0.12
        assert r["alg1"].accuracy > r["d2"].accuracy + 0.25
        assert r["alg1"].accuracy > r["d3"].accuracy + 0.50


def test_adaptive_prune_beats_uniform_beam():
    for r in run_all_benchmarks(seed=42):
        assert r["alg2"].accuracy > r["alg1"].accuracy + 0.04


def test_exhaustive_tree_fails_deep_completion():
    for r in run_all_benchmarks(seed=42):
        assert r["d3"].completion_rate == 0.0


def test_compute_optimal_w_b_valid_bounds():
    for spec in default_workloads():
        w, b = compute_optimal_w_b(spec)
        assert w >= 3 and b >= 2
        assert spec.depth * w * b * (1.0 + spec.c_prm) <= spec.step_budget + 1e-6


def test_deterministic_reproducibility():
    spec = default_workloads()[0]
    r1 = evaluate_workload(spec, seed=55)
    r2 = evaluate_workload(spec, seed=55)
    assert r1["alg2"] == r2["alg2"]
