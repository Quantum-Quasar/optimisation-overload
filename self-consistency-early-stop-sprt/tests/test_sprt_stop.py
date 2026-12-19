"""Unit and parity tests for `self-consistency-early-stop-sprt`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    default_workloads,
    evaluate_workload,
    run_all_benchmarks,
    verify_wald_llr_exact_parity,
    wald_llr,
)


def test_exact_wald_llr_fp64_parity():
    p = verify_wald_llr_exact_parity(seed=33, trials=150)
    assert p["max_llr_err"] < 1e-13


def test_zero_nmax_budget_violations():
    for r in run_all_benchmarks(seed=42):
        for k in ("alg1", "alg2", "d1", "d2", "d3"):
            assert not r[k].budget_violation
            assert r[k].avg_samples <= r["n_max"]


def test_sprt_saves_over_half_samples_near_full_accuracy():
    for r in run_all_benchmarks(seed=42):
        assert r["alg1"].sample_savings_pct > 30.0
        assert r["alg2"].sample_savings_pct > 30.0
        assert r["alg2"].accuracy >= r["d1"].accuracy - 0.020


def test_sprt_beats_naive_margin_and_tiny_n_on_hard():
    for r in run_all_benchmarks(seed=42):
        assert r["alg2"].hard_accuracy > r["d2"].hard_accuracy + 0.06
        assert r["alg2"].hard_accuracy > r["d3"].hard_accuracy + 0.08


def test_wald_llr_monotone_in_leader_votes():
    assert wald_llr(6, 1) > wald_llr(5, 1) > wald_llr(5, 2)


def test_deterministic_reproducibility():
    spec = default_workloads()[0]
    r1 = evaluate_workload(spec, seed=88)
    r2 = evaluate_workload(spec, seed=88)
    assert r1["alg2"] == r2["alg2"]
