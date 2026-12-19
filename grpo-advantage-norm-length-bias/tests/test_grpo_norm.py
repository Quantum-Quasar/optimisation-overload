"""Unit and parity tests for `grpo-advantage-norm-length-bias`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import compute_exact_drgrpo_parity, default_workloads, run_all_benchmarks, simulate_method


def test_exact_drgrpo_fp64_parity():
    p = compute_exact_drgrpo_parity(seed=123, trials=150)
    assert p["max_grad_err"] < 1e-13
    assert p["max_len_asym"] < 1e-13


def test_drgrpo_eliminates_wrong_length_inflation():
    spec = default_workloads()[0]
    a1 = simulate_method(spec, "DrGRPO-Constant-Norm", seed=42)
    a2 = simulate_method(spec, "Token-Level-DrGRPO-ZeroVarSkip", seed=42)
    d1 = simulate_method(spec, "Vanilla-GRPO-StdLenNorm", seed=42)
    assert d1.wrong_length_inflation > a1.wrong_length_inflation + 0.30
    assert d1.wrong_length_inflation > a2.wrong_length_inflation + 0.30


def test_zero_var_skip_saves_backward_tokens():
    for row in run_all_benchmarks(seed=42):
        a2 = row["alg2"]
        a1 = row["alg1"]
        assert a2.backward_tokens_ratio < 0.80
        assert a1.backward_tokens_ratio == 1.0


def test_hard_length_penalty_collapses_hard_stratum():
    for row in run_all_benchmarks(seed=42):
        a2 = row["alg2"]
        d3 = row["d3"]
        assert a2.hard_stratum_accuracy > d3.hard_stratum_accuracy + 0.20


def test_unnormalized_raw_reward_underperforms():
    for row in run_all_benchmarks(seed=42):
        assert row["alg1"].final_accuracy > row["d2"].final_accuracy + 0.06
        assert row["alg2"].final_accuracy > row["d2"].final_accuracy + 0.07


def test_deterministic_reproducibility():
    spec = default_workloads()[1]
    r1 = simulate_method(spec, "Token-Level-DrGRPO-ZeroVarSkip", seed=77)
    r2 = simulate_method(spec, "Token-Level-DrGRPO-ZeroVarSkip", seed=77)
    assert r1 == r2
