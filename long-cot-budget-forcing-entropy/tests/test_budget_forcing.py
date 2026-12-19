"""Unit & parity tests for `long-cot-budget-forcing-entropy`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    default_workloads,
    evaluate_cot_workload,
    shannon_entropy_exact,
    verify_exact_entropy_parity,
)


def test_exact_shannon_entropy_parity():
    p = verify_exact_entropy_parity(seed=99, vocab_size=128)
    assert p["max_entropy_err"] < 1e-13
    # Deterministic one-hot distribution has 0.0 entropy
    assert shannon_entropy_exact([1.0, 0.0, 0.0]) == 0.0


def test_both_novel_algs_cut_tokens_by_at_least_40pct():
    for w in default_workloads():
        res = evaluate_cot_workload(w, seed=42)
        assert res["alg1"].token_reduction_pct_vs_d1 >= 40.0
        assert res["alg2"].token_reduction_pct_vs_d1 >= 40.0


def test_alg2_beats_d1_d2_d3_accuracy():
    for w in default_workloads():
        res = evaluate_cot_workload(w, seed=42)
        assert res["alg2"].accuracy > res["d1"].accuracy + 0.05
        assert res["alg2"].accuracy > res["d2"].accuracy + 0.25
        assert res["alg2"].accuracy > res["d3"].accuracy + 0.04


def test_zero_overthinking_flips_for_entropy_controllers():
    for w in default_workloads():
        res = evaluate_cot_workload(w, seed=42)
        assert res["alg1"].overthinking_flips == 0
        assert res["alg2"].overthinking_flips == 0
        assert res["d1"].overthinking_flips > 0


def test_d3_always_wait_inflates_tokens_over_d1():
    for w in default_workloads():
        res = evaluate_cot_workload(w, seed=42)
        assert res["d3"].avg_tokens > res["d1"].avg_tokens * 1.35


def test_deterministic_reproducibility():
    w = default_workloads()[1]
    r1 = evaluate_cot_workload(w, seed=11)
    r2 = evaluate_cot_workload(w, seed=11)
    assert r1["alg2"].accuracy == r2["alg2"].accuracy
    assert r1["alg2"].avg_tokens == r2["alg2"].avg_tokens
