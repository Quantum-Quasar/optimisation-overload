"""Unit & parity tests for `best-of-n-weighted-majority-vote`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    default_workloads,
    evaluate_workload,
    verify_weighted_vote_exact_parity,
    weighted_majority_vote_exact,
)


def test_exact_logsumexp_weighted_vote_parity():
    p = verify_weighted_vote_exact_parity(seed=99)
    assert p["mismatches"] == 0.0
    assert p["max_prob_err"] < 1e-13


def test_weighted_vote_overcomes_wrong_mode():
    answers = [1, 1, 1, 0, 0]
    scores = [0.5, 0.5, 0.5, 2.5, 2.5]
    winner, mass = weighted_majority_vote_exact(answers, scores, tau=1.0)
    assert winner == 0
    assert mass > 0.80


def test_zero_budget_violations_across_workloads():
    for w in default_workloads():
        res = evaluate_workload(w, seed=42)
        for m in res.values():
            assert not m.budget_violation
            assert m.avg_flops_used <= w.flops_budget + 1e-9


def test_alg1_and_alg2_beat_all_dead_ends():
    for w in default_workloads():
        res = evaluate_workload(w, seed=42)
        assert res["alg1"].accuracy > res["d1"].accuracy + 0.15
        assert res["alg1"].accuracy > res["d2"].accuracy + 0.15
        assert res["alg1"].accuracy > res["d3"].accuracy + 0.08
        assert res["alg2"].accuracy > res["alg1"].accuracy + 0.08
        assert res["alg2"].accuracy > res["d3"].accuracy + 0.35


def test_alg2_saves_flops_on_mixed_workload():
    mixed = default_workloads()[2]
    res = evaluate_workload(mixed, seed=42)
    assert res["alg2"].avg_flops_used < res["alg1"].avg_flops_used * 0.85
    assert res["alg2"].acc_per_100_flops > res["alg1"].acc_per_100_flops


def test_deterministic_reproducibility():
    w = default_workloads()[0]
    r1 = evaluate_workload(w, seed=7)
    r2 = evaluate_workload(w, seed=7)
    assert r1["alg1"].accuracy == r2["alg1"].accuracy
    assert r1["alg2"].avg_flops_used == r2["alg2"].avg_flops_used
