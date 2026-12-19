"""Thorough pytest suite for `test-time-compute-best-of-n-pruning` (`CalibPrune-TTC`)."""

from __future__ import annotations

import pytest

from sim import FULL_LEN, evaluate_budget, run_scaling_sweep


@pytest.mark.parametrize("N", [4, 8, 16, 32, 64, 128])
def test_calib_prune_strictly_pareto_dominates_uniform_bon(N: int):
    res = evaluate_budget(N, num_prompts_per_tier=200, seed=2026)
    u = res["uniform_bon"]
    c = res["calib_prune_ttc"]
    assert c["overall_acc"] > u["overall_acc"]
    assert c["avg_tokens"] < u["avg_tokens"]
    assert c["rel_compute"] < 1.0


def test_iso_accuracy_compute_reduction_exceeds_2_8x():
    r64 = evaluate_budget(64, num_prompts_per_tier=200, seed=2026)
    r128 = evaluate_budget(128, num_prompts_per_tier=200, seed=2026)
    assert r64["calib_prune_ttc"]["overall_acc"] > r128["uniform_bon"]["overall_acc"]
    assert r128["uniform_bon"]["avg_tokens"] / r64["calib_prune_ttc"]["avg_tokens"] > 2.8


def test_pass_at_n_monotonic_scaling_for_calib_prune():
    sweep = run_scaling_sweep(budgets=(4, 8, 16, 32, 64, 128), num_prompts_per_tier=200, seed=2026)
    accs = [sweep[N]["calib_prune_ttc"]["overall_acc"] for N in (4, 8, 16, 32, 64, 128)]
    assert all(accs[i] <= accs[i + 1] for i in range(len(accs) - 1))
    assert accs[-1] >= 0.98


def test_majority_voting_collapses_on_hard_systematic_trap():
    r64 = evaluate_budget(64, num_prompts_per_tier=200, seed=2026)
    r128 = evaluate_budget(128, num_prompts_per_tier=200, seed=2026)
    assert r64["majority_voting"]["hard_acc"] == 0.0
    assert r128["majority_voting"]["hard_acc"] == 0.0
    assert r128["majority_voting"]["overall_acc"] < 0.70


def test_noisy_verifier_goodhart_degradation():
    r128 = evaluate_budget(128, num_prompts_per_tier=200, seed=2026)
    assert r128["noisy_verifier_bon"]["overall_acc"] < 0.65
    assert r128["noisy_verifier_bon"]["hard_acc"] < 0.25


def test_naive_greedy_overprunes_hard_prompts():
    r16 = evaluate_budget(16, num_prompts_per_tier=200, seed=2026)
    r32 = evaluate_budget(32, num_prompts_per_tier=200, seed=2026)
    assert r16["calib_prune_ttc"]["hard_acc"] - r16["naive_greedy_pruning"]["hard_acc"] >= 0.20
    assert r32["calib_prune_ttc"]["hard_acc"] - r32["naive_greedy_pruning"]["hard_acc"] >= 0.20


def test_uniform_bon_exact_token_budget():
    for N in (4, 16, 64):
        res = evaluate_budget(N, num_prompts_per_tier=50, seed=2026)
        assert res["uniform_bon"]["avg_tokens"] == float(N * FULL_LEN)


def test_simulation_determinism():
    s1 = run_scaling_sweep(budgets=(8, 32), num_prompts_per_tier=100, seed=2026)
    s2 = run_scaling_sweep(budgets=(8, 32), num_prompts_per_tier=100, seed=2026)
    assert s1 == s2
