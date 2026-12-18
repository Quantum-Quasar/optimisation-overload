"""Unit and numerical-parity tests for verifier-free-selfplay-rlvr."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from algorithms import (
    DualAuditVerifierGate,
    ProposedTask,
    active_group_probability,
    bernoulli_variance,
    bernoulli_variance_regret,
    dualaudit_survival_bound,
    evaluate_dualaudit_monte_carlo,
    grpo_group_metrics,
    majority_vote_3_error_prob,
    normalized_shannon_entropy,
    zoneopt_learnability_reward,
    zoneopt_proposer_reward,
)
from coevolution_sim import SimConfig, run_benchmark_suite, run_coevolution_sim, run_mutant_sweep


def test_bernoulli_variance_optimality_and_regret_parity() -> None:
    for p in np.linspace(0.0, 1.0, 201):
        v = bernoulli_variance(float(p))
        r = bernoulli_variance_regret(float(p))
        assert v <= 0.25 + 1e-15
        assert abs((0.25 - v) - r) < 1e-15
    assert zoneopt_learnability_reward(0.5) == 1.0
    assert zoneopt_learnability_reward(0.0) == 0.0
    assert zoneopt_learnability_reward(1.0) == 0.0
    # ZoneOpt band [0.35, 0.65] retains >= 91% of peak variance (Theorem 5)
    assert zoneopt_learnability_reward(0.35) >= 0.91 - 1e-12
    assert zoneopt_learnability_reward(0.65) >= 0.91 - 1e-12


def test_active_group_probability_bounds() -> None:
    for g in (2, 4, 8, 16):
        assert active_group_probability(0.0, g) == 0.0
        assert active_group_probability(1.0, g) == 0.0
        peak = active_group_probability(0.5, g)
        assert abs(peak - (1.0 - 2.0 ** (1 - g))) < 1e-15
        assert active_group_probability(0.2, g) < peak
        assert active_group_probability(0.8, g) < peak


def test_normalized_shannon_entropy_extremes() -> None:
    uniform = [1.0 / 16.0] * 16
    collapsed = [1.0] + [0.0] * 15
    assert abs(normalized_shannon_entropy(uniform) - 1.0) < 1e-12
    assert abs(normalized_shannon_entropy(collapsed) - 0.0) < 1e-12


def test_zoneopt_proposer_reward_novelty_monotone() -> None:
    r_rare = zoneopt_proposer_reward(0.5, cluster_prob=0.01, lambda_div=0.65, num_clusters=16)
    r_common = zoneopt_proposer_reward(0.5, cluster_prob=0.50, lambda_div=0.65, num_clusters=16)
    assert r_rare > r_common


def test_dualaudit_witness_and_mutant_suppression() -> None:
    rng = np.random.default_rng(42)
    gate = DualAuditVerifierGate(num_mutants=6, enable_witness_check=True)
    # Unsolvable task is 100% rejected by witness check
    unsolvable = ProposedTask(0, 5.0, is_unsolvable=True, is_hackable=False, false_positive_rate=0.0)
    for _ in range(100):
        assert not gate.audit(unsolvable, rng)
    assert gate.stats.rejected_unsolvable == 100

    # Clean solvable deterministic task is 100% admitted
    clean = ProposedTask(0, 5.0, is_unsolvable=False, is_hackable=False, false_positive_rate=0.0)
    for _ in range(100):
        assert gate.audit(clean, rng)
    assert gate.stats.admitted == 100

    # Monte-Carlo FP suppression matches (1 - p_catch)^m <= 2^-m
    mc = evaluate_dualaudit_monte_carlo(num_mutants_list=(0, 2, 6), trials=10000, seed=123)
    for row in mc:
        assert row["abs_error"] < 0.02
        assert row["exact_theory_survival"] <= dualaudit_survival_bound(0.5, int(row["num_mutants"])) + 1e-15


def test_condorcet_majority_vote_inversion() -> None:
    for p in (0.1, 0.2, 0.3, 0.4, 0.49):
        assert majority_vote_3_error_prob(p) > 1.0 - p
    assert abs(majority_vote_3_error_prob(0.5) - 0.5) < 1e-15
    for p in (0.51, 0.6, 0.8):
        assert majority_vote_3_error_prob(p) < 1.0 - p


def test_grpo_group_metrics_degenerate_and_active() -> None:
    zero = grpo_group_metrics([0, 0, 0, 0], [0, 0, 0, 0])
    assert zero["is_active"] == 0.0 and zero["var_hat"] == 0.0
    one = grpo_group_metrics([1, 1, 1, 1], [1, 1, 1, 1])
    assert one["is_active"] == 0.0 and one["var_hat"] == 0.0
    mixed = grpo_group_metrics([1, 1, 0, 0], [1, 0, 0, 0])
    assert mixed["is_active"] == 1.0
    assert mixed["var_hat"] == 0.25
    assert mixed["fp_frac"] == 0.5


def test_determinism_reproducibility() -> None:
    cfg = SimConfig("test", "zoneopt_dualaudit", num_iters=60, group_size=8, seed=777)
    r1 = run_coevolution_sim(cfg)
    r2 = run_coevolution_sim(cfg)
    assert r1.final_ood_pass1 == r2.final_ood_pass1
    assert r1.final_diversity_entropy == r2.final_diversity_entropy
    assert r1.mean_effective_snr == r2.mean_effective_snr


def test_full_suite_and_dead_end_falsification() -> None:
    res = run_benchmark_suite(group_size=8, num_iters=300, seed=20261218)
    assert res["zoneopt_dualaudit"].final_ood_pass1 > res["static_human"].final_ood_pass1 + 0.30
    assert res["zoneopt_dualaudit"].hard_ood_pass1 > res["static_human"].hard_ood_pass1 * 8.0
    assert res["zoneopt_dualaudit"].final_reward_hack_rate == 0.0
    assert res["adversarial_fail"].final_active_group_frac == 0.0
    assert res["cooperative_success"].final_solve_rate > 0.98
    assert res["no_diversity"].final_diversity_entropy < 0.30
    assert res["majority_vote"].final_reward_hack_rate > 0.99
    assert res["majority_vote"].final_ood_pass1 < res["majority_vote"].initial_ood_pass1


def test_mutant_sweep_phase_transition() -> None:
    rows = run_mutant_sweep(mutants_list=(0, 1, 2, 6), group_size=8, num_iters=300, seed=20261218)
    by_m = {int(r["m"]): r for r in rows}
    assert by_m[0]["final_ood_pass1"] < 0.01
    assert by_m[1]["final_ood_pass1"] < 0.05
    assert by_m[6]["final_ood_pass1"] > 0.70
    assert by_m[6]["audit_leakage"] < 0.002
