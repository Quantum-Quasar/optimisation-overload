"""Pytest unit and parity suite for ttc-budget-forcing-lab."""

import math
import numpy as np
import pytest

from benchmark import (
    CALIBRATED_PRM,
    DEFAULT_HW,
    DEFAULT_TIERS,
    MIXED_WORKLOAD_WEIGHTS,
    NOISY_HACKING_PRM,
    PRMConfig,
    compute_beam_search_cost,
    compute_parallel_decode_cost,
    compute_s1_sequential_cost,
)
from algorithms import (
    run_bon_suite,
    run_confidence_early_exit_bon,
    run_mcts_search,
    run_prm_beam_search,
    run_s1_budget_forcing,
)
from theory import (
    StrategyPoint,
    analytical_bon_oracle_pass_at_n,
    analytical_bon_prm_max_accuracy,
    goodhart_extreme_value_gap,
    iso_latency_speedup_ratio,
    parallel_vs_sequential_crossover,
    s1_exact_markov_curve,
    s1_overthinking_cliff,
    solve_compute_optimal_allocation,
)


def test_step_probabilities_match_target_p0():
    for tier in DEFAULT_TIERS.values():
        assert math.isclose(float(np.prod(tier.step_success_probs)), tier.target_p0, rel_tol=1e-12)


def test_prm_analytical_auc_matches_monte_carlo():
    rng = np.random.default_rng(101)
    pos = CALIBRATED_PRM.score_step(np.ones(40000, dtype=bool), rng)
    neg = CALIBRATED_PRM.score_step(np.zeros(40000, dtype=bool), rng)
    assert abs(float(np.mean(pos > neg)) - CALIBRATED_PRM.analytical_step_auc) < 0.006


def test_kv_shared_beam_reduces_kv_and_beats_majority_on_hard():
    hard = DEFAULT_TIERS["hard"]
    bon = run_bon_suite(hard, CALIBRATED_PRM, DEFAULT_HW, n_samples=16, n_trials=1000, seed=7)
    beam = run_prm_beam_search(hard, CALIBRATED_PRM, DEFAULT_HW, beam_width=4, branch_factor=4, n_trials=1000, seed=7)
    assert beam.kv_savings_ratio > 2.5
    assert beam.accuracy > bon["prm_weighted"].accuracy > bon["majority"].accuracy
    assert bon["majority"].accuracy < 0.05  # Dominant distractor collapses unweighted majority


def test_s1_overthinking_cliff_exact_order():
    easy_c = s1_overthinking_cliff(DEFAULT_TIERS["easy"])
    med_c = s1_overthinking_cliff(DEFAULT_TIERS["medium"])
    hard_c = s1_overthinking_cliff(DEFAULT_TIERS["hard"])
    assert easy_c["r_star"] == 0
    assert med_c["r_star"] == 2
    assert hard_c["r_star"] == 4
    assert easy_c["r_star"] < med_c["r_star"] < hard_c["r_star"]
    assert easy_c["overforcing_drop_from_peak"] < -0.50


def test_s1_markov_matches_simulation():
    med = DEFAULT_TIERS["medium"]
    exact = s1_exact_markov_curve(med, max_revisions=4)
    sim = run_s1_budget_forcing(med, DEFAULT_HW, n_revisions=2, n_trials=30000, seed=99)
    assert abs(sim.accuracy - float(exact[2])) < 0.008


def test_noisy_prm_goodhart_collapse_below_majority():
    med = DEFAULT_TIERS["medium"]
    bad_prm = PRMConfig(mu_signal=1.0, sigma_prm=2.6, hack_bias=3.15, hack_prob=0.35, aggregation="min")
    bon = run_bon_suite(med, bad_prm, DEFAULT_HW, n_samples=16, n_trials=1500, seed=13)
    beam = run_prm_beam_search(med, bad_prm, DEFAULT_HW, beam_width=4, branch_factor=4, n_trials=1500, seed=13)
    assert goodhart_extreme_value_gap(10, 1.0, 2.6, 3.15, 0.35) > 4.0
    assert bon["prm_max"].accuracy < bon["majority"].accuracy - 0.10
    assert beam.accuracy < bon["majority"].accuracy - 0.05


def test_parallel_bon_beats_sequential_s1_latency():
    res = iso_latency_speedup_ratio(DEFAULT_HW, n_parallel=8, n_revisions=3)
    assert res["latency_advantage_parallel_vs_s1"] > 1.9
    assert res["parallel_tflops"] > res["sequential_tflops"]


def test_mcts_sequential_latency_wall():
    hard = DEFAULT_TIERS["hard"]
    mcts = run_mcts_search(hard, CALIBRATED_PRM, DEFAULT_HW, n_simulations=24, rollout_depth=2, n_trials=80, seed=5)
    beam = run_prm_beam_search(hard, CALIBRATED_PRM, DEFAULT_HW, beam_width=4, branch_factor=4, n_trials=500, seed=5)
    assert mcts.latency_s > 10.0 * beam.latency_s
    assert mcts.accuracy < beam.accuracy


def test_early_exit_saves_easy_compute():
    easy = DEFAULT_TIERS["easy"]
    bon16 = run_bon_suite(easy, CALIBRATED_PRM, DEFAULT_HW, n_samples=16, n_trials=1000, seed=21)["prm_weighted"]
    ee16 = run_confidence_early_exit_bon(easy, CALIBRATED_PRM, DEFAULT_HW, n_max=16, conf_threshold=-0.50, n_trials=1000, seed=21)
    assert ee16.tflops < 0.70 * bon16.tflops
    assert ee16.accuracy >= bon16.accuracy - 0.015


def test_crossover_monotonicity_in_prm_noise():
    low_noise = parallel_vs_sequential_crossover(p0=0.15, n_parallel=8, prm_sigma=0.6)
    high_noise = parallel_vs_sequential_crossover(p0=0.15, n_parallel=8, prm_sigma=2.4)
    # Higher PRM noise lowers the revision gain threshold Delta_rev* needed for s1 to win
    assert high_noise["delta_rev_star"] < low_noise["delta_rev_star"]
    assert analytical_bon_oracle_pass_at_n(0.15, 8) >= low_noise["p_parallel_bon"]


def test_compute_optimal_allocator_respects_budget_and_slo():
    opts = {
        "easy": [
            StrategyPoint("easy", "N1", 50.0, 5.0, 0.85),
            StrategyPoint("easy", "N16", 600.0, 5.5, 0.99),
        ],
        "medium": [
            StrategyPoint("medium", "N1", 50.0, 5.0, 0.40),
            StrategyPoint("medium", "Beam", 200.0, 5.5, 0.92),
        ],
        "hard": [
            StrategyPoint("hard", "N1", 50.0, 5.0, 0.08),
            StrategyPoint("hard", "Beam", 400.0, 5.6, 0.95),
            StrategyPoint("hard", "SlowMCTS", 300.0, 65.0, 0.98),
        ],
    }
    pol, acc, tf, max_lat = solve_compute_optimal_allocation(
        opts, MIXED_WORKLOAD_WEIGHTS, budget_tflops=170.0, max_latency_s=10.0
    )
    assert tf <= 170.0 + 1e-9
    assert max_lat <= 10.0 + 1e-9
    assert pol["easy"].strategy_name == "N1"
    assert pol["hard"].strategy_name == "Beam"
    assert pol["hard"].strategy_name != "SlowMCTS"
