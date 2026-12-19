"""Unit and parity tests for curriculum-data-mixing-online-bandit."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from simulator import DEFAULT_DOMAINS, marginal_gain, project_simplex_with_floor, run_curriculum_benchmark


def test_simplex_projection_respects_floor_and_sums_to_one():
    logits = np.array([10.0, -5.0, 0.0, 2.0, -10.0, 1.0])
    w = project_simplex_with_floor(logits, w_min=0.03)
    assert abs(np.sum(w) - 1.0) < 1e-12
    assert np.all(w >= 0.03 - 1e-12)


def test_marginal_gain_monotonically_decreasing():
    d = DEFAULT_DOMAINS[0]
    g0 = marginal_gain(d, 0.0, False)
    g1 = marginal_gain(d, 1.0, False)
    g2 = marginal_gain(d, 5.0, False)
    assert g0 > g1 > g2 > 0.0


def test_discounted_mirror_descent_beats_static_and_stationary_exp3():
    res = run_curriculum_benchmark()
    disc = res["Discounted-EXP3-MirrorDescent"]
    stat_exp3 = res["Stationary-Undiscounted-EXP3"]
    unif = res["Static-Uniform-Mix"]
    doremi = res["Static-Initial-DoReMi"]
    assert disc["dynamic_regret"] < stat_exp3["dynamic_regret"]
    assert disc["dynamic_regret"] < unif["dynamic_regret"]
    assert disc["dynamic_regret"] < doremi["dynamic_regret"]
    assert disc["phase2_regret"] < stat_exp3["phase2_regret"]


def test_sliding_window_ucb_beats_static_and_stationary_exp3():
    res = run_curriculum_benchmark()
    sw = res["SlidingWindow-UCB-ScalingMix"]
    stat_exp3 = res["Stationary-Undiscounted-EXP3"]
    assert sw["dynamic_regret"] < stat_exp3["dynamic_regret"]
    assert sw["phase2_regret"] < stat_exp3["phase2_regret"]
    assert sw["min_token_share"] >= 0.03 - 1e-6


def test_greedy_zero_explore_starves_domains_and_degrades_worst_loss():
    res = run_curriculum_benchmark()
    greedy = res["Greedy-Argmax-ZeroExplore"]
    disc = res["Discounted-EXP3-MirrorDescent"]
    assert greedy["min_token_share"] < 0.01
    assert greedy["worst_domain_loss"] > disc["worst_domain_loss"]
    assert greedy["dynamic_regret"] > disc["dynamic_regret"]
