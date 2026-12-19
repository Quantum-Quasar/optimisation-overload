"""Unit and statistical-parity tests for `eval-harness-adaptive-item-select/`."""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    BenchmarkItem,
    build_item_bank,
    eap_posterior,
    irt_fisher_info,
    make_eap_grid,
    run_cat_mfi_eap,
    run_full_benchmark,
    run_stratified_cost_aware_cat,
)


def test_fisher_info_maximized_when_difficulty_matches_ability():
    item_match = BenchmarkItem(0, a=1.5, b=1.0, domain=0, tokens=500.0)
    item_far = BenchmarkItem(1, a=1.5, b=-2.0, domain=0, tokens=500.0)
    assert abs(irt_fisher_info(1.0, item_match) - (1.5 ** 2) * 0.25) < 1e-14
    assert irt_fisher_info(1.0, item_match) > 10.0 * irt_fisher_info(1.0, item_far)


def test_eap_posterior_stays_finite_on_all_ones_or_all_zeros():
    bank = build_item_bank(20, seed=1)
    grid, prior_lp = make_eap_grid()
    all_ones = [(it, 1) for it in bank[:5]]
    all_zeros = [(it, 0) for it in bank[:5]]
    m1, se1 = eap_posterior(all_ones, grid, prior_lp)
    m0, se0 = eap_posterior(all_zeros, grid, prior_lp)
    assert -4.5 < m0 < 0.0 < m1 < 4.5
    assert 0.0 < se1 < 1.5 and 0.0 < se0 < 1.5


def test_stratified_cost_aware_cat_preserves_exact_domain_balance():
    bank = build_item_bank(400, seed=4731)
    grid, prior_lp = make_eap_grid()
    res = run_stratified_cost_aware_cat(bank, 1.2, 40, random.Random(99), grid, prior_lp)
    assert res["exact_domain_balanced"] == 1.0
    assert res["se"] < 0.25


def test_cat_mfi_eap_accurate_at_frontier_theta():
    bank = build_item_bank(1000, seed=4731)
    grid, prior_lp = make_eap_grid()
    res = run_cat_mfi_eap(bank, 2.5, 100, random.Random(7), grid, prior_lp)
    assert abs(res["theta_hat"] - 2.5) < 0.30
    assert res["se"] < 0.15


def test_full_benchmark_beats_all_falsified_baselines():
    res = run_full_benchmark()
    assert res["item_compute_reduction_x"] == 10.0
    assert res["algo1_vs_f1_se_tightening_x"] > 1.9
    assert res["algo1_vs_f2_frontier_se_tightening_x"] > 3.5
    assert res["algo2_stratified_cost_cat"]["token_reduction_vs_full_x"] > 17.0
    assert res["f3_mle_divergence"]["f3_mle_divergence_rate"] > 0.80
