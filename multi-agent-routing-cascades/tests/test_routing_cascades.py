"""Unit and property tests for multi-agent-routing-cascades."""

from __future__ import annotations

import numpy as np
import pytest

from algorithms import (
    eval_confidence_cascade,
    eval_conformal_deferral,
    eval_hybrid_router_cascade,
    eval_moa_ensemble,
    eval_pre_generation_router,
    eval_single_model,
)
from models import (
    HEAVY_LLM_ROUTER_70B,
    LIGHTWEIGHT_MF_ROUTER,
    MODEL_FRONTIER_400B,
    MODEL_MID_70B,
    MODEL_SMALL_8B,
    generate_workload,
)
from theory import (
    analytical_gaussian_cascade_crossover_ratio,
    clopper_pearson_ucb,
    compute_ece,
    compute_roc_auc,
    conformal_risk_control_threshold,
    exact_cascade_vs_prerouter_utility,
    extract_pareto_frontier,
    lagrange_multitier_selection,
    moa_exact_analytical_accuracy,
    moa_exact_cost_and_latency,
    optimal_pre_router_threshold,
    pac_ltt_deferral_threshold,
    solve_lagrange_2tier_budget,
)


@pytest.fixture(scope="module")
def small_dataset():
    return generate_workload(n_queries=6_000, seed=123)


def test_workload_marginal_accuracies_match_spec(small_dataset):
    """Empirical tier accuracies match model specifications within Monte Carlo tolerance."""
    for model in (MODEL_SMALL_8B, MODEL_MID_70B, MODEL_FRONTIER_400B):
        for t in range(4):
            mask = small_dataset.tiers == t
            emp_acc = float(np.mean(small_dataset.correct[model.name][mask]))
            assert abs(emp_acc - model.tier_accuracy[t]) < 0.04


def test_lagrange_2tier_knapsack_dominates_random(small_dataset):
    """Exact Neyman-Pearson / Lagrange router beats random routing at identical cost budget."""
    dp = small_dataset.pre_router_prob["frontier_400b"] - small_dataset.pre_router_prob["small_8b"]
    cw = small_dataset.cost_usd["small_8b"]
    cs = small_dataset.cost_usd["frontier_400b"]
    budget = float(np.mean(cw)) + 0.30 * float(np.mean(cs - cw))

    lam_star, mask = solve_lagrange_2tier_budget(dp, cw, cs, budget)
    assert lam_star > 0.0
    actual_cost = float(np.mean(np.where(mask, cs, cw)))
    assert actual_cost <= budget + 1e-6

    opt_acc = float(np.mean(np.where(mask, small_dataset.correct["frontier_400b"], small_dataset.correct["small_8b"])))
    rng = np.random.default_rng(7)
    rand_mask = rng.random(len(dp)) < np.mean(mask)
    rand_acc = float(np.mean(np.where(rand_mask, small_dataset.correct["frontier_400b"], small_dataset.correct["small_8b"])))
    assert opt_acc > rand_acc + 0.04


def test_optimal_threshold_and_multitier_selection():
    """Verify exact Bayes threshold formula and multi-tier argmax utility."""
    assert pytest.approx(optimal_pre_router_threshold(50.0, 0.001, 0.011)) == 0.5
    probs = np.array([[0.90, 0.95, 0.99], [0.20, 0.55, 0.90]])
    costs = np.array([[0.0001, 0.0008, 0.010], [0.0001, 0.0008, 0.010]])
    # High lambda -> prefers cheap tiers on easy query, mid tier on hard query
    chosen = lagrange_multitier_selection(probs, costs, lam=100.0)
    assert chosen[0] == 0
    assert chosen[1] == 1
    # Zero lambda -> always picks highest accuracy (Frontier)
    assert np.all(lagrange_multitier_selection(probs, costs, lam=0.0) == 2)


def test_cascade_vs_prerouter_crossover_exactness():
    """Exact Gaussian call-option crossover matches Monte Carlo sign flip."""
    r_star = analytical_gaussian_cascade_crossover_ratio(
        mu_delta=0.25, sigma_pre=0.18, sigma_post=0.30, lam=40.0, cost_strong=0.01, router_cost=0.0
    )
    assert 0.05 < r_star < 0.80
    rng = np.random.default_rng(99)
    z_pre = rng.normal(0.25, 0.18, size=80_000)
    z_post = rng.normal(0.25, 0.30, size=80_000)
    below = exact_cascade_vs_prerouter_utility(z_pre, z_post, (r_star - 0.05) * 0.01, 0.01, 0.0, 40.0)
    above = exact_cascade_vs_prerouter_utility(z_pre, z_post, (r_star + 0.05) * 0.01, 0.01, 0.0, 40.0)
    assert below.cascade_beats_prerouter
    assert not above.cascade_beats_prerouter


def test_conformal_risk_control_and_pac_ltt_bounds(small_dataset):
    """CRC and PAC-LTT control empirical excess risk <= alpha on exchangeable splits."""
    rng = np.random.default_rng(11)
    alpha = 0.03
    crc_risks = []
    ltt_risks = []
    for _ in range(30):
        perm = rng.permutation(small_dataset.n_queries)
        cal, test = perm[:1500], perm[1500:]
        _, m_crc = eval_conformal_deferral(small_dataset, "small_8b", "frontier_400b", cal, test, alpha=alpha, mode="crc")
        _, m_ltt = eval_conformal_deferral(small_dataset, "small_8b", "frontier_400b", cal, test, alpha=alpha, mode="pac_ltt", delta=0.05)
        crc_risks.append(m_crc.excess_error_over_frontier)
        ltt_risks.append(m_ltt.excess_error_over_frontier)
    assert float(np.mean(crc_risks)) <= alpha + 0.002
    assert float(np.mean(np.array(ltt_risks) <= alpha)) >= 0.90
    # Verify Clopper-Pearson monotonicity
    assert clopper_pearson_ucb(5, 1000, 0.05) < clopper_pearson_ucb(10, 1000, 0.05)


def test_moa_analytical_matches_simulation_and_correlation_degrades_accuracy(small_dataset):
    """MoA analytical Gaussian copula matches MC and shows monotone degradation with rho."""
    hard_idx = np.where(small_dataset.tiers == 2)[0]
    acc_rho0, p_all_0, _ = moa_exact_analytical_accuracy(5, 0.56, 0.0)
    acc_rho8, p_all_8, _ = moa_exact_analytical_accuracy(5, 0.56, 0.80)
    assert acc_rho0 > acc_rho8 + 0.15
    assert p_all_8 > p_all_0 + 0.15

    mc_res = eval_moa_ensemble(
        small_dataset, MODEL_MID_70B, MODEL_FRONTIER_400B, k_proposers=5, correlation_rho=0.50, indices=hard_idx, seed=55
    )
    ana_acc, _, _ = moa_exact_analytical_accuracy(5, MODEL_MID_70B.tier_accuracy[2], 0.50)
    assert abs(mc_res.accuracy - ana_acc) < 0.03

    # Exact aggregator token inflation check
    cost_moa, agg_in = moa_exact_cost_and_latency(3, 10.0, 10.0, 10.0, 10.0, 600.0, 250.0)
    assert agg_in == 600.0 + 3 * 250.0 + 40.0
    assert cost_moa > 4.0 * MODEL_FRONTIER_400B.query_cost(600.0, 250.0)


def test_hybrid_reduces_tail_latency_vs_pure_cascade(small_dataset):
    """Hybrid Pre-Router + Cascade reduces p99 latency vs pure 2-tier Cascade."""
    cas = eval_confidence_cascade(small_dataset, ["small_8b", "frontier_400b"], thresholds=[0.90], calibrated=True)
    hyb = eval_hybrid_router_cascade(
        small_dataset, "small_8b", "frontier_400b", pre_direct_strong_tau=0.40, pre_direct_weak_tau=0.03, cascade_theta=0.90
    )
    assert hyb.p99_latency_ms < cas.p99_latency_ms


def test_dead_end_heavy_router_exceeds_cheap_model():
    """Heavy 70B LLM-as-a-router costs and takes longer than 8B itself on short prompts."""
    ds_short = generate_workload(n_queries=2_000, mean_input_tokens=80.0, mean_output_tokens=40.0, seed=19)
    m8 = eval_single_model(ds_short, "small_8b")
    m_heavy = eval_pre_generation_router(ds_short, ["small_8b", "frontier_400b"], lam=50.0, router_profile=HEAVY_LLM_ROUTER_70B)
    m_light = eval_pre_generation_router(ds_short, ["small_8b", "frontier_400b"], lam=50.0, router_profile=LIGHTWEIGHT_MF_ROUTER)
    assert m_heavy.avg_cost_usd > m_light.avg_cost_usd
    assert float(np.mean(HEAVY_LLM_ROUTER_70B.query_cost(ds_short.input_tokens))) > 10.0 * m8.avg_cost_usd


def test_ece_roc_auc_and_pareto_utilities(small_dataset):
    """Sanity-check ECE, ROC-AUC, and Pareto frontier extraction."""
    ece_cal = compute_ece(small_dataset.post_conf_calibrated["small_8b"], small_dataset.correct["small_8b"])
    ece_uncal = compute_ece(small_dataset.post_conf_uncalibrated["small_8b"], small_dataset.correct["small_8b"])
    assert ece_cal < 0.03
    assert ece_uncal > ece_cal
    auc = compute_roc_auc(small_dataset.post_conf_calibrated["small_8b"], small_dataset.correct["small_8b"])
    assert auc > 0.88

    pts = [(1.0, 0.70, "a"), (2.0, 0.65, "dominated"), (2.0, 0.85, "b"), (5.0, 0.92, "c")]
    pf = extract_pareto_frontier(pts)
    assert [p[2] for p in pf] == ["a", "b", "c"]
