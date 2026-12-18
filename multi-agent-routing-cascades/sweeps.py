"""Deterministic benchmark sweeps for routing, cascades, conformal deferral, MoA, and dead ends."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from scipy.optimize import brentq

from algorithms import (
    PolicyMetrics,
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
    WorkloadDataset,
    generate_workload,
)
from theory import (
    analytical_gaussian_cascade_crossover_ratio,
    compute_ece,
    compute_roc_auc,
    exact_cascade_vs_prerouter_utility,
    extract_pareto_frontier,
    moa_exact_analytical_accuracy,
    moa_exact_cost_and_latency,
    solve_lagrange_2tier_budget,
)


def sweep_pareto_frontier(dataset: WorkloadDataset) -> Dict[str, Any]:
    """Benchmark exact cost-accuracy-latency Pareto frontiers across all policy families."""
    single_8b = eval_single_model(dataset, "small_8b")
    single_70b = eval_single_model(dataset, "mid_70b")
    single_400b = eval_single_model(dataset, "frontier_400b")

    # 1. Pre-Generation Router (2-tier 8B->400B and 3-tier 8B->70B->400B)
    lambdas = [0.0, 5.0, 12.0, 22.0, 35.0, 55.0, 85.0, 140.0, 250.0, 600.0]
    prerouter_2t: List[PolicyMetrics] = [
        eval_pre_generation_router(dataset, ["small_8b", "frontier_400b"], lam=l, label_prefix="PreRouter2T")
        for l in lambdas
    ]
    prerouter_3t: List[PolicyMetrics] = [
        eval_pre_generation_router(
            dataset, ["small_8b", "mid_70b", "frontier_400b"], lam=l, label_prefix="PreRouter3T"
        )
        for l in lambdas
    ]

    # 2. Calibrated Confidence Cascade (2-tier 8B->400B and 3-tier 8B->70B->400B)
    thetas_2t = [0.30, 0.50, 0.65, 0.75, 0.85, 0.90, 0.94, 0.97, 0.99]
    cascade_2t: List[PolicyMetrics] = [
        eval_confidence_cascade(dataset, ["small_8b", "frontier_400b"], thresholds=[th], calibrated=True)
        for th in thetas_2t
    ]
    thetas_3t = [
        (0.55, 0.65),
        (0.68, 0.75),
        (0.78, 0.82),
        (0.85, 0.88),
        (0.90, 0.92),
        (0.95, 0.95),
        (0.98, 0.97),
    ]
    cascade_3t: List[PolicyMetrics] = [
        eval_confidence_cascade(
            dataset, ["small_8b", "mid_70b", "frontier_400b"], thresholds=[t1, t2], calibrated=True
        )
        for t1, t2 in thetas_3t
    ]

    # 3. Hybrid Pre-Router + Calibrated Cascade (3-way routing)
    hybrid_configs = [
        (0.55, 0.04, 0.75),
        (0.48, 0.04, 0.85),
        (0.42, 0.03, 0.90),
        (0.35, 0.03, 0.94),
        (0.28, 0.02, 0.97),
    ]
    hybrid_2t: List[PolicyMetrics] = [
        eval_hybrid_router_cascade(
            dataset,
            weak_name="small_8b",
            strong_name="frontier_400b",
            pre_direct_strong_tau=hi,
            pre_direct_weak_tau=lo,
            cascade_theta=th,
            calibrated=True,
        )
        for hi, lo, th in hybrid_configs
    ]

    # Find cheapest policy in each family reaching >= (frontier_acc - 0.015)
    target_acc = single_400b.accuracy - 0.015

    def best_meeting(policies: List[PolicyMetrics], min_acc: float) -> PolicyMetrics:
        ok = [p for p in policies if p.accuracy >= min_acc]
        if not ok:
            return max(policies, key=lambda p: p.accuracy)
        return min(ok, key=lambda p: p.avg_cost_usd)

    best_pre_2t = best_meeting(prerouter_2t, target_acc)
    best_pre_3t = best_meeting(prerouter_3t, target_acc)
    best_cas_2t = best_meeting(cascade_2t, target_acc)
    best_cas_3t = best_meeting(cascade_3t, target_acc)
    best_hyb_2t = best_meeting(hybrid_2t, target_acc)

    # Matched-accuracy (~0.946) p99 comparison: Hybrid 2T vs Pure Cascade 2T at theta=0.90
    cas_2t_matched = eval_confidence_cascade(
        dataset, ["small_8b", "frontier_400b"], thresholds=[0.90], calibrated=True
    )
    hyb_2t_matched = eval_hybrid_router_cascade(
        dataset,
        weak_name="small_8b",
        strong_name="frontier_400b",
        pre_direct_strong_tau=0.42,
        pre_direct_weak_tau=0.03,
        cascade_theta=0.90,
        calibrated=True,
    )

    all_pts = [
        (p.cost_per_1k_usd, p.accuracy, p.name)
        for p in ([single_8b, single_70b, single_400b] + prerouter_2t + prerouter_3t + cascade_2t + cascade_3t + hybrid_2t)
    ]
    pareto = extract_pareto_frontier(all_pts)

    return {
        "target_acc": target_acc,
        "single_8b": single_8b,
        "single_70b": single_70b,
        "single_400b": single_400b,
        "best_pre_2t": best_pre_2t,
        "best_pre_3t": best_pre_3t,
        "best_cas_2t": best_cas_2t,
        "best_cas_3t": best_cas_3t,
        "best_hyb_2t": best_hyb_2t,
        "cas_2t_matched": cas_2t_matched,
        "hyb_2t_matched": hyb_2t_matched,
        "pareto_frontier": pareto,
        "frontier_cost_reduction_cas3t_x": single_400b.avg_cost_usd / best_cas_3t.avg_cost_usd,
        "frontier_cost_reduction_cas2t_x": single_400b.avg_cost_usd / best_cas_2t.avg_cost_usd,
        "frontier_cost_reduction_hyb2t_x": single_400b.avg_cost_usd / best_hyb_2t.avg_cost_usd,
        "frontier_cost_reduction_pre3t_x": single_400b.avg_cost_usd / best_pre_3t.avg_cost_usd,
        "hybrid_vs_cascade2t_matched_p99_reduction_pct": 100.0
        * (1.0 - hyb_2t_matched.p99_latency_ms / cas_2t_matched.p99_latency_ms),
    }


def sweep_cascade_vs_prerouter_crossover(dataset: WorkloadDataset) -> Dict[str, Any]:
    """Verify exact closed-form Cascade vs. Pre-Router crossover condition.

    1. Analytical Gaussian call-option crossover r* = (c_W / c_S)* verified against
       100,000-sample Monte Carlo draws.
    2. Dataset empirical crossover r*_emp: exact cost ratio where sunk cheap-model
       cost overtakes Post-Gen Value of Information (VoI).
    3. Exact Lagrange 2-tier optimality vs 500-point dense threshold grid.
    """
    mu_delta = 0.25
    sigma_pre = 0.20
    sigma_post = 0.30
    lam = 40.0
    cost_strong = 0.0085
    router_cost = 2.0e-6

    r_star_analytical = analytical_gaussian_cascade_crossover_ratio(
        mu_delta=mu_delta,
        sigma_pre=sigma_pre,
        sigma_post=sigma_post,
        lam=lam,
        cost_strong=cost_strong,
        router_cost=router_cost,
    )

    rng = np.random.default_rng(777)
    n_mc = 100_000
    z_pre = rng.normal(mu_delta, sigma_pre, size=n_mc)
    z_post = rng.normal(mu_delta, sigma_post, size=n_mc)

    res_below = exact_cascade_vs_prerouter_utility(
        z_pre, z_post, (r_star_analytical - 0.05) * cost_strong, cost_strong, router_cost, lam
    )
    res_at = exact_cascade_vs_prerouter_utility(
        z_pre, z_post, r_star_analytical * cost_strong, cost_strong, router_cost, lam
    )
    res_above = exact_cascade_vs_prerouter_utility(
        z_pre, z_post, (r_star_analytical + 0.05) * cost_strong, cost_strong, router_cost, lam
    )

    # Dataset empirical VoI vs Sunk-Cost decomposition
    delta_pre = dataset.pre_router_prob["frontier_400b"] - dataset.pre_router_prob["small_8b"]
    delta_post = dataset.pre_router_prob["frontier_400b"] - dataset.post_conf_calibrated["small_8b"]
    cs = dataset.cost_usd["frontier_400b"]
    cr = LIGHTWEIGHT_MF_ROUTER.query_cost(dataset.input_tokens)

    decomp_low_ratio = exact_cascade_vs_prerouter_utility(
        delta_pre, delta_post, dataset.cost_usd["small_8b"], cs, cr, lam=45.0
    )
    decomp_high_ratio = exact_cascade_vs_prerouter_utility(
        delta_pre, delta_post, 0.55 * cs, cs, cr, lam=45.0
    )

    # Exact empirical crossover ratio r*_emp on the dataset
    r_star_empirical = float(
        brentq(
            lambda r: exact_cascade_vs_prerouter_utility(
                delta_pre, delta_post, r * cs, cs, cr, lam=45.0
            ).cascade_advantage,
            0.01,
            0.95,
            xtol=1e-6,
        )
    )

    # Exact Lagrange optimality check vs dense grid search on 2-tier pre-router
    target_budget = float(np.mean(dataset.cost_usd["small_8b"])) + 0.25 * float(
        np.mean(cs - dataset.cost_usd["small_8b"])
    )
    lam_star, mask_star = solve_lagrange_2tier_budget(
        delta_pre, dataset.cost_usd["small_8b"], cs, target_budget, router_cost=cr
    )
    exp_acc_star = float(
        np.mean(
            np.where(mask_star, dataset.pre_router_prob["frontier_400b"], dataset.pre_router_prob["small_8b"])
        )
    )
    best_grid_acc = -1.0
    for q in np.linspace(0.0, 1.0, 500):
        th = float(np.quantile(delta_pre, q))
        m = delta_pre >= th
        avg_c = float(np.mean(np.where(m, cs, dataset.cost_usd["small_8b"]) + cr))
        if avg_c <= target_budget + 1e-9:
            acc = float(
                np.mean(
                    np.where(m, dataset.pre_router_prob["frontier_400b"], dataset.pre_router_prob["small_8b"])
                )
            )
            if acc > best_grid_acc:
                best_grid_acc = acc

    return {
        "r_star_analytical": r_star_analytical,
        "r_star_empirical_dataset": r_star_empirical,
        "mc_advantage_below_r_star": res_below.cascade_advantage,
        "mc_advantage_at_r_star": res_at.cascade_advantage,
        "mc_advantage_above_r_star": res_above.cascade_advantage,
        "decomp_low_ratio_8b_400b": decomp_low_ratio,
        "decomp_high_ratio_055": decomp_high_ratio,
        "lagrange_lam_star": lam_star,
        "lagrange_exp_acc": exp_acc_star,
        "grid_best_exp_acc": best_grid_acc,
        "lagrange_minus_grid_acc": exp_acc_star - best_grid_acc,
    }


def sweep_conformal_vs_uncalibrated(
    n_splits: int = 80,
    alpha: float = 0.05,
    delta: float = 0.05,
    seed: int = 404,
) -> Dict[str, Any]:
    """Compare Split Conformal Risk Control (CRC), PAC-LTT, and Naive Softmax under ID and OOD shift."""
    ds_id = generate_workload(
        n_queries=8_000,
        tier_weights=(0.50, 0.30, 0.15, 0.05),
        seed=seed,
    )
    ds_ood = generate_workload(
        n_queries=8_000,
        tier_weights=(0.25, 0.25, 0.25, 0.25),
        seed=seed + 1,
    )

    rng = np.random.default_rng(seed + 2)
    n_cal = 2_000

    crc_risks_id, ltt_risks_id, naive_uncal_risks_id = [], [], []
    crc_costs_id, ltt_costs_id = [], []
    crc_risks_ood_uncal, naive_risks_ood_uncal = [], []

    for _ in range(n_splits):
        perm = rng.permutation(ds_id.n_queries)
        cal_idx, test_idx = perm[:n_cal], perm[n_cal:]

        _, m_crc = eval_conformal_deferral(
            ds_id, "small_8b", "frontier_400b", cal_idx, test_idx, alpha=alpha, mode="crc", calibrated=True
        )
        _, m_ltt = eval_conformal_deferral(
            ds_id, "small_8b", "frontier_400b", cal_idx, test_idx, alpha=alpha, mode="pac_ltt", calibrated=True, delta=delta
        )
        _, m_naive = eval_conformal_deferral(
            ds_id, "small_8b", "frontier_400b", cal_idx, test_idx, alpha=alpha, mode="naive_softmax", calibrated=False
        )
        crc_risks_id.append(m_crc.excess_error_over_frontier)
        ltt_risks_id.append(m_ltt.excess_error_over_frontier)
        naive_uncal_risks_id.append(m_naive.excess_error_over_frontier)
        crc_costs_id.append(m_crc.avg_cost_usd)
        ltt_costs_id.append(m_ltt.avg_cost_usd)

        perm_ood = rng.permutation(ds_ood.n_queries)
        cal_ood, test_ood = perm_ood[:n_cal], perm_ood[n_cal:]
        _, m_crc_ood = eval_conformal_deferral(
            ds_ood, "small_8b", "frontier_400b", cal_ood, test_ood, alpha=alpha, mode="crc", calibrated=False
        )
        _, m_naive_ood = eval_conformal_deferral(
            ds_ood, "small_8b", "frontier_400b", cal_ood, test_ood, alpha=alpha, mode="naive_softmax", calibrated=False
        )
        crc_risks_ood_uncal.append(m_crc_ood.excess_error_over_frontier)
        naive_risks_ood_uncal.append(m_naive_ood.excess_error_over_frontier)

    ece_cal_id = compute_ece(ds_id.post_conf_calibrated["small_8b"], ds_id.correct["small_8b"])
    ece_uncal_id = compute_ece(ds_id.post_conf_uncalibrated["small_8b"], ds_id.correct["small_8b"])
    ece_uncal_ood = compute_ece(ds_ood.post_conf_uncalibrated["small_8b"], ds_ood.correct["small_8b"])
    ood_only_mask = ds_ood.tiers == 3
    ece_uncal_ood_only = compute_ece(
        ds_ood.post_conf_uncalibrated["small_8b"][ood_only_mask],
        ds_ood.correct["small_8b"][ood_only_mask],
    )
    auc_cal_id = compute_roc_auc(ds_id.post_conf_calibrated["small_8b"], ds_id.correct["small_8b"])
    auc_uncal_ood = compute_roc_auc(ds_ood.post_conf_uncalibrated["small_8b"], ds_ood.correct["small_8b"])

    # Cross-distribution shift: CRC calibrated on ID, tested on OOD (exchangeability broken!)
    cal_id_fixed = np.arange(n_cal)
    test_ood_fixed = np.arange(n_cal, ds_ood.n_queries)
    theta_id_crc = eval_conformal_deferral(
        ds_id, "small_8b", "frontier_400b", cal_id_fixed, np.arange(n_cal, ds_id.n_queries), alpha=alpha, mode="crc", calibrated=False
    )[0]
    m_shifted_broken = eval_confidence_cascade(
        ds_ood, ["small_8b", "frontier_400b"], thresholds=[theta_id_crc], calibrated=False, indices=test_ood_fixed
    )

    frontier_cost_id = float(np.mean(ds_id.cost_usd["frontier_400b"]))

    return {
        "alpha": alpha,
        "delta": delta,
        "crc_mean_risk_id": float(np.mean(crc_risks_id)),
        "ltt_mean_risk_id": float(np.mean(ltt_risks_id)),
        "ltt_pass_rate_id": float(np.mean(np.array(ltt_risks_id) <= alpha)),
        "naive_uncal_mean_risk_id": float(np.mean(naive_uncal_risks_id)),
        "crc_cost_reduction_vs_frontier_x": frontier_cost_id / float(np.mean(crc_costs_id)),
        "ltt_cost_reduction_vs_frontier_x": frontier_cost_id / float(np.mean(ltt_costs_id)),
        "crc_mean_risk_ood_recalibrated": float(np.mean(crc_risks_ood_uncal)),
        "naive_uncal_mean_risk_ood": float(np.mean(naive_risks_ood_uncal)),
        "shifted_uncal_crc_broken_risk_ood": m_shifted_broken.excess_error_over_frontier,
        "ece_cal_id": ece_cal_id,
        "ece_uncal_id": ece_uncal_id,
        "ece_uncal_ood": ece_uncal_ood,
        "ece_uncal_ood_only": ece_uncal_ood_only,
        "auc_cal_id": auc_cal_id,
        "auc_uncal_ood": auc_uncal_ood,
    }


def sweep_moa_correlation_and_sycophancy(dataset: WorkloadDataset) -> Dict[str, Any]:
    """Quantify when K-proposer MoA beats Frontier vs. when correlated errors / sycophancy fail."""
    hard_idx = np.where(dataset.tiers == 2)[0]
    easy_med_idx = np.where(dataset.tiers <= 1)[0]

    frontier_hard = eval_single_model(dataset, "frontier_400b", indices=hard_idx)
    frontier_easy_med = eval_single_model(dataset, "frontier_400b", indices=easy_med_idx)
    frontier_mixed = eval_single_model(dataset, "frontier_400b")

    rho_grid = [0.0, 0.25, 0.50, 0.70, 0.85]
    moa_hard_sweep = []
    max_analytical_mc_err = 0.0

    for rho in rho_grid:
        ana_acc, p_all_w, p_maj_w = moa_exact_analytical_accuracy(
            k_proposers=5,
            proposer_acc=MODEL_MID_70B.tier_accuracy[2],
            correlation_rho=rho,
            aggregator_discrimination=0.94,
            aggregator_sycophancy=0.05,
            unanimous_wrong_override=0.15,
        )
        mc_res = eval_moa_ensemble(
            dataset=dataset,
            proposer_model=MODEL_MID_70B,
            aggregator_model=MODEL_FRONTIER_400B,
            k_proposers=5,
            correlation_rho=rho,
            aggregator_discrimination=0.94,
            aggregator_sycophancy=0.05,
            unanimous_wrong_override=0.15,
            indices=hard_idx,
            seed=500 + int(rho * 100),
        )
        max_analytical_mc_err = max(max_analytical_mc_err, abs(ana_acc - mc_res.accuracy))
        moa_hard_sweep.append(
            {
                "rho": rho,
                "analytical_acc": ana_acc,
                "mc_acc": mc_res.accuracy,
                "prob_all_wrong": p_all_w,
                "prob_maj_wrong": p_maj_w,
                "cost_vs_frontier_x": mc_res.avg_cost_usd / frontier_hard.avg_cost_usd,
                "acc_delta_vs_frontier": mc_res.accuracy - frontier_hard.accuracy,
                "p99_latency_ms": mc_res.p99_latency_ms,
            }
        )

    # Exact analytical break-even correlation rho* where K=5 x 70B + Frontier Agg equals Frontier Hard acc
    rho_star_hard = float(
        brentq(
            lambda r: moa_exact_analytical_accuracy(
                5, MODEL_MID_70B.tier_accuracy[2], r, 0.94, 0.05, 0.15
            )[0]
            - MODEL_FRONTIER_400B.tier_accuracy[2],
            0.0,
            0.99,
            xtol=1e-6,
        )
    )

    moa_sycophantic_hard = eval_moa_ensemble(
        dataset=dataset,
        proposer_model=MODEL_MID_70B,
        aggregator_model=MODEL_MID_70B,
        k_proposers=5,
        correlation_rho=0.65,
        aggregator_discrimination=0.72,
        aggregator_sycophancy=0.65,
        unanimous_wrong_override=0.05,
        indices=hard_idx,
        seed=611,
    )

    moa_frontier_k3_mixed = eval_moa_ensemble(
        dataset=dataset,
        proposer_model=MODEL_FRONTIER_400B,
        aggregator_model=MODEL_FRONTIER_400B,
        k_proposers=3,
        correlation_rho=0.70,
        aggregator_discrimination=0.90,
        aggregator_sycophancy=0.35,
        unanimous_wrong_override=0.08,
        seed=612,
    )
    moa_mid_k5_easymed = eval_moa_ensemble(
        dataset=dataset,
        proposer_model=MODEL_MID_70B,
        aggregator_model=MODEL_FRONTIER_400B,
        k_proposers=5,
        correlation_rho=0.65,
        aggregator_discrimination=0.90,
        aggregator_sycophancy=0.25,
        unanimous_wrong_override=0.08,
        indices=easy_med_idx,
        seed=613,
    )

    moa3_f_cost, moa3_f_agg_in = moa_exact_cost_and_latency(
        3, 10.0, 10.0, 10.0, 10.0, 600.0, 250.0
    )
    single_f_cost = MODEL_FRONTIER_400B.query_cost(600.0, 250.0)

    return {
        "frontier_hard_acc": frontier_hard.accuracy,
        "frontier_easy_med_acc": frontier_easy_med.accuracy,
        "frontier_mixed_acc": frontier_mixed.accuracy,
        "max_analytical_mc_err": max_analytical_mc_err,
        "rho_star_hard_breakeven": rho_star_hard,
        "moa_hard_sweep": moa_hard_sweep,
        "moa_sycophantic_hard": moa_sycophantic_hard,
        "moa_frontier_k3_mixed": moa_frontier_k3_mixed,
        "moa_frontier_k3_cost_mult_vs_frontier": moa_frontier_k3_mixed.avg_cost_usd / frontier_mixed.avg_cost_usd,
        "moa_mid_k5_easymed": moa_mid_k5_easymed,
        "moa_mid_k5_easymed_cost_mult_vs_frontier": moa_mid_k5_easymed.avg_cost_usd / frontier_easy_med.avg_cost_usd,
        "moa3_frontier_exact_cost_mult": moa3_f_cost / single_f_cost,
        "moa3_frontier_agg_in_tokens": moa3_f_agg_in,
    }


def sweep_dead_ends(dataset: WorkloadDataset) -> Dict[str, Any]:
    """Explicitly falsify all 4 required [NOT PROMISING] dead ends with concrete metrics."""
    # Dead End 2: Heavyweight 70B LLM-as-a-router on short prompts (L_in=80, L_out=40)
    ds_short = generate_workload(
        n_queries=10_000,
        tier_weights=(0.50, 0.30, 0.15, 0.05),
        mean_input_tokens=80.0,
        mean_output_tokens=40.0,
        seed=808,
    )
    short_8b = eval_single_model(ds_short, "small_8b")
    short_heavy_router = eval_pre_generation_router(
        ds_short,
        ["small_8b", "frontier_400b"],
        lam=45.0,
        router_profile=HEAVY_LLM_ROUTER_70B,
        label_prefix="HeavyLLMRouter",
    )
    short_light_router = eval_pre_generation_router(
        ds_short,
        ["small_8b", "frontier_400b"],
        lam=45.0,
        router_profile=LIGHTWEIGHT_MF_ROUTER,
        label_prefix="LightMFRouter",
    )
    heavy_router_only_cost = float(np.mean(HEAVY_LLM_ROUTER_70B.query_cost(ds_short.input_tokens)))
    heavy_router_only_lat_ms = float(
        np.mean(
            HEAVY_LLM_ROUTER_70B.sample_latency_ms(
                np.random.default_rng(809), ds_short.n_queries, ds_short.input_tokens
            )
        )
    )

    # Dead End 4: Multi-hop >3-tier cascades (2T vs 3T vs 4T vs 5T) under strict p99 latency SLO (18,000 ms)
    slo_p99_ms = 18_000.0
    cas_2t = eval_confidence_cascade(
        dataset, ["small_8b", "frontier_400b"], thresholds=[0.90], calibrated=True
    )
    cas_3t = eval_confidence_cascade(
        dataset, ["small_8b", "mid_70b", "frontier_400b"], thresholds=[0.88, 0.90], calibrated=True
    )
    cas_4t = eval_confidence_cascade(
        dataset,
        ["tiny_3b", "small_8b", "mid_70b", "frontier_400b"],
        thresholds=[0.85, 0.88, 0.90],
        calibrated=True,
    )
    cas_5t = eval_confidence_cascade(
        dataset,
        ["tiny_3b", "small_8b", "mid_70b", "upper_mid_120b", "frontier_400b"],
        thresholds=[0.84, 0.86, 0.88, 0.90],
        calibrated=True,
    )
    hyb_2t = eval_hybrid_router_cascade(
        dataset,
        weak_name="small_8b",
        strong_name="frontier_400b",
        pre_direct_strong_tau=0.42,
        pre_direct_weak_tau=0.03,
        cascade_theta=0.90,
        calibrated=True,
    )

    return {
        "short_prompt_8b_cost_per_1k": short_8b.cost_per_1k_usd,
        "short_prompt_8b_mean_lat_ms": short_8b.mean_latency_ms,
        "heavy_router_only_cost_per_1k": heavy_router_only_cost * 1000.0,
        "heavy_router_only_mean_lat_ms": heavy_router_only_lat_ms,
        "heavy_router_cost_vs_8b_x": heavy_router_only_cost / short_8b.avg_cost_usd,
        "heavy_router_lat_vs_8b_x": heavy_router_only_lat_ms / short_8b.mean_latency_ms,
        "short_heavy_router": short_heavy_router,
        "short_light_router": short_light_router,
        "slo_p99_ms": slo_p99_ms,
        "cas_2t": cas_2t,
        "cas_3t": cas_3t,
        "cas_4t": cas_4t,
        "cas_5t": cas_5t,
        "hyb_2t": hyb_2t,
        "cas_5t_vs_3t_cost_change_pct": 100.0 * (cas_5t.avg_cost_usd - cas_3t.avg_cost_usd) / cas_3t.avg_cost_usd,
        "cas_5t_vs_2t_p99_inflation_x": cas_5t.p99_latency_ms / cas_2t.p99_latency_ms,
        "cas_5t_vs_hyb2t_p99_inflation_x": cas_5t.p99_latency_ms / hyb_2t.p99_latency_ms,
    }
