"""Deterministic verification harness for multi-agent-routing-cascades (Audit Sec 4.13).

Runs in < 5 seconds, verifies all mathematical exactness contracts, Pareto frontiers,
conformal risk guarantees, MoA correlation/sycophancy dynamics, and explicitly falsifies
all 4 [NOT PROMISING] dead ends. Exits 0 iff all checks pass.
"""

from __future__ import annotations

import json
import time
from typing import Dict

from models import generate_workload
from sweeps import (
    sweep_cascade_vs_prerouter_crossover,
    sweep_conformal_vs_uncalibrated,
    sweep_dead_ends,
    sweep_moa_correlation_and_sycophancy,
    sweep_pareto_frontier,
)


def run_verification(verbose: bool = True) -> Dict[str, float]:
    t0 = time.perf_counter()

    ds = generate_workload(
        n_queries=20_000,
        tier_weights=(0.50, 0.30, 0.15, 0.05),
        mean_input_tokens=600.0,
        mean_output_tokens=250.0,
        seed=42,
    )

    pareto = sweep_pareto_frontier(ds)
    cross = sweep_cascade_vs_prerouter_crossover(ds)
    conf = sweep_conformal_vs_uncalibrated(n_splits=80, alpha=0.05, delta=0.05, seed=404)
    moa = sweep_moa_correlation_and_sycophancy(ds)
    dead = sweep_dead_ends(ds)

    # --- 1. Exactness & Mathematical Invariant Assertions ---
    assert cross["lagrange_minus_grid_acc"] >= -1e-6, (
        f"Lagrange optimality violated: {cross['lagrange_minus_grid_acc']}"
    )
    assert abs(cross["mc_advantage_at_r_star"]) < 0.002, (
        f"Gaussian crossover mismatch at r*: {cross['mc_advantage_at_r_star']}"
    )
    assert cross["mc_advantage_below_r_star"] > 0.0, "Cascade should beat Pre-Router below r*"
    assert cross["mc_advantage_above_r_star"] < 0.0, "Pre-Router should beat Cascade above r*"
    assert cross["decomp_low_ratio_8b_400b"].cascade_beats_prerouter, (
        "Cascade should beat Pre-Router at c_W/c_S = 0.01"
    )
    assert not cross["decomp_high_ratio_055"].cascade_beats_prerouter, (
        "Pre-Router should beat Cascade at c_W/c_S = 0.55 (> r*_emp)"
    )
    assert moa["max_analytical_mc_err"] < 0.015, (
        f"MoA analytical vs MC error too high: {moa['max_analytical_mc_err']}"
    )

    # --- 2. [PROMISING] Breakthrough Verification ---
    assert pareto["frontier_cost_reduction_cas3t_x"] >= 5.0, (
        f"Expected >=5.0x cost cut for 3T cascade, got {pareto['frontier_cost_reduction_cas3t_x']:.2f}x"
    )
    assert pareto["frontier_cost_reduction_hyb2t_x"] >= 2.5, (
        f"Expected >=2.5x cost cut for Hybrid 2T, got {pareto['frontier_cost_reduction_hyb2t_x']:.2f}x"
    )
    assert pareto["hybrid_vs_cascade2t_matched_p99_reduction_pct"] > 5.0, (
        f"Hybrid should cut p99 latency >5% vs matched 2T cascade, got {pareto['hybrid_vs_cascade2t_matched_p99_reduction_pct']:.2f}%"
    )
    assert conf["crc_mean_risk_id"] <= conf["alpha"] + 0.001, (
        f"CRC violated expected risk bound: {conf['crc_mean_risk_id']:.4f} > {conf['alpha']}"
    )
    assert conf["ltt_pass_rate_id"] >= 0.90, (
        f"PAC-LTT pass rate below 90%: {conf['ltt_pass_rate_id']:.3f}"
    )
    assert conf["crc_mean_risk_ood_recalibrated"] <= conf["alpha"] + 0.001, (
        f"Recalibrated CRC should hold on OOD: {conf['crc_mean_risk_ood_recalibrated']:.4f}"
    )
    moa_rho0 = moa["moa_hard_sweep"][0]
    assert moa_rho0["acc_delta_vs_frontier"] > 0.05, (
        f"Uncorrelated MoA on Hard should beat Frontier, delta={moa_rho0['acc_delta_vs_frontier']:.4f}"
    )

    # --- 3. [NOT PROMISING] Dead-End Falsification Verification ---
    # Dead End 1: Uncalibrated small-model self-confidence under OOD / sycophantic shift
    assert conf["ece_uncal_ood_only"] > 0.60
    assert conf["naive_uncal_mean_risk_ood"] > 1.5 * conf["alpha"]
    assert conf["shifted_uncal_crc_broken_risk_ood"] > 3.0 * conf["alpha"]

    # Dead End 2: Heavyweight 70B LLM-as-a-router on short prompts exceeds 8B model itself
    assert dead["heavy_router_cost_vs_8b_x"] > 15.0
    assert dead["heavy_router_lat_vs_8b_x"] > 1.5

    # Dead End 3: Naive MoA on Easy/Medium or correlated Hard (rho=0.85) or sycophantic agg
    moa_rho85 = moa["moa_hard_sweep"][-1]
    assert moa_rho85["acc_delta_vs_frontier"] < -0.10
    assert moa["moa_frontier_k3_cost_mult_vs_frontier"] > 4.0
    assert moa["moa_mid_k5_easymed"].accuracy < moa["frontier_easy_med_acc"]
    assert moa["moa_mid_k5_easymed_cost_mult_vs_frontier"] > 2.0

    # Dead End 4: >3-tier cascades (4T and 5T) breach 18s p99 SLO while 2T/Hybrid pass
    assert dead["hyb_2t"].p99_latency_ms < dead["slo_p99_ms"]
    assert dead["cas_2t"].p99_latency_ms < dead["slo_p99_ms"]
    assert dead["cas_4t"].p99_latency_ms > dead["slo_p99_ms"]
    assert dead["cas_5t"].p99_latency_ms > dead["slo_p99_ms"]
    assert dead["cas_5t_vs_hyb2t_p99_inflation_x"] > 1.6

    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0, f"Verification exceeded 20s budget: {elapsed:.2f}s"

    summary = {
        "elapsed_s": round(elapsed, 3),
        # Exactness
        "lagrange_minus_grid_acc": round(cross["lagrange_minus_grid_acc"], 6),
        "gaussian_crossover_r_star": round(cross["r_star_analytical"], 4),
        "gaussian_crossover_mc_err": round(abs(cross["mc_advantage_at_r_star"]), 6),
        "dataset_crossover_r_star_emp": round(cross["r_star_empirical_dataset"], 4),
        "moa_analytical_vs_mc_max_err": round(moa["max_analytical_mc_err"], 4),
        # Pareto & Routing/Cascade
        "single_8b_acc": round(pareto["single_8b"].accuracy, 4),
        "single_8b_cost_per_1k": round(pareto["single_8b"].cost_per_1k_usd, 4),
        "single_70b_acc": round(pareto["single_70b"].accuracy, 4),
        "single_70b_cost_per_1k": round(pareto["single_70b"].cost_per_1k_usd, 4),
        "single_400b_acc": round(pareto["single_400b"].accuracy, 4),
        "single_400b_cost_per_1k": round(pareto["single_400b"].cost_per_1k_usd, 4),
        "single_400b_p99_ms": round(pareto["single_400b"].p99_latency_ms, 1),
        "best_pre_3t_acc": round(pareto["best_pre_3t"].accuracy, 4),
        "best_pre_3t_cost_per_1k": round(pareto["best_pre_3t"].cost_per_1k_usd, 4),
        "best_pre_3t_p99_ms": round(pareto["best_pre_3t"].p99_latency_ms, 1),
        "frontier_cost_reduction_pre3t_x": round(pareto["frontier_cost_reduction_pre3t_x"], 2),
        "best_cas_2t_acc": round(pareto["best_cas_2t"].accuracy, 4),
        "best_cas_2t_cost_per_1k": round(pareto["best_cas_2t"].cost_per_1k_usd, 4),
        "frontier_cost_reduction_cas2t_x": round(pareto["frontier_cost_reduction_cas2t_x"], 2),
        "best_cas_3t_acc": round(pareto["best_cas_3t"].accuracy, 4),
        "best_cas_3t_cost_per_1k": round(pareto["best_cas_3t"].cost_per_1k_usd, 4),
        "best_cas_3t_p99_ms": round(pareto["best_cas_3t"].p99_latency_ms, 1),
        "frontier_cost_reduction_cas3t_x": round(pareto["frontier_cost_reduction_cas3t_x"], 2),
        "best_hyb_2t_acc": round(pareto["best_hyb_2t"].accuracy, 4),
        "best_hyb_2t_cost_per_1k": round(pareto["best_hyb_2t"].cost_per_1k_usd, 4),
        "best_hyb_2t_p99_ms": round(pareto["best_hyb_2t"].p99_latency_ms, 1),
        "frontier_cost_reduction_hyb2t_x": round(pareto["frontier_cost_reduction_hyb2t_x"], 2),
        "cas_2t_matched_p99_ms": round(pareto["cas_2t_matched"].p99_latency_ms, 1),
        "hyb_2t_matched_p99_ms": round(pareto["hyb_2t_matched"].p99_latency_ms, 1),
        "hybrid_vs_cascade2t_matched_p99_reduction_pct": round(
            pareto["hybrid_vs_cascade2t_matched_p99_reduction_pct"], 2
        ),
        # Cascade vs Pre-Router VoI decomposition
        "voi_8b_400b": round(cross["decomp_low_ratio_8b_400b"].voi_post_gain, 5),
        "sunk_waste_8b_400b": round(cross["decomp_low_ratio_8b_400b"].sunk_waste_penalty, 5),
        "cascade_adv_8b_400b": round(cross["decomp_low_ratio_8b_400b"].cascade_advantage, 5),
        "voi_high_ratio_055": round(cross["decomp_high_ratio_055"].voi_post_gain, 5),
        "sunk_waste_high_ratio_055": round(cross["decomp_high_ratio_055"].sunk_waste_penalty, 5),
        "cascade_adv_high_ratio_055": round(cross["decomp_high_ratio_055"].cascade_advantage, 5),
        # Conformal & OOD Dead End 1
        "conformal_alpha": conf["alpha"],
        "crc_mean_risk_id": round(conf["crc_mean_risk_id"], 4),
        "ltt_mean_risk_id": round(conf["ltt_mean_risk_id"], 4),
        "ltt_pass_rate_id": round(conf["ltt_pass_rate_id"], 4),
        "crc_cost_reduction_vs_frontier_x": round(conf["crc_cost_reduction_vs_frontier_x"], 2),
        "ltt_cost_reduction_vs_frontier_x": round(conf["ltt_cost_reduction_vs_frontier_x"], 2),
        "crc_mean_risk_ood_recalibrated": round(conf["crc_mean_risk_ood_recalibrated"], 4),
        "dead_end_naive_uncal_risk_ood": round(conf["naive_uncal_mean_risk_ood"], 4),
        "dead_end_shifted_uncal_crc_risk_ood": round(conf["shifted_uncal_crc_broken_risk_ood"], 4),
        "ece_cal_id": round(conf["ece_cal_id"], 4),
        "dead_end_ece_uncal_ood_only": round(conf["ece_uncal_ood_only"], 4),
        "auc_cal_id": round(conf["auc_cal_id"], 4),
        "dead_end_auc_uncal_ood": round(conf["auc_uncal_ood"], 4),
        # Heavy Router Dead End 2
        "dead_end_heavy_router_cost_vs_8b_x": round(dead["heavy_router_cost_vs_8b_x"], 2),
        "dead_end_heavy_router_lat_vs_8b_x": round(dead["heavy_router_lat_vs_8b_x"], 2),
        "short_8b_cost_per_1k": round(dead["short_prompt_8b_cost_per_1k"], 4),
        "heavy_router_only_cost_per_1k": round(dead["heavy_router_only_cost_per_1k"], 4),
        "short_8b_mean_lat_ms": round(dead["short_prompt_8b_mean_lat_ms"], 1),
        "heavy_router_only_mean_lat_ms": round(dead["heavy_router_only_mean_lat_ms"], 1),
        # MoA & Dead End 3
        "frontier_hard_acc": round(moa["frontier_hard_acc"], 4),
        "moa_hard_rho_star_breakeven": round(moa["rho_star_hard_breakeven"], 4),
        "moa_k5_70b_hard_rho0_acc": round(moa["moa_hard_sweep"][0]["mc_acc"], 4),
        "moa_k5_70b_hard_rho0_cost_mult": round(moa["moa_hard_sweep"][0]["cost_vs_frontier_x"], 2),
        "dead_end_moa_k5_70b_hard_rho85_acc": round(moa["moa_hard_sweep"][-1]["mc_acc"], 4),
        "dead_end_moa_k5_70b_hard_rho85_delta": round(moa["moa_hard_sweep"][-1]["acc_delta_vs_frontier"], 4),
        "dead_end_moa_sycophantic_hard_acc": round(moa["moa_sycophantic_hard"].accuracy, 4),
        "dead_end_moa_frontier_k3_cost_mult": round(moa["moa_frontier_k3_cost_mult_vs_frontier"], 2),
        "dead_end_moa_frontier_k3_mixed_acc": round(moa["moa_frontier_k3_mixed"].accuracy, 4),
        "dead_end_moa_mid_k5_easymed_cost_mult": round(moa["moa_mid_k5_easymed_cost_mult_vs_frontier"], 2),
        "dead_end_moa_mid_k5_easymed_acc": round(moa["moa_mid_k5_easymed"].accuracy, 4),
        "frontier_easymed_acc": round(moa["frontier_easy_med_acc"], 4),
        # Multi-hop >3T Cascade Dead End 4
        "slo_p99_ms": dead["slo_p99_ms"],
        "cas_2t_p99_ms": round(dead["cas_2t"].p99_latency_ms, 1),
        "cas_3t_p99_ms": round(dead["cas_3t"].p99_latency_ms, 1),
        "dead_end_cas_4t_p99_ms": round(dead["cas_4t"].p99_latency_ms, 1),
        "dead_end_cas_5t_p99_ms": round(dead["cas_5t"].p99_latency_ms, 1),
        "hyb_2t_p99_ms": round(dead["hyb_2t"].p99_latency_ms, 1),
        "dead_end_cas_5t_vs_hyb2t_p99_inflation_x": round(dead["cas_5t_vs_hyb2t_p99_inflation_x"], 2),
        "dead_end_cas_5t_vs_3t_cost_change_pct": round(dead["cas_5t_vs_3t_cost_change_pct"], 2),
    }

    if verbose:
        print("=== MULTI-AGENT ROUTING, CASCADES, CONFORMAL & MOA VERIFICATION PASS ===")
        print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_verification(verbose=True)
