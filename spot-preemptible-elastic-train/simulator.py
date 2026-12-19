"""Deterministic 24-hour benchmark comparison and graveyard breaks_at sweeps
for `spot-preemptible-elastic-train`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import numpy as np

from cluster_model import ClusterPricingConfig, generate_preemption_trace
from training_policies import (
    TrainingPolicyResult,
    evaluate_anchor_spot_elastic,
    evaluate_naive_elastic_pure_spot,
    evaluate_on_demand_100,
    evaluate_rigid_spot_gang,
    simulate_convergence_loss,
)


@dataclass
class GraveyardThresholdSummary:
    """Exact empirical `breaks_at` thresholds for the 3 core graveyard failure modes."""

    # G1: Rigid Spot gang-scheduling past preemption hazard lambda*
    rigid_breaks_at_hazard_per_hr: float
    rigid_cost_ratio_at_break: float
    rigid_goodput_at_break: float
    rigid_default_cost_ratio: float
    rigid_default_goodput: float

    # G2: Zero-anchor correlated storm wiping all P2P replicas
    zero_anchor_wipes: int
    one_anchor_wipes: int
    eight_anchor_wipes: int
    zero_anchor_rollbacks: int
    eight_anchor_rollbacks: int

    # G3: Unscaled LR elastic shrinking loss cliff
    unscaled_breaks_at_rho: float          # Alive worker fraction N_alive / N_0
    unscaled_loss_delta_at_break: float
    unscaled_loss_delta_at_rho_025: float
    rescaled_loss_delta_at_rho_025: float
    naive_elastic_24h_loss_delta: float
    anchor_spot_24h_loss_delta: float


def run_24h_comparison(seed: int = 42) -> Dict[str, TrainingPolicyResult]:
    """Run all 4 core policies on the same 24-hour correlated-storm trace."""
    cfg = ClusterPricingConfig()
    trace = generate_preemption_trace(
        cfg=cfg,
        node_hazard_per_hr=0.055,
        storm_rate_per_hr=0.25,
        storm_min_frac=0.45,
        storm_max_frac=1.00,
        guarantee_full_storm=True,
        seed=seed,
    )
    od = evaluate_on_demand_100(cfg, trace)
    rigid = evaluate_rigid_spot_gang(cfg, trace, od)
    naive = evaluate_naive_elastic_pure_spot(cfg, trace, od)
    anchor = evaluate_anchor_spot_elastic(cfg, trace, od, num_anchors=8)
    return {
        "on_demand": od,
        "rigid_spot": rigid,
        "naive_elastic": naive,
        "anchor_spot": anchor,
    }


def run_graveyard_sweeps(seed: int = 42) -> GraveyardThresholdSummary:
    """Measure exact `breaks_at` thresholds for all 3 graveyard failure modes."""
    cfg = ClusterPricingConfig()

    # --- G1: Rigid Spot gang-scheduling past preemption hazard lambda* ---
    # Sweep per-node hazard lambda from 0.001 to 0.040 /node-hr (without storms first, then default)
    breaks_lambda = 0.040
    cost_ratio_at_break = 1.0
    goodput_at_break = 1.0
    for lam in np.linspace(0.005, 0.060, 23):
        tr = generate_preemption_trace(
            cfg=cfg,
            node_hazard_per_hr=float(lam),
            storm_rate_per_hr=0.0,
            guarantee_full_storm=False,
            seed=seed,
        )
        od_l = evaluate_on_demand_100(cfg, tr)
        rg_l = evaluate_rigid_spot_gang(cfg, tr, od_l)
        if rg_l.cost_ratio_vs_od > 1.0:
            breaks_lambda = float(lam)
            cost_ratio_at_break = rg_l.cost_ratio_vs_od
            goodput_at_break = rg_l.effective_goodput_frac
            break

    default_res = run_24h_comparison(seed=seed)

    # --- G2: Zero-anchor correlated storm P2P wipe vs A >= 1 On-Demand anchors ---
    tr_def = generate_preemption_trace(cfg=cfg, seed=seed)
    od_def = default_res["on_demand"]
    a0 = evaluate_naive_elastic_pure_spot(cfg, tr_def, od_def)
    a1 = evaluate_anchor_spot_elastic(cfg, tr_def, od_def, num_anchors=1)
    a8 = default_res["anchor_spot"]

    # --- G3: Unscaled LR elastic shrinking loss cliff vs rho = N_alive / N_0 ---
    od_loss = od_def.final_val_loss
    breaks_rho = 0.50
    delta_at_break = 0.0
    for rho in np.linspace(1.0, 0.125, 15):
        n_alive = max(1, int(round(cfg.num_nodes * rho)))
        series = np.full(tr_def.num_ticks, n_alive, dtype=int)
        loss_u = simulate_convergence_loss(
            series, num_nodes_full=cfg.num_nodes, lr_rescaled=False, batch_conserved=False, seed=seed
        )
        if loss_u - od_loss > 0.15:
            breaks_rho = float(rho)
            delta_at_break = loss_u - od_loss
            break

    s_025 = np.full(tr_def.num_ticks, cfg.num_nodes // 4, dtype=int)
    loss_u_025 = simulate_convergence_loss(
        s_025, num_nodes_full=cfg.num_nodes, lr_rescaled=False, batch_conserved=False, seed=seed
    )
    loss_r_025 = simulate_convergence_loss(
        s_025, num_nodes_full=cfg.num_nodes, lr_rescaled=True, batch_conserved=True, seed=seed
    )

    return GraveyardThresholdSummary(
        rigid_breaks_at_hazard_per_hr=breaks_lambda,
        rigid_cost_ratio_at_break=cost_ratio_at_break,
        rigid_goodput_at_break=goodput_at_break,
        rigid_default_cost_ratio=default_res["rigid_spot"].cost_ratio_vs_od,
        rigid_default_goodput=default_res["rigid_spot"].effective_goodput_frac,
        zero_anchor_wipes=a0.p2p_state_wipes,
        one_anchor_wipes=a1.p2p_state_wipes,
        eight_anchor_wipes=a8.p2p_state_wipes,
        zero_anchor_rollbacks=a0.rollbacks_triggered,
        eight_anchor_rollbacks=a8.rollbacks_triggered,
        unscaled_breaks_at_rho=breaks_rho,
        unscaled_loss_delta_at_break=delta_at_break,
        unscaled_loss_delta_at_rho_025=loss_u_025 - od_loss,
        rescaled_loss_delta_at_rho_025=loss_r_025 - od_loss,
        naive_elastic_24h_loss_delta=default_res["naive_elastic"].val_loss_delta_vs_od,
        anchor_spot_24h_loss_delta=default_res["anchor_spot"].val_loss_delta_vs_od,
    )


if __name__ == "__main__":
    res = run_24h_comparison()
    print("=== 24-Hour Correlated Preemption Storm Comparison (64x 8H100 Nodes) ===")
    for _, r in res.items():
        print(
            f"  {r.policy_name:38s} | $/step=${r.cost_per_good_step_usd:6.2f} ({r.cost_ratio_vs_od:4.2f}x OD) "
            f"| goodput={r.effective_goodput_frac*100:5.1f}% | wipes={r.p2p_state_wipes} "
            f"| grace_ok={r.grace_flushes_succeeded:2d} | rollbacks={r.rollbacks_triggered:3d} "
            f"| val_loss={r.final_val_loss:.4f} (d={r.val_loss_delta_vs_od:+.4f}) | min_N={r.min_alive_nodes:2d}"
        )
    g = run_graveyard_sweeps()
    print("\n=== Graveyard Thresholds ===")
    print(g)
