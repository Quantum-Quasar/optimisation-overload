"""Unit, resilience, convergence-parity, and graveyard-threshold tests
for `spot-preemptible-elastic-train`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from cluster_model import (
    ClusterPricingConfig,
    generate_preemption_trace,
    weibull_optimal_interval_s,
    young_daly_optimal_interval_s,
)
from training_policies import (
    evaluate_anchor_spot_elastic,
    evaluate_naive_elastic_pure_spot,
    evaluate_on_demand_100,
    evaluate_rigid_spot_gang,
    simulate_convergence_loss,
)
from simulator import run_24h_comparison, run_graveyard_sweeps


def test_young_daly_and_weibull_checkpoint_intervals():
    """Verify Young-Daly and bursty Weibull checkpoint interval monotonicity."""
    t_yd_p2p = young_daly_optimal_interval_s(mtbf_s=3600.0, ckpt_dump_s=7.5)
    t_yd_s3 = young_daly_optimal_interval_s(mtbf_s=3600.0, ckpt_dump_s=48.0)
    assert t_yd_p2p < t_yd_s3
    # Bursty Weibull (k=0.6 < 1) shortens interval relative to exponential (k=1.0)
    t_w_exp = weibull_optimal_interval_s(scale_s=3600.0, shape_k=1.0, ckpt_dump_s=7.5)
    t_w_burst = weibull_optimal_interval_s(scale_s=3600.0, shape_k=0.6, ckpt_dump_s=7.5)
    assert t_w_burst < t_w_exp


def test_anchor_p2p_survival_under_full_regional_storm():
    """Verify A>=1 On-Demand anchors guarantee 0 P2P state wipes while A=0 wipes."""
    cfg = ClusterPricingConfig()
    trace = generate_preemption_trace(cfg=cfg, seed=42)
    od = evaluate_on_demand_100(cfg, trace)
    a0 = evaluate_naive_elastic_pure_spot(cfg, trace, od)
    a1 = evaluate_anchor_spot_elastic(cfg, trace, od, num_anchors=1)
    a8 = evaluate_anchor_spot_elastic(cfg, trace, od, num_anchors=8)

    assert a0.p2p_state_wipes >= 1 and a0.min_alive_nodes == 0
    assert a1.p2p_state_wipes == 0 and a1.min_alive_nodes >= 1
    assert a8.p2p_state_wipes == 0 and a8.min_alive_nodes >= 8


def test_anchor_spot_elastic_beats_baselines_on_cost_and_convergence():
    """Verify AnchorSpot-Elastic achieves ~60% cost savings with exact convergence parity."""
    res = run_24h_comparison(seed=42)
    od = res["on_demand"]
    rigid = res["rigid_spot"]
    naive = res["naive_elastic"]
    anchor = res["anchor_spot"]

    # AnchorSpot-Elastic beats On-Demand by >55% cost/step and Rigid Spot by >60%
    assert anchor.cost_ratio_vs_od < 0.45
    assert anchor.cost_per_good_step_usd < 0.45 * od.cost_per_good_step_usd
    assert anchor.cost_per_good_step_usd < 0.40 * rigid.cost_per_good_step_usd
    assert anchor.effective_goodput_frac > 0.88
    assert anchor.p2p_state_wipes == 0
    assert anchor.rollbacks_triggered == 0
    assert abs(anchor.val_loss_delta_vs_od) < 0.005

    # Rigid Spot suffers cost inversion; Naive Elastic suffers loss cliff
    assert rigid.cost_ratio_vs_od > 1.0
    assert naive.val_loss_delta_vs_od > 0.30


def test_elastic_batch_lr_conservation_vs_unscaled_cliff():
    """Verify batch conservation + sqrt LR scaling prevents the unscaled-LR loss cliff."""
    s_full = np.full(1440, 64, dtype=int)
    s_quarter = np.full(1440, 16, dtype=int)

    loss_od = simulate_convergence_loss(s_full, 64, lr_rescaled=True, batch_conserved=True, seed=42)
    loss_rescaled = simulate_convergence_loss(s_quarter, 64, lr_rescaled=True, batch_conserved=True, seed=42)
    loss_unscaled = simulate_convergence_loss(s_quarter, 64, lr_rescaled=False, batch_conserved=False, seed=42)

    assert abs(loss_rescaled - loss_od) < 0.005
    assert loss_unscaled - loss_od > 1.0


def test_graveyard_breaks_at_thresholds():
    """Verify all 3 graveyard failure modes trigger at their exact thresholds."""
    g = run_graveyard_sweeps(seed=42)
    # G1: Rigid Spot Gang cost inversion past lambda*
    assert g.rigid_breaks_at_hazard_per_hr < 0.06
    assert g.rigid_cost_ratio_at_break > 1.0
    # G2: Zero-anchor P2P wipe
    assert g.zero_anchor_wipes >= 1
    assert g.one_anchor_wipes == 0 and g.eight_anchor_wipes == 0
    # G3: Unscaled LR shrinking loss cliff
    assert 0.40 <= g.unscaled_breaks_at_rho <= 0.65
    assert g.unscaled_loss_delta_at_break > 0.15
    assert abs(g.rescaled_loss_delta_at_rho_025) < 0.005


def test_claim_json_canonical_schema():
    """Verify claim.json conforms to canonical v1 schema with >=3 NOT_PROMISING claims."""
    data = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["lab"] == "spot-preemptible-elastic-train"
    assert "verify_command" in data
    assert "exactness_contract" in data
    not_prom = [c for c in data["claims"] if c["verdict"] == "NOT_PROMISING"]
    assert len(not_prom) >= 3


def test_lean_proofs_compile_cleanly():
    """Verify proofs.lean compiles cleanly with Lean 4 (0 sorry, 0 Mathlib)."""
    proofs_path = LAB_DIR / "proofs.lean"
    src = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in src
    assert "sorry" not in src
    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        lean_bin = shutil.which("lean") or "lean"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed: {proc.stdout}\n{proc.stderr}"
