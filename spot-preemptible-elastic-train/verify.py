#!/usr/bin/env python3
"""Deterministic verification entrypoint for `spot-preemptible-elastic-train` (Wave 21).

Checks:
1. Pure Lean 4 `Init` proofs (`proofs.lean`) via `$HOME/.elan/bin/lean` (0 sorry, 0 Mathlib, 0 axioms).
2. 24-hour correlated preemption storm comparison (100% On-Demand vs Rigid Spot Gang vs
   Naive Elastic Pure Spot vs Novel AnchorSpot-Elastic).
3. Exact convergence parity (`|val_loss_delta| < 0.005`), zero P2P state wipes, and 30s grace flush.
4. All 3 `[NOT PROMISING]` graveyard `breaks_at` thresholds.
5. Runtime budget (<20s CPU).

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from cluster_model import ClusterPricingConfig
from simulator import run_24h_comparison, run_graveyard_sweeps


def verify_lean_proofs() -> None:
    """Compile proofs.lean and verify zero sorry, zero Mathlib, zero custom axioms, >= 6 theorems."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    src = proofs_path.read_text(encoding="utf-8")

    assert not re.search(r"^\s*import\s+Mathlib\b", src, re.MULTILINE), "proofs.lean must NOT import Mathlib"
    assert not re.search(r"\bsorry\b", src), "proofs.lean must contain ZERO sorry"
    assert not re.search(r"^\s*axiom\b", src, re.MULTILINE), "proofs.lean must contain ZERO custom axioms"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", src, re.MULTILINE)
    assert len(theorems) >= 6, f"Expected >= 6 theorems in proofs.lean, found {len(theorems)}"

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean 4 binary not found at ~/.elan/bin/lean or on PATH"
        lean_bin = found

    t0 = time.perf_counter()
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
    dt = time.perf_counter() - t0
    assert proc.returncode == 0, f"Lean 4 failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    print(f"[PASS] Lean 4 proofs verified ({len(theorems)} theorems, 0 sorry, 0 axioms, {dt:.2f}s)")


def verify_all_claims() -> None:
    t_start = time.perf_counter()

    # 1. Lean 4 proofs
    verify_lean_proofs()

    # 2. 24-hour correlated preemption storm comparison
    cfg = ClusterPricingConfig()
    assert cfg.p2p_flush_time_s <= cfg.grace_period_s < cfg.s3_ckpt_dump_s
    res = run_24h_comparison(seed=42)

    od = res["on_demand"]
    rigid = res["rigid_spot"]
    naive = res["naive_elastic"]
    anchor = res["anchor_spot"]

    # C1: AnchorSpot-Elastic (Novel)
    assert anchor.num_anchors == 8 and anchor.num_spot == 56
    assert anchor.cost_ratio_vs_od < 0.45, f"Expected <0.45x OD cost, got {anchor.cost_ratio_vs_od:.2f}x"
    assert anchor.effective_goodput_frac > 0.88
    assert anchor.p2p_state_wipes == 0
    assert anchor.rollbacks_triggered == 0
    assert anchor.grace_flushes_succeeded > 20
    assert anchor.min_alive_nodes >= 8
    assert abs(anchor.val_loss_delta_vs_od) < 0.005, (
        f"Expected convergence parity (<0.005), got {anchor.val_loss_delta_vs_od}"
    )
    print(
        f"[PASS] C1 AnchorSpot-Elastic (8 OD + 56 Spot): ${anchor.cost_per_good_step_usd:.2f}/step "
        f"({anchor.cost_ratio_vs_od:.2f}x OD, -{(1 - anchor.cost_ratio_vs_od)*100:.1f}% cost), "
        f"goodput={anchor.effective_goodput_frac*100:.1f}%, wipes={anchor.p2p_state_wipes}, "
        f"grace_flushes={anchor.grace_flushes_succeeded}, val_loss_delta={anchor.val_loss_delta_vs_od:+.2e}"
    )

    # 3. Graveyard `breaks_at` thresholds
    g = run_graveyard_sweeps(seed=42)

    # G1 / C2: Rigid Spot Gang-Scheduling past preemption hazard lambda*
    assert g.rigid_breaks_at_hazard_per_hr < 0.06
    assert g.rigid_cost_ratio_at_break > 1.0
    assert rigid.cost_ratio_vs_od > 1.0, f"Expected Rigid Spot cost inversion (>1.0x), got {rigid.cost_ratio_vs_od:.2f}x"
    assert rigid.effective_goodput_frac < 0.35
    print(
        f"[PASS] C2 Graveyard (Rigid Spot Gang): breaks_at lambda*={g.rigid_breaks_at_hazard_per_hr:.4f}/node-hr "
        f"({g.rigid_cost_ratio_at_break:.2f}x OD, goodput={g.rigid_goodput_at_break*100:.1f}%); "
        f"24h storm cost={rigid.cost_ratio_vs_od:.2f}x OD (${rigid.cost_per_good_step_usd:.2f}/step), "
        f"goodput={rigid.effective_goodput_frac*100:.1f}%, rollbacks={rigid.rollbacks_triggered}"
    )

    # G2 / C3: Zero-Anchor Correlated Storm P2P Wipe
    assert g.zero_anchor_wipes >= 1
    assert g.one_anchor_wipes == 0
    assert g.eight_anchor_wipes == 0
    assert g.zero_anchor_rollbacks >= 1
    assert g.eight_anchor_rollbacks == 0
    print(
        f"[PASS] C3 Graveyard (Zero-Anchor Correlated Storm Wipe): A=0 wipes={g.zero_anchor_wipes} "
        f"(rollbacks={g.zero_anchor_rollbacks}) vs A=1 wipes={g.one_anchor_wipes}, A=8 wipes={g.eight_anchor_wipes}"
    )

    # G3 / C4: Unscaled LR Elastic Shrinking Loss Cliff
    assert 0.40 <= g.unscaled_breaks_at_rho <= 0.65
    assert g.unscaled_loss_delta_at_break > 0.15
    assert g.unscaled_loss_delta_at_rho_025 > 1.0
    assert abs(g.rescaled_loss_delta_at_rho_025) < 0.005
    assert naive.val_loss_delta_vs_od > 0.30
    print(
        f"[PASS] C4 Graveyard (Unscaled LR Elastic Shrinking): breaks_at rho<={g.unscaled_breaks_at_rho:.4f} "
        f"(delta=+{g.unscaled_loss_delta_at_break:.3f}); at rho=0.25 unscaled=+{g.unscaled_loss_delta_at_rho_025:.3f} "
        f"vs rescaled={g.rescaled_loss_delta_at_rho_025:+.4f}; 24h Naive Elastic delta=+{naive.val_loss_delta_vs_od:.4f}"
    )

    elapsed = time.perf_counter() - t_start
    assert elapsed < 20.0, f"verify.py exceeded 20s budget: {elapsed:.2f}s"
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s (<20s budget).")


if __name__ == "__main__":
    verify_all_claims()
