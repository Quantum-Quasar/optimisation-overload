"""Deterministic verification entrypoint for `photonic-optical-interconnect-sim/`.

Checks all headline claims, exact analytical parity, falsification of dead ends
F1-F4, and pure Lean 4.36.0 proof compilation (`proofs.lean`, 0 sorry, 0 axioms).
Contains zero fragile wall-clock timing assertions.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import (
    run_fast_cpo_slot_sweep,
    run_fault_isolation_sweep,
    run_reconf_latency_sweep,
    run_scale_sweep,
    run_skew_sweep,
)


def verify_scale_and_shadow_ocs() -> None:
    rows = run_scale_sweep()
    assert len(rows) == 5, f"Expected 5 scale points, got {len(rows)}"

    r_1k = rows[0]
    r_16k = rows[2]
    r_64k = rows[4]

    # Energy per bit parity & dominance (CPO+MEMS vs 2-tier/3-tier Electrical Fat-Tree)
    assert abs(r_1k["elec_pj_per_bit"] - 62.0) < 1e-12
    assert abs(r_64k["elec_pj_per_bit"] - 108.0) < 1e-12
    assert abs(r_64k["shadow_pj_per_bit"] - 5.20) < 1e-12
    assert r_1k["energy_reduction_x"] > 11.9
    assert r_64k["energy_reduction_x"] > 20.7

    # CapEx & switch-radix savings
    assert abs(r_1k["elec_capex_per_gpu"] - 2470.0) < 1e-12
    assert abs(r_64k["elec_capex_per_gpu"] - 4470.0) < 1e-12
    assert abs(r_64k["shadow_capex_per_gpu"] - 430.0) < 1e-12
    assert r_1k["capex_savings_pct"] > 82.5
    assert r_64k["capex_savings_pct"] > 90.3
    assert r_64k["elec_switches"] == 5120
    assert r_64k["ocs_switches"] == 256
    assert abs(r_64k["switch_count_reduction_x"] - 20.0) < 1e-12

    # Zero-stall make-before-break + demand-aware b-matching MFU & hop reduction
    for r in rows:
        assert abs(r["shadow_reconf_stall_ms"]) < 1e-12
        assert abs(r["shadow_avg_hops"] - 1.0) < 1e-9
        assert abs(r["shadow_mfu_pct"] - 55.0) < 1e-9
        assert r["shadow_mfu_pct"] > r["torus_mfu_pct"] + 39.0
        assert r["shadow_mfu_pct"] > r["stw_mfu_pct"] + 18.0

    # F2 falsification: Static 3D-Torus collapses under Zipfian MoE at 16K-64K
    assert r_16k["torus_avg_hops"] >= 4.9
    assert r_16k["torus_mfu_pct"] < 8.0
    assert r_64k["torus_avg_hops"] >= 8.0
    assert r_64k["torus_mfu_pct"] < 4.5

    print(
        f"[PASS] Scale sweep 1K-64K: ShadowOCS 5.20 pJ/b vs 108.0 pJ/b ({r_64k['energy_reduction_x']:.2f}x), "
        f"-{r_64k['capex_savings_pct']:.1f}% CapEx, 20.0x fewer switches, 55.0% MFU vs {r_64k['torus_mfu_pct']:.1f}% Torus"
    )


def verify_skew_and_reconf_sweeps() -> None:
    skew_rows = run_skew_sweep()
    assert len(skew_rows) == 4
    for r in skew_rows:
        assert abs(r["shadow_mfu_pct"] - 55.0) < 1e-9
        assert r["torus_mfu_pct"] < 8.5
        assert r["mfu_gain_pp"] > 46.5

    reconf_rows = run_reconf_latency_sweep()
    assert len(reconf_rows) == 3
    # F1 falsification: Stop-the-World K=1 at 1, 5, 10 ms destroys MFU
    r_1ms, r_5ms, r_10ms = reconf_rows
    assert abs(r_1ms["stw_k1_mfu_pct"] - 50.0) < 1e-9
    assert abs(r_5ms["stw_k1_mfu_pct"] - (55.0 * 10.0 / 15.0)) < 1e-9
    assert abs(r_10ms["stw_k1_mfu_pct"] - 27.5) < 1e-9
    for r in reconf_rows:
        assert abs(r["shadow_stall_ms"]) < 1e-12
        assert abs(r["shadow_mfu_pct"] - 55.0) < 1e-9

    print(
        f"[PASS] Skew & Reconf sweeps: STW-K1 collapses to {r_5ms['stw_k1_mfu_pct']:.1f}% (5ms) / "
        f"{r_10ms['stw_k1_mfu_pct']:.1f}% (10ms) vs ShadowOCS 55.0% (0.0 ms stall)"
    )


def verify_syncslot_cpo() -> None:
    rows = run_fast_cpo_slot_sweep()
    assert len(rows) == 4
    r_5, r_10, r_25, r_50 = rows

    for r in rows:
        assert abs(r["sync_drop_pct"]) < 1e-12
        assert r["unsync_drop_pct"] > 1.5
        assert r["sync_goodput_pct"] > r["unsync_goodput_pct"]
        assert r["sync_tail_us"] < r["unsync_tail_us"]

    # Exact efficiency parity: (T_slot - 1.0) / T_slot
    assert abs(r_25["sync_goodput_pct"] - 96.0) < 1e-12
    assert abs(r_50["sync_goodput_pct"] - 98.0) < 1e-12
    # F3 falsification: Unbuffered unsync Fast-OCS collapses at 5-10 us slots
    assert r_5["unsync_drop_pct"] > 16.0
    assert r_5["unsync_goodput_pct"] < 15.0
    assert r_5["goodput_ratio"] > 5.5
    assert r_10["goodput_ratio"] > 2.2

    print(
        f"[PASS] SyncSlot-CPO vs F3 Unsync: 0.0% drops, {r_25['sync_goodput_pct']:.1f}% goodput @ 25us; "
        f"{r_5['goodput_ratio']:.2f}x goodput vs Unsync @ 5us ({r_5['unsync_drop_pct']:.1f}% drops)"
    )


def verify_faultguard_ocs() -> None:
    rows = run_fault_isolation_sweep()
    assert len(rows) == 5
    r_16k = rows[2]
    r_64k = rows[4]

    for r in rows:
        assert abs(r["fg_blast_radius"]) < 1e-12
        assert abs(r["naive_blast_radius"] - 1.0) < 1e-12
        assert abs(r["fg_bw_dip_pct"] - 25.0) < 1e-12
        assert r["fg_ettr_pct"] > r["naive_ettr_pct"]

    # F4 falsification: Unisolated single-plane collapses ETTR at 64K GPUs
    assert r_64k["naive_ettr_pct"] < 83.5
    assert r_64k["fg_ettr_pct"] > 99.3
    assert r_64k["ettr_gain_pp"] > 16.0
    assert r_16k["ettr_gain_pp"] > 4.5

    print(
        f"[PASS] FaultGuard-OCS vs F4 Unisolated: 0% disconnected pods, "
        f"{r_64k['fg_ettr_pct']:.2f}% vs {r_64k['naive_ettr_pct']:.2f}% ETTR @ 64K (+{r_64k['ettr_gain_pp']:.2f} pp)"
    )


def verify_lean4_proofs() -> None:
    proof_file = LAB_DIR / "proofs.lean"
    assert proof_file.exists(), "proofs.lean is missing"
    content = proof_file.read_text(encoding="utf-8")

    # Hygiene checks: zero sorry, zero custom axioms, zero Mathlib imports
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            continue
        assert "import Mathlib" not in stripped, "Mathlib import forbidden"
        assert not stripped.startswith("axiom "), "Custom axiom forbidden"
    # Ensure no sorry tactic in proof bodies (allow mention in header comments)
    code_body = content.split("-/", 1)[-1]
    assert "sorry" not in code_body, "Found sorry in Lean proof body"

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    assert lean_bin is not None, "Lean 4 binary not found"
    proc = subprocess.run(
        [lean_bin, str(proof_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    theorem_count = sum(1 for line in code_body.splitlines() if line.strip().startswith("theorem "))
    assert theorem_count >= 8, f"Expected >= 8 theorems, found {theorem_count}"
    print(f"[PASS] Lean 4.36.0 proofs verified ({theorem_count} theorems, 0 sorry, 0 custom axioms)")


def main() -> int:
    verify_scale_and_shadow_ocs()
    verify_skew_and_reconf_sweeps()
    verify_syncslot_cpo()
    verify_faultguard_ocs()
    verify_lean4_proofs()
    print("ALL VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
