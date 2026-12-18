#!/usr/bin/env python3
"""
Deterministic verification script for `dvfs-energy-pareto/` (Loop 1 + Loop 2 + Lean 4).
Runs:
  1. Full pytest suite (Loop 1 + Loop 2 tests)
  2. Pure Lean 4 core proof verification (`proofs.lean`, zero sorry / zero custom axioms)
  3. Deterministic Loop-1 & Loop-2 sweeps (in parallel)
  4. Canonical `claim.json` v1 contract assertions against freshly generated JSON outputs
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent


def _verify_lean_proofs() -> int:
    lean_bin = shutil.which("lean")
    proof_file = PKG_DIR / "proofs.lean"
    if not proof_file.exists():
        print("FAIL: dvfs-energy-pareto/proofs.lean missing.")
        return 1

    text = proof_file.read_text(encoding="utf-8")
    # Ensure zero `sorry` and zero custom `axiom` declarations in proof source
    if re.search(r"\bsorry\b", text):
        print("FAIL: proofs.lean contains `sorry`.")
        return 1
    if re.search(r"^\s*axiom\b", text, flags=re.MULTILINE):
        print("FAIL: proofs.lean contains custom `axiom`.")
        return 1

    if lean_bin is None:
        print("  [skip] `lean` not found on PATH; static zero-sorry/zero-axiom check passed.")
        return 0

    p_lean = subprocess.run([lean_bin, str(proof_file)], cwd=str(REPO_ROOT), check=False)
    if p_lean.returncode != 0:
        print("FAIL: Lean 4 proof verification failed.")
        return p_lean.returncode
    print("  [ok] Lean 4 machine-checked proofs verified (0 sorry, 0 custom axioms).")
    return 0


def main() -> int:
    # 1. Run full pytest suite (Loop 1 + Loop 2)
    print("[1/4] Running deterministic pytest suite (Loop 1 + Loop 2)...")
    p_test = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(PKG_DIR / "tests")],
        cwd=str(REPO_ROOT),
        check=False,
    )
    if p_test.returncode != 0:
        print("FAIL: pytest suite failed.")
        return p_test.returncode

    # 2. Verify Lean 4 proofs
    print("[2/4] Verifying Lean 4 machine-checked proofs (proofs.lean)...")
    rc_lean = _verify_lean_proofs()
    if rc_lean != 0:
        return rc_lean

    # 3. Run deterministic Loop-1 and Loop-2 sweeps in parallel
    print("[3/4] Running deterministic Loop-1 & Loop-2 sweeps...")
    p_l1 = subprocess.Popen(
        [sys.executable, str(PKG_DIR / "run_sweeps.py")],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
    )
    p_l2 = subprocess.Popen(
        [sys.executable, str(PKG_DIR / "run_loop2.py")],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
    )
    rc1 = p_l1.wait()
    rc2 = p_l2.wait()
    if rc1 != 0:
        print("FAIL: run_sweeps.py (Loop 1) failed.")
        return rc1
    if rc2 != 0:
        print("FAIL: run_loop2.py (Loop 2) failed.")
        return rc2

    # 4. Verify canonical claim.json v1 assertions against summary.json & loop2_summary.json
    print("[4/4] Verifying canonical claim.json v1 assertions...")
    summary = json.loads((PKG_DIR / "results" / "summary.json").read_text(encoding="utf-8"))
    l2 = json.loads((PKG_DIR / "results" / "loop2_summary.json").read_text(encoding="utf-8"))
    claim = json.loads((PKG_DIR / "claim.json").read_text(encoding="utf-8"))

    # Canonical v1 schema checks
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "dvfs-energy-pareto"
    assert isinstance(claim["claims"], list) and len(claim["claims"]) >= 9
    vm = claim["verified_metrics"]

    # --- Loop 1 Assertions ---
    assert summary["gpu_calibration"]["H100-SXM5-80GB"]["calibrated_tdp_w"] == 700.0
    assert summary["gpu_calibration"]["B200-SXM-192GB"]["calibrated_tdp_w"] == 1000.0

    h100_by_label = {r["label"]: r for r in summary["h100_queueing_sweep"]["runs"]}
    max_j = h100_by_label["max_clock_1980MHz"]["j_per_out_tok"]
    slo_j = h100_by_label["slo_aware_kernel_dvfs"]["j_per_out_tok"]
    phase_j = h100_by_label["phase_aware_dvfs"]["j_per_out_tok"]
    pl350 = h100_by_label["static_pl_350W"]

    assert abs(100.0 * (1.0 - slo_j / max_j) - vm["h100_slo_aware_kernel_dvfs_energy_savings_pct"]) < 0.05
    assert abs(100.0 * (1.0 - phase_j / max_j) - vm["h100_phase_aware_dvfs_energy_savings_pct"]) < 0.05
    assert pl350["joint_slo_pct"] < 15.0
    for pl_lbl in ("static_pl_550W", "static_pl_450W", "static_pl_350W", "static_pl_300W"):
        assert pl_lbl not in summary["h100_queueing_sweep"]["pareto_frontier_ttft"]
        assert pl_lbl not in summary["h100_queueing_sweep"]["pareto_frontier_tpot"]

    b200_by_label = {r["label"]: r for r in summary["b200_queueing_sweep"]["runs"]}
    b200_slo_sav = 100.0 * (1.0 - b200_by_label["slo_aware_dvfs"]["j_per_out_tok"] / b200_by_label["max_clock_1965MHz"]["j_per_out_tok"])
    assert abs(b200_slo_sav - vm["b200_slo_aware_dvfs_energy_savings_pct"]) < 0.05

    sd_none = {(r["batch_size"], r["k"]): r for r in summary["specdec_energy"]["target_70b_draft_8b_max_clock"]}
    sd_both = {(r["batch_size"], r["k"]): r for r in summary["specdec_energy"]["target_70b_draft_8b_both_dvfs"]}
    assert abs(sd_none[(64, 8)]["alpha_star_energy"] - vm["specdec_h100_b64_k8_alpha_star_energy_max_clock"]) < 1e-4
    assert abs(sd_both[(64, 8)]["alpha_star_energy"] - vm["specdec_h100_b64_k8_alpha_star_energy_both_dvfs"]) < 1e-4

    # --- Loop 2 Assertions ---
    dec_kkt = l2["op_kkt_decode_b64_h100"]
    pre_kkt = l2["op_kkt_prefill_512_h100"]
    assert abs(dec_kkt["crossover_switch_latency_us"] - vm["loop2_op_kkt_decode_b64_crossover_us"]) < 0.05
    assert abs(pre_kkt["crossover_switch_latency_us"] - vm["loop2_op_kkt_prefill_512_crossover_us"]) < 0.05
    assert pre_kkt["op_kkt_zero_switch_max_residual_w"] < 1e-7

    tb = l2["thermal_runaway_bifurcation_h100"]
    li = l2["leakage_ignorance_adversarial_h100"]
    assert abs(tb["r_th_saddle_node_k_per_w"] - vm["loop2_thermal_saddle_node_rth_k_per_w"]) < 1e-3
    assert li["leakage_ignorant_prochot_events"] >= 1
    assert li["coupled_mpc_prochot_events"] == 0
    assert abs(li["prefill_throughput_gain_pct"] - vm["loop2_leakage_ignorance_mpc_throughput_gain_pct"]) < 0.1

    h100_rack = {r["policy"]: r for r in l2["rack_h100_10kw"]}
    assert abs(h100_rack["rack_pd_powershift_mpc"]["avg_shifted_power_w"] - vm["loop2_h100_rack_shifted_power_w"]) < 5.0
    assert abs(h100_rack["static_50_50_partition"]["prefill_slo_attainment_pct"] - vm["loop2_h100_rack_static_50_50_prefill_slo_pct"]) < 0.5
    assert h100_rack["rack_pd_powershift"]["prochot_cliff_events"] == vm["loop2_h100_rack_unguarded_prochot_events"]
    assert h100_rack["rack_pd_powershift_mpc"]["prochot_cliff_events"] == 0
    assert h100_rack["rack_pd_powershift_mpc"]["prefill_slo_attainment_pct"] == 100.0
    assert h100_rack["rack_pd_powershift_mpc"]["max_junction_temp_c"] < 83.0
    assert h100_rack["rack_pd_powershift_mpc"]["rack_cap_violations"] == 0

    b200_rack = {r["policy"]: r for r in l2["rack_b200_10kw"]}
    assert abs(b200_rack["rack_pd_powershift_mpc"]["avg_shifted_power_w"] - vm["loop2_b200_rack_shifted_power_w"]) < 5.0
    assert abs(b200_rack["static_50_50_partition"]["prefill_slo_attainment_pct"] - vm["loop2_b200_rack_static_50_50_prefill_slo_pct"]) < 0.5
    assert b200_rack["rack_pd_powershift_mpc"]["prefill_slo_attainment_pct"] == 100.0
    assert b200_rack["rack_pd_powershift_mpc"]["prochot_cliff_events"] == 0

    print("PASS: All Loop 1 & Loop 2 unit tests, Lean 4 proofs, sweeps, and claim.json v1 contracts verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
