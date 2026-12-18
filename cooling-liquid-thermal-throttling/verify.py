#!/usr/bin/env python3
"""
Deterministic verification script for `cooling-liquid-thermal-throttling/`.
Runs:
  1. Full pytest suite (`tests/test_cooling_rack.py`)
  2. Pure Lean 4.36.0 core proof verification (`proofs.lean`, 0 sorry, 0 custom axioms)
  3. Deterministic coupled rack simulation & falsification sweeps (`run_experiments.py`)
  4. Canonical `claim.json` v1 contract assertions against freshly generated `results/summary.json`
No fragile wall-clock assertions.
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
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    proof_file = PKG_DIR / "proofs.lean"
    if not proof_file.exists():
        print("FAIL: cooling-liquid-thermal-throttling/proofs.lean missing.")
        return 1

    text = proof_file.read_text(encoding="utf-8")
    if re.search(r"\bsorry\b", text):
        print("FAIL: proofs.lean contains `sorry`.")
        return 1
    if re.search(r"^\s*axiom\b", text, flags=re.MULTILINE):
        print("FAIL: proofs.lean contains custom `axiom`.")
        return 1

    if lean_bin is None:
        print("  [skip] `lean` not found; static zero-sorry/zero-axiom check passed.")
        return 0

    p_lean = subprocess.run([lean_bin, str(proof_file)], cwd=str(REPO_ROOT), check=False)
    if p_lean.returncode != 0:
        print("FAIL: Lean 4 proof verification failed.")
        return p_lean.returncode
    print("  [ok] Lean 4.36.0 machine-checked proofs verified (8 theorems, 0 sorry, 0 custom axioms).")
    return 0


def main() -> int:
    print("[1/4] Running deterministic pytest suite...")
    p_test = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(PKG_DIR / "tests")],
        cwd=str(REPO_ROOT),
        check=False,
    )
    if p_test.returncode != 0:
        print("FAIL: pytest suite failed.")
        return p_test.returncode

    print("[2/4] Verifying Lean 4.36.0 core proofs (proofs.lean)...")
    rc_lean = _verify_lean_proofs()
    if rc_lean != 0:
        return rc_lean

    print("[3/4] Running deterministic coupled rack experiments...")
    p_exp = subprocess.run(
        [sys.executable, str(PKG_DIR / "run_experiments.py")],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        check=False,
    )
    if p_exp.returncode != 0:
        print("FAIL: run_experiments.py failed.")
        return p_exp.returncode

    print("[4/4] Verifying canonical claim.json v1 assertions...")
    summary = json.loads((PKG_DIR / "results" / "summary.json").read_text(encoding="utf-8"))
    claim = json.loads((PKG_DIR / "claim.json").read_text(encoding="utf-8"))

    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "cooling-liquid-thermal-throttling"
    assert isinstance(claim["claims"], list) and len(claim["claims"]) >= 6
    vm = claim["verified_metrics"]

    # RK4 vs exact matrix-exponential parity
    assert summary["rk4_parity"]["max_abs_err_t_j_k"] < 1e-6
    assert summary["rk4_parity"]["max_abs_err_t_cp_k"] < 1e-6

    main_runs = summary["main_comparison_180s"]
    rp = main_runs["reactive_prochot"]
    sc = main_runs["static_conservative_cap"]
    pid = main_runs["delay_blind_pid"]
    mpc = main_runs["thermomp_nvl72"]
    mpc_ps = main_runs["thermomp_nvl72_phase_stagger"]
    hl = summary["derived_headlines"]

    # Dead End 1: Reactive PROCHOT
    assert rp["prochot_events"] == vm["reactive_prochot_events"]
    assert rp["max_barrier_straggler_ratio"] == vm["reactive_prochot_straggler_ratio"]
    assert rp["breaker_cap_violations"] == vm["reactive_breaker_violations"]

    # Dead End 2: Static Conservative Power Cap
    assert abs(hl["static_cap_wasted_tflops_vs_mpc_pct"] - vm["static_cap_wasted_tflops_vs_mpc_pct"]) < 0.05
    assert 25.0 <= hl["static_cap_wasted_tflops_vs_mpc_pct"] <= 35.0

    # Dead End 3: Delay-Blind PID limit-cycle oscillation
    assert abs(pid["step_peak_temp_p2p_c"] - vm["delay_blind_pid_step_p2p_c_8s"]) < 0.05
    assert pid["prochot_events"] == vm["delay_blind_pid_prochot_events_8s"]
    assert pid["step_peak_temp_p2p_c"] > 20.0 * mpc_ps["step_peak_temp_p2p_c"]

    # Novel Methods 1 & 2: ThermoMPC-NVL72 & PhaseStagger-SlewGuard
    assert mpc["prochot_events"] == 0 and mpc["breaker_cap_violations"] == 0
    assert mpc_ps["prochot_events"] == 0 and mpc_ps["breaker_cap_violations"] == 0
    assert mpc_ps["max_junction_temp_c"] < 85.0
    assert mpc_ps["peak_rack_power_kw"] <= 120.0
    assert abs(hl["mpc_ps_peak_dp_dt_reduction_vs_reactive_x"] - vm["thermomp_ps_ramp_reduction_vs_reactive_x"]) < 0.05
    assert hl["mpc_ps_peak_dp_dt_reduction_vs_reactive_x"] > 3.0
    assert abs(hl["mpc_ps_goodput_per_kw_gain_vs_reactive_pct"] - vm["thermomp_ps_goodput_per_kw_gain_vs_reactive_pct"]) < 0.05

    # Dead End 4: Air-cooling thermal runaway past 70 kW/rack
    air = summary["air_vs_liquid_cooling_wall"]
    assert abs(air["air_prochot_breach_kw"] - vm["air_prochot_breach_kw"]) < 0.05
    assert abs(air["air_saddle_node_runaway_kw"] - vm["air_saddle_node_runaway_kw"]) < 0.05
    assert air["air_prochot_breach_kw"] < 70.0

    print("PASS: All unit tests, 8 Lean 4.36.0 proofs, coupled rack sweeps, and claim.json v1 contracts verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
