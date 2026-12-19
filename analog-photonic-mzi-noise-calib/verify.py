"""
Deterministic Verification Contract for `analog-photonic-mzi-noise-calib/`.
Checks:
  1. Lean 4.36.0 core proofs (`proofs.lean`): exits 0, 0 `sorry`, 0 custom `axiom`, >= 8 theorems.
  2. Exact Clements N=8 (28 MZIs) decomposition & reconstruction FP64 parity (< 1e-12).
  3. Novel Algorithm 1 (`ThermoTrack-MZI`) vs Dead End F1 (`OpenLoop-Uncalibrated-MZI`):
     open-loop error > 50% at dT=3 K & 5 K; calibrated error < 0.5% (> 45 dB SQNR gain,
     > 10,000x MSE reduction) at < 2% pilot duty cycle.
  4. Novel Algorithm 2 (`BitBudget-CoOpt`) vs Dead Ends F2 (12/14-bit ADC) and F3 (4-bit N=8):
     sub-pJ/MAC (< 0.10 pJ/MAC at N=64, >= 30 dB SQNR), beating 12-bit ADC by > 20x and
     digital FP8 by > 4x; F3 fails 30 dB target (< 20 dB) and has worse energy than N=64 opt.
  5. Canonical `claim.json` schema validation.
Zero fragile wall-clock assertions.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LAB_DIR)

from simulator import run_full_benchmark


def verify_lean() -> int:
    lean_path = os.path.join(LAB_DIR, "proofs.lean")
    assert os.path.exists(lean_path), "proofs.lean missing"
    with open(lean_path, "r", encoding="utf-8") as f:
        src = f.read()

    stripped = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    stripped = re.sub(r"--.*", "", stripped)
    assert not re.search(r"\bsorry\b", stripped), "Found sorry in proofs.lean!"
    assert not re.search(r"\baxiom\b", stripped), "Found custom axiom in proofs.lean!"

    public_theorems = re.findall(r"^theorem\s+(\w+)", stripped, flags=re.MULTILINE)
    assert len(public_theorems) >= 8, f"Expected >= 8 theorems, found {len(public_theorems)}"

    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    assert lean_bin is not None, "lean binary not found"
    proc = subprocess.run([lean_bin, lean_path], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(public_theorems)


def verify_claim_json() -> None:
    claim_path = os.path.join(LAB_DIR, "claim.json")
    with open(claim_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["schema_version"] == "1.0"
    assert data["lab"] == "analog-photonic-mzi-noise-calib"
    assert len(data["claims"]) >= 5
    verdicts = {c["verdict"] for c in data["claims"]}
    assert "PROMISING" in verdicts and "NOT_PROMISING" in verdicts


def main() -> None:
    n_theorems = verify_lean()
    verify_claim_json()
    res = run_full_benchmark()

    # 1. Exact Clements FP64 parity
    assert res["clements_mzi_count_n8"] == 28
    assert res["clements_parity_err"] < 1e-12, f"Clements parity failed: {res['clements_parity_err']}"

    # 2. Novel Alg 1 (`ThermoTrack-MZI`) vs Dead End F1 (`OpenLoop`)
    c3 = res["calib_3k"]
    c5 = res["calib_5k"]
    assert c3["open_rel_err"] > 0.50
    assert c3["cal_rel_err"] < 0.005
    assert c3["sqnr_gain_db"] > 45.0
    assert c3["mse_reduction_x"] > 10000.0
    assert c3["pilot_duty_pct"] < 2.0
    assert c5["open_rel_err"] > 0.80
    assert c5["cal_rel_err"] < 0.005

    # 3. Novel Alg 2 (`BitBudget-CoOpt`) vs Dead Ends F2 & F3
    opt = res["coopt"]["opt_n64"]
    gopt = res["coopt"]["global_opt"]
    f2_12 = res["coopt"]["f2_12bit_n64"]
    f2_14 = res["coopt"]["f2_14bit_n64"]
    f3 = res["coopt"]["f3_4bit_n8"]

    assert opt["e_total_mac_pj"] < 0.10
    assert opt["sqnr_db"] >= 30.0
    assert opt["speedup_energy_vs_fp8"] > 4.0
    assert opt["speedup_energy_vs_fp16"] > 14.0
    assert gopt["e_total_mac_pj"] < 0.06

    # F2: Over-provisioned 12-bit / 14-bit ADC exceeds 1.0 pJ/MAC and >20x penalty
    assert f2_12["e_total_mac_pj"] > 1.5
    assert f2_12["e_total_mac_fj"] / opt["e_total_mac_fj"] > 20.0
    assert f2_14["e_total_mac_pj"] > 6.0
    assert abs(f2_14["sqnr_db"] - f2_12["sqnr_db"]) < 0.05

    # F3: Naive 4-bit N=8 fails 30 dB SQNR target and is costlier than N=64 BitBudget-CoOpt
    assert f3["sqnr_db"] < 20.0
    assert f3["e_total_mac_pj"] > opt["e_total_mac_pj"]

    print("PASS: analog-photonic-mzi-noise-calib")
    print(f"  Lean 4.36.0 core theorems proved: {n_theorems} (0 sorry, 0 custom axioms)")
    print(f"  Clements N=8 (28 MZIs) parity:    {res['clements_parity_err']:.3e}")
    print(f"  C1 vs F1 (ThermoTrack dT=3K):     {c3['open_rel_err']*100:.2f}% -> {c3['cal_rel_err']*100:.2f}% (+{c3['sqnr_gain_db']:.2f} dB, {c3['mse_reduction_x']:.1f}x MSE red)")
    print(f"  C2 (BitBudget-CoOpt N=64/128):    {opt['e_total_mac_pj']:.4f} / {gopt['e_total_mac_pj']:.4f} pJ/MAC at {opt['sqnr_db']:.2f} dB ({opt['speedup_energy_vs_fp8']:.2f}x vs FP8)")
    print(f"  F2 (12b/14b ADC) & F3 (4b N=8):   12b={f2_12['e_total_mac_pj']:.4f} pJ/MAC ({f2_12['e_total_mac_fj']/opt['e_total_mac_fj']:.2f}x worse) | 4b N=8={f3['sqnr_db']:.2f} dB (FAILS 30 dB)")


if __name__ == "__main__":
    main()
