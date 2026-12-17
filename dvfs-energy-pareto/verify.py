#!/usr/bin/env python3
"""
Deterministic verification script for `dvfs-energy-pareto/`.
Runs pytest suite + checks all machine-readable assertions in `claim.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent


def main() -> int:
    # 1. Run pytest suite
    print("[1/3] Running deterministic pytest suite...")
    p_test = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(PKG_DIR / "tests" / "test_dvfs_pareto.py")],
        cwd=str(REPO_ROOT),
        check=False,
    )
    if p_test.returncode != 0:
        print("FAIL: pytest suite failed.")
        return p_test.returncode

    # 2. Run deterministic sweeps to regenerate results/summary.json
    print("[2/3] Running deterministic Pareto & SpecDec sweeps...")
    p_sweep = subprocess.run(
        [sys.executable, str(PKG_DIR / "run_sweeps.py")],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        check=False,
    )
    if p_sweep.returncode != 0:
        print("FAIL: run_sweeps.py failed.")
        return p_sweep.returncode

    # 3. Verify claim.json contract against freshly generated summary.json
    print("[3/3] Verifying claim.json assertions against results/summary.json...")
    summary = json.loads((PKG_DIR / "results" / "summary.json").read_text(encoding="utf-8"))
    claim = json.loads((PKG_DIR / "claim.json").read_text(encoding="utf-8"))

    # Check H100 & B200 TDP calibration
    assert summary["gpu_calibration"]["H100-SXM5-80GB"]["calibrated_tdp_w"] == 700.0
    assert summary["gpu_calibration"]["B200-SXM-192GB"]["calibrated_tdp_w"] == 1000.0

    # Check H100 queueing runs
    h100_by_label = {r["label"]: r for r in summary["h100_queueing_sweep"]["runs"]}
    max_j = h100_by_label["max_clock_1980MHz"]["j_per_out_tok"]
    slo_j = h100_by_label["slo_aware_kernel_dvfs"]["j_per_out_tok"]
    phase_j = h100_by_label["phase_aware_dvfs"]["j_per_out_tok"]
    pl350 = h100_by_label["static_pl_350W"]

    h100_slo_sav = 100.0 * (1.0 - slo_j / max_j)
    h100_phase_sav = 100.0 * (1.0 - phase_j / max_j)
    assert abs(h100_slo_sav - claim["verified_metrics"]["h100_slo_aware_kernel_dvfs_energy_savings_pct"]) < 0.05
    assert abs(h100_phase_sav - claim["verified_metrics"]["h100_phase_aware_dvfs_energy_savings_pct"]) < 0.05
    assert pl350["joint_slo_pct"] < 15.0
    for pl_lbl in ("static_pl_550W", "static_pl_450W", "static_pl_350W", "static_pl_300W"):
        assert pl_lbl not in summary["h100_queueing_sweep"]["pareto_frontier_ttft"]
        assert pl_lbl not in summary["h100_queueing_sweep"]["pareto_frontier_tpot"]

    # Check B200 queueing runs
    b200_by_label = {r["label"]: r for r in summary["b200_queueing_sweep"]["runs"]}
    b200_slo_sav = 100.0 * (1.0 - b200_by_label["slo_aware_dvfs"]["j_per_out_tok"] / b200_by_label["max_clock_1965MHz"]["j_per_out_tok"])
    assert abs(b200_slo_sav - claim["verified_metrics"]["b200_slo_aware_dvfs_energy_savings_pct"]) < 0.05

    # Check SpecDec B=64, K=8 upward shift under Both-DVFS
    sd_none = {(r["batch_size"], r["k"]): r for r in summary["specdec_energy"]["target_70b_draft_8b_max_clock"]}
    sd_both = {(r["batch_size"], r["k"]): r for r in summary["specdec_energy"]["target_70b_draft_8b_both_dvfs"]}
    assert abs(sd_none[(64, 8)]["alpha_star_energy"] - claim["verified_metrics"]["specdec_h100_b64_k8_alpha_star_energy_max_clock"]) < 1e-4
    assert abs(sd_both[(64, 8)]["alpha_star_energy"] - claim["verified_metrics"]["specdec_h100_b64_k8_alpha_star_energy_both_dvfs"]) < 1e-4

    print("PASS: All unit tests, sweeps, and claim.json contracts verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
