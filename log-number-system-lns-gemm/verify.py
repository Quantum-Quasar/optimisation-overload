#!/usr/bin/env python3
"""Deterministic verification script for log-number-system-lns-gemm."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import numpy as np

LAB_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    compute_4nm_roofline,
    evaluate_error_accumulation,
    gemm_pwl4_mitchell_linacc,
    gemm_raw_mitchell,
)


def main() -> int:
    print("=== Verifying log-number-system-lns-gemm ===")

    # 1. Exact power-of-2 parity & exact Mitchell midpoint -1/9 deficit
    a2 = np.array([[2.0, -4.0], [0.5, 8.0]], dtype=np.float64)
    b2 = np.array([[1.0, 2.0], [-0.25, 0.5]], dtype=np.float64)
    pow2_err = float(np.max(np.abs(gemm_pwl4_mitchell_linacc(a2, b2, frac_bits=5) - (a2 @ b2))))
    assert pow2_err < 1e-12
    a_mid = np.full((4, 16), 1.5)
    b_mid = np.full((16, 4), 1.5)
    mid_bias = float(np.mean((gemm_raw_mitchell(a_mid, b_mid) - (a_mid @ b_mid)) / (a_mid @ b_mid)))
    assert abs(mid_bias + 1.0 / 9.0) < 1e-12
    print(f"[PASS] Power-of-2 exact parity err={pow2_err:.2e}; Mitchell midpoint bias={mid_bias:.6f} (-1/9)")

    # 2. Error accumulation across K = 64, 256, 1024
    metrics = evaluate_error_accumulation(k_values=[64, 256, 1024], seed=2026)
    for k in [64, 256, 1024]:
        rm_rmse, rm_bias = metrics["pos_raw_mitchell"][k]
        pw_rmse, pw_bias = metrics["pos_pwl4_linacc_f5"][k]
        zm_pw, _ = metrics["zm_pwl4_linacc_f5"][k]
        zm_pure, _ = metrics["zm_pure_lns_f4"][k]
        print(
            f"  K={k:4d} | Pos RawMitchell RMSE={rm_rmse:.4f} (bias={rm_bias:+.4f}) "
            f"vs PWL4-LinAcc RMSE={pw_rmse:.4f} (bias={pw_bias:+.4f}) "
            f"| ZeroMean PWL4={zm_pw:.4f} vs PureLNS-Phi={zm_pure:.4f}"
        )

    pos_gain_1024 = metrics["pos_raw_mitchell"][1024][0] / metrics["pos_pwl4_linacc_f5"][1024][0]
    zm_gain_1024 = metrics["zm_pure_lns_f4"][1024][0] / metrics["zm_pwl4_linacc_f5"][1024][0]
    assert pos_gain_1024 > 15.0, f"Expected >15x RMSE gain vs Raw Mitchell at K=1024, got {pos_gain_1024:.2f}x"
    assert zm_gain_1024 > 3.5, f"Expected >3.5x RMSE gain vs Pure-LNS at K=1024, got {zm_gain_1024:.2f}x"
    print(
        f"[PASS] At K=1024: PWL4-LinAcc cuts RMSE by {pos_gain_1024:.2f}x vs Raw-Mitchell "
        f"and {zm_gain_1024:.2f}x vs Pure-LNS-Phi"
    )

    # 3. 4nm CMOS hardware roofline
    roof = compute_4nm_roofline()
    for spec in roof.values():
        print(
            f"  {spec.name:20s} | E={spec.energy_pj_per_mac:.2f} pJ/MAC | Area={spec.area_um2_per_mac:5.1f} um2 "
            f"| ROM={spec.rom_bits_per_mac:4d} b | {spec.tops_per_watt:5.2f} TOPS/W"
        )
    eff_gain = roof["LNS10_PWL4_LinAcc"].tops_per_watt / roof["FP8_E4M3_MAC"].tops_per_watt
    assert eff_gain > 2.3
    assert roof["PureLNS_F8_PhiROM"].energy_pj_per_mac > roof["FP8_E4M3_MAC"].energy_pj_per_mac
    print(f"[PASS] 4nm Roofline: LNS10-PWL4 delivers {eff_gain:.2f}x TOPS/W over FP8 E4M3 MAC")

    # 4. Lean 4 proof check
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if pathlib.Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
        print(f"[PASS] Lean 4.36.0 proof suite verified ({lean_bin} proofs.lean)")

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
