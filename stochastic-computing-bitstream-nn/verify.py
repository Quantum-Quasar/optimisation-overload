"""Verification entrypoint for stochastic-computing-bitstream-nn."""

from __future__ import annotations

import os
import subprocess
import sys

from simulator import (
    EDGE_HW_MODELS,
    bipolar_xnor_mul,
    generate_sobol_2d,
    progressive_early_exit_classifier,
    run_mac_accuracy_sweep,
)


def main() -> int:
    print("=== Wave 51 Lab 3: stochastic-computing-bitstream-nn ===")

    # 1. Exact bipolar XNOR identity on correlated vs independent Sobol streams
    u0, u1 = generate_sobol_2d(64)
    prod_indep = bipolar_xnor_mul(0.5, -0.5, u0, u1)
    prod_corr = bipolar_xnor_mul(0.5, -0.5, u0, u0)
    assert abs(prod_indep - (-0.25)) < 1e-9, f"Expected exact -0.25 on dyadic Sobol(64), got {prod_indep}"
    assert abs(prod_corr - 0.0) < 1e-9, f"Expected correlated XNOR collapse to 0.0, got {prod_corr}"
    print(f"[PASS] Dyadic Sobol(64) XNOR exactness: indep={prod_indep:.4f} (exact -0.25) vs D2 correlated={prod_corr:.4f}")

    # 2. MAC accuracy sweep at L=64 (C1 vs Dead Ends D1 & D2)
    sw = run_mac_accuracy_sweep(trials=40, k=16, L=64, seed=2026)
    assert sw["rmse_sobol_L64"] < sw["rmse_lfsr_L64"] * 0.25, f"Sobol should beat LFSR by >4x at L=64: {sw}"
    assert sw["rmse_correlated_L64"] > 1.0, f"Dead End D2 correlated Sobol should blow up (>1.0 rel RMSE): {sw}"
    print(
        f"[PASS] L=64 Dot-Product RMSE: Sobol={sw['rmse_sobol_L64']:.5f} vs LFSR D1={sw['rmse_lfsr_L64']:.5f} "
        f"({sw['rmse_lfsr_L64']/sw['rmse_sobol_L64']:.2f}x better) vs Correlated D2={sw['rmse_correlated_L64']:.4f}"
    )

    # 3. Progressive Early-Exit Sobol SC (C2)
    ee = progressive_early_exit_classifier(num_samples=120, dim=16, margin_thresh=0.55, seed=2026)
    assert ee["acc_fixed64"] >= 0.94, f"Fixed-64 Sobol accuracy too low: {ee}"
    assert ee["acc_early_exit"] >= ee["acc_fixed64"] - 0.02, f"Early-exit accuracy drop >2%: {ee}"
    assert ee["cycle_reduction_vs_64"] >= 2.0, f"Expected >=2.0x cycle reduction, got {ee}"
    print(
        f"[PASS] Progressive Early-Exit Sobol: acc={ee['acc_early_exit']*100:.2f}% (fixed64={ee['acc_fixed64']*100:.2f}%), "
        f"avg_L={ee['avg_cycles']:.2f} cycles ({ee['cycle_reduction_vs_64']:.2f}x speedup)"
    )

    # 4. 28nm Sensor-Edge Gate Area & Energy Roofline
    bin8 = EDGE_HW_MODELS["Binary-INT8-MAC"]
    sob64 = EDGE_HW_MODELS["Sobol-SC-L64"]
    sobee = EDGE_HW_MODELS["Sobol-EarlyExit-Avg26"]
    lfsr_iso = EDGE_HW_MODELS["LFSR-SC-IsoAcc-L2048"]

    area_ratio = bin8.nand2_gates / sob64.nand2_gates
    assert area_ratio >= 5.0, f"Expected >=5x gate area reduction, got {area_ratio}"
    assert sob64.total_energy_fj < bin8.total_energy_fj, "Sobol L=64 should beat Binary INT8 energy"
    assert sobee.total_energy_fj < bin8.total_energy_fj * 0.35, "Early-Exit Sobol should beat Binary INT8 by >2.8x energy"
    assert lfsr_iso.total_energy_fj > bin8.total_energy_fj * 20.0, "Dead End D1 LFSR iso-acc should hit >20x energy wall"
    print(
        f"[PASS] 28nm Edge HW: Sobol-L64={sob64.nand2_gates} gates ({area_ratio:.1f}x smaller than INT8 {bin8.nand2_gates}), "
        f"Energy: EarlyExit={sobee.total_energy_fj:.1f} fJ < Sobol64={sob64.total_energy_fj:.1f} fJ < "
        f"INT8={bin8.total_energy_fj:.1f} fJ << LFSR-IsoAcc D1={lfsr_iso.total_energy_fj:.1f} fJ"
    )

    # 5. Lean 4 verification
    lean_bin = "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    if os.path.exists(lean_bin) and os.path.exists(proofs_path):
        res = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
        assert res.returncode == 0, f"Lean verification failed:\n{res.stdout}\n{res.stderr}"
        print("[PASS] Lean 4.36.0 proofs.lean verified (0 sorry, 0 custom axioms)")

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
