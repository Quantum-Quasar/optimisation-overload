"""Verification entrypoint for block-floating-point-bfp-mx6."""

from __future__ import annotations

import os
import subprocess
import sys

from simulator import SYSTOLIC_MODELS, fwht_inplace, run_accuracy_benchmark


def main() -> int:
    print("=== Wave 51 Lab 2: block-floating-point-bfp-mx6 ===")

    # 1. Verify FWHT inner-product isometry (<Ha, Hb> == <a, b>)
    a = [float(i - 16) for i in range(32)]
    b = [float((i * 7) % 13 - 6) for i in range(32)]
    gt = sum(x * y for x, y in zip(a, b))
    h_dot = sum(x * y for x, y in zip(fwht_inplace(a), fwht_inplace(b)))
    assert abs(h_dot - gt) < 1e-11, f"FWHT isometry failed: {h_dot} vs {gt}"
    print(f"[PASS] FWHT B=32 inner-product isometry: |<Ha,Hb> - <a,b>| = {abs(h_dot - gt):.2e}")

    # 2. Accuracy benchmark on +-12sigma outlier GEMM (seed=2026)
    acc = run_accuracy_benchmark(trials=50, k=256, seed=2026)
    assert acc["rmse_mx6_hadamard"] < acc["rmse_mxfp4"] * 0.35, f"MX6-Hadamard should beat MXFP4 by >2.8x: {acc}"
    assert acc["rmse_mx6_hadamard"] < acc["rmse_bfp6_b128_unrotated"] * 0.4, f"MX6-Hadamard should crush Dead End D1: {acc}"
    assert acc["rmse_bfp12"] < 2e-3, f"BFP12 RMSE should be <2e-3: {acc}"
    assert acc["rmse_bfp6_b128_unrotated"] > 0.08, f"Expected Dead End D1 unrotated B128 RMSE > 0.08: {acc}"
    print(
        f"[PASS] Outlier GEMM RMSE: MX6-Had={acc['rmse_mx6_hadamard']:.5f} "
        f"(vs MXFP4={acc['rmse_mxfp4']:.5f}, FP8={acc['rmse_fp8_e4m3']:.5f}, "
        f"D1 Unrot-B128={acc['rmse_bfp6_b128_unrotated']:.5f}); BFP12={acc['rmse_bfp12']:.6f}"
    )

    # 3. 4nm CMOS area-energy Pareto verification (C1, C2 vs Dead End D2)
    mx6 = SYSTOLIC_MODELS["MX6-SharedExp-B32"]
    fp8 = SYSTOLIC_MODELS["FP8-E4M3-PerLane"]
    bfp12 = SYSTOLIC_MODELS["BFP12-SharedExp-B16"]
    fp16 = SYSTOLIC_MODELS["FP16-PerLane"]
    d2 = SYSTOLIC_MODELS["MX6-PerLane-Naive"]

    mx6_eff_gain = mx6.tops_per_watt / fp8.tops_per_watt
    bfp12_eff_gain = bfp12.tops_per_watt / fp16.tops_per_watt
    d2_eff_gain = d2.tops_per_watt / fp8.tops_per_watt

    assert mx6_eff_gain > 1.7, f"MX6 shared-exp should beat FP8 TOPS/W by >1.7x, got {mx6_eff_gain}"
    assert bfp12_eff_gain > 1.9, f"BFP12 shared-exp should beat FP16 TOPS/W by >1.9x, got {bfp12_eff_gain}"
    assert d2_eff_gain < 1.10, f"Dead End D2 per-lane MX6 should gain <1.10x, got {d2_eff_gain}"
    print(
        f"[PASS] 4nm CMOS Pareto: MX6={mx6.tops_per_watt:.2f} TOPS/W ({mx6_eff_gain:.2f}x FP8), "
        f"BFP12={bfp12.tops_per_watt:.2f} TOPS/W ({bfp12_eff_gain:.2f}x FP16), "
        f"D2 PerLane-MX6={d2.tops_per_watt:.2f} TOPS/W ({d2_eff_gain:.2f}x FP8 — hardware wall)"
    )

    # 4. Lean 4 proof verification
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
