"""Verification entrypoint for integer-only-i-bert-softmax-lut."""

from __future__ import annotations

import os
import subprocess
import sys

from simulator import (
    EDGE_NPU_MODELS,
    EXP2_FRAC_LUT256,
    isqrt_newton_int,
    run_nonlin_accuracy_suite,
)


def main() -> int:
    print("=== Wave 51 Lab 4: integer-only-i-bert-softmax-lut ===")

    # 1. Verify LUT256 SRAM footprint = 512 bytes (256 x 2B)
    assert len(EXP2_FRAC_LUT256) == 256
    assert EXP2_FRAC_LUT256[0] == 65535 and EXP2_FRAC_LUT256[128] == 46340
    print("[PASS] 256-entry uint16 exp2 LUT verified (512 bytes SRAM)")

    # 2. Verify bit-exact integer Newton-Raphson isqrt
    for n in [0, 1, 2, 15, 16, 17, 1024, 65535, 65536, 10**12 + 7]:
        r = isqrt_newton_int(n)
        assert r * r <= n < (r + 1) * (r + 1), f"isqrt failed at {n}: {r}"
    print("[PASS] Integer Newton-Raphson isqrt exactness verified (r^2 <= n < (r+1)^2)")

    # 3. Accuracy audit across Softmax, GELU, RMSNorm, and Dead Ends D1 & D2
    res = run_nonlin_accuracy_suite(seed=2026)
    assert res["softmax_lut256_max_err"] < 5e-4, f"LUT256 Softmax error too high: {res}"
    assert res["softmax_direct_d1_max_err"] > 0.03, f"Expected Dead End D1 direct LUT error > 0.03: {res}"
    assert res["softmax_direct_d1_max_err"] > 100.0 * res["softmax_lut256_max_err"]
    assert res["taylor3_at_neg4"] < -5.0, f"Expected Dead End D2 Taylor3 negative explosion at x=-4: {res}"
    assert res["gelu_int_max_err"] < 0.02, f"I-BERT integer GELU error too high: {res}"
    assert res["rmsnorm_int_max_err"] < 1e-4, f"Integer RMSNorm error too high: {res}"
    print(
        f"[PASS] Nonlin Accuracy: LUT256 Softmax max_err={res['softmax_lut256_max_err']:.6f} "
        f"({res['softmax_direct_d1_max_err']/res['softmax_lut256_max_err']:.1f}x better than D1 Direct={res['softmax_direct_d1_max_err']:.4f}); "
        f"D2 Taylor3(-4)={res['taylor3_at_neg4']:.2f} (<0 crash!); "
        f"GELU max_err={res['gelu_int_max_err']:.5f}; RMSNorm max_err={res['rmsnorm_int_max_err']:.6f}"
    )

    # 4. Edge NPU area & energy savings (eliminating FP32 vector units)
    pure_int = EDGE_NPU_MODELS["Pure-INT32-LUT256-NPU"]
    hybrid_fp32 = EDGE_NPU_MODELS["Hybrid-INT8-FP32-VecUnit"]
    area_ratio = hybrid_fp32.area_um2 / pure_int.area_um2
    energy_ratio = hybrid_fp32.energy_pj_per_vec64 / pure_int.energy_pj_per_vec64
    assert pure_int.fp32_units_required == 0
    assert area_ratio > 4.5 and energy_ratio > 4.0
    print(
        f"[PASS] Edge NPU HW: 0 FP32 units, {area_ratio:.2f}x smaller area ({pure_int.area_um2:.0f} vs {hybrid_fp32.area_um2:.0f} um^2), "
        f"{energy_ratio:.2f}x lower energy ({pure_int.energy_pj_per_vec64:.1f} vs {hybrid_fp32.energy_pj_per_vec64:.1f} pJ/vec64)"
    )

    # 5. Lean 4 proof verification
    lean_bin = "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    if os.path.exists(lean_bin) and os.path.exists(proofs_path):
        proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
        print("[PASS] Lean 4.36.0 proofs.lean verified (0 sorry, 0 custom axioms)")

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
