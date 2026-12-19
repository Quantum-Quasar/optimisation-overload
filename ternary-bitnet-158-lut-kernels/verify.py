#!/usr/bin/env python3
"""
Verification entrypoint for `ternary-bitnet-158-lut-kernels/`.
Deterministic, pure Python + NumPy + Lean 4.36.0 (NO fragile wall-clock assertions).
Exits 0 on PASS.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

import ternary_lut_sim as tl


def main() -> int:
    print("=== Verification: ternary-bitnet-158-lut-kernels ===")

    # 1. Machine-checked Lean 4.36.0 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    lean_file = LAB_DIR / "proofs.lean"
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True)
    if proc.returncode != 0:
        print("FAIL: Lean 4 verification failed:\n", proc.stdout, proc.stderr)
        return 1
    lean_text = lean_file.read_text()
    lean_code = re.sub(r"/-.*?-/", "", lean_text, flags=re.S)
    lean_code = re.sub(r"--.*", "", lean_code)
    assert "sorry" not in lean_code, "Found sorry in proofs.lean"
    assert "axiom " not in lean_code, "Found custom axiom in proofs.lean"
    theorem_count = lean_text.count("\ntheorem ")
    assert theorem_count >= 10, f"Expected >=10 theorems, got {theorem_count}"
    print(f"[PASS] Lean 4.36.0 proofs verified ({theorem_count} theorems, 0 sorry, 0 axioms)")

    # 2. Exhaustive 243-state bijection & sign-symmetry check
    all_bytes = np.arange(243, dtype=np.uint8).reshape(243, 1)
    trits = tl.unpack_5trits_lut(all_bytes, 5)
    repacked, _ = tl.pack_5trits_per_byte(trits)
    assert np.array_equal(repacked, all_bytes), "Bijection failed on 243 states"
    for b in range(243):
        assert np.array_equal(trits[242 - b], -trits[b]), f"Symmetry failed at b={b}"
    assert np.all(trits[121] == 0), "Center byte 121 not all-zero"
    print("[PASS] Exhaustive 243-state base-3 bijection & sign-symmetry f(-t)=242-f(t) verified (0 mismatches)")

    # 3. Exact INT64 & FP64 GEMV/GEMM parity (Base3-5Trit-SymLUT & RegLUT-5Trit->FP4-TC)
    rng = np.random.default_rng(42)
    M, K, B = 256, 512, 8
    W = rng.choice([-1, 0, 1], size=(M, K))
    X_int = rng.integers(-128, 128, size=(K, B), dtype=np.int64)
    X_fp = rng.standard_normal((K, B))

    packed, orig_K = tl.pack_5trits_per_byte(W)
    Y_ref_int = W.astype(np.int64) @ X_int
    Y_lut_int, stats = tl.symlut_5trit_gemm(packed, X_int)
    assert int(np.sum(Y_lut_int != Y_ref_int)) == 0, "INT64 SymLUT mismatch"
    assert stats["multiplications"] == 0 and stats["divmod_ops"] == 0

    Y_ref_fp = W.astype(np.float64) @ X_fp
    Y_lut_fp, _ = tl.symlut_5trit_gemm(packed, X_fp)
    Y_tc_fp = tl.register_lut_fp4_tc_gemm(packed, X_fp, orig_K)
    fp_err_lut = float(np.max(np.abs(Y_lut_fp - Y_ref_fp)))
    fp_err_tc = float(np.max(np.abs(Y_tc_fp - Y_ref_fp)))
    assert fp_err_lut < 1e-12, f"SymLUT FP64 error too high: {fp_err_lut}"
    assert fp_err_tc == 0.0, f"RegLUT FP4-TC exactness broken: {fp_err_tc}"
    print(
        f"[PASS] GEMM Parity (256x512x8): INT64=0 mismatches (0 muls, 0 divmods); "
        f"SymLUT FP64 max_err={fp_err_lut:.2e}; RegLUT-FP4-TC max_err={fp_err_tc:.1f}"
    )

    # 4. Dead End D1 check: Runtime-DivMod3 op overhead (10x inner-loop ops)
    _, divmod_unpack_ops = tl.unpack_5trits_divmod(packed, orig_K)
    divmod_total_ops = divmod_unpack_ops + M * K  # unpack + adds for B=1
    symlut_b1_ops = M * packed.shape[1] * 2  # 1 lookup + 1 add per 5-trit byte
    op_ratio = divmod_total_ops / symlut_b1_ops
    assert op_ratio > 9.9, f"Expected ~10x op overhead for DivMod3, got {op_ratio:.2f}x"
    print(f"[PASS] Dead End D1 (Runtime-DivMod3): {op_ratio:.2f}x inner-loop ops/byte vs SymLUT")

    # 5. Exact B200 Roofline Sweep & Crossover Verification (falsifies D1, D2, D3)
    pts, b_cross = tl.analytical_roofline_sweep(tl.HARDWARE_PROFILES["B200"])
    by_b = {p.batch_size: p for p in pts}
    assert abs(b_cross - 18.75) < 1e-9
    # Decode B=1: SymLUT beats FP4 by ~2.50x, MXFP4 by ~2.81x, INT2 by ~1.25x
    p1 = by_b[1]
    assert p1.base3_symlut_tflops / p1.fp4_e2m1_tc_tflops > 2.48
    assert p1.base3_symlut_tflops / p1.mxfp4_16_tc_tflops > 2.79
    assert p1.base3_symlut_tflops / p1.int2_unpack_tflops > 1.24
    # B=4: Dead End D1 DivMod3 already ALU-capped at 180 TFLOPS vs SymLUT 316.9 TFLOPS
    p4 = by_b[4]
    assert p4.base3_symlut_tflops / p4.divmod3_dead_tflops > 1.75
    # Mid-batch B=64: Hybrid beats FP4 by >2.25x AND beats Pure-SIMD-LUT by >7.3x
    p64 = by_b[64]
    assert p64.hybrid_dispatch_tflops / p64.fp4_e2m1_tc_tflops > 2.25
    assert p64.hybrid_dispatch_tflops / p64.base3_symlut_tflops > 7.30
    # Prefill B=512: Dead End D2 Pure-SIMD-LUT suffers 15x regime inversion vs FP4-TC
    p512 = by_b[512]
    assert p512.fp4_e2m1_tc_tflops / p512.base3_symlut_tflops == 15.0
    assert p512.hybrid_dispatch_tflops / p512.base3_symlut_tflops == 14.4
    print(
        f"[PASS] B200 Roofline (B_cross={b_cross:.2f}): "
        f"B=1 SymLUT={p1.base3_symlut_tflops:.1f} vs FP4={p1.fp4_e2m1_tc_tflops:.1f} ({p1.base3_symlut_tflops/p1.fp4_e2m1_tc_tflops:.2f}x) "
        f"vs MXFP4={p1.mxfp4_16_tc_tflops:.1f} ({p1.base3_symlut_tflops/p1.mxfp4_16_tc_tflops:.2f}x) "
        f"vs INT2={p1.int2_unpack_tflops:.1f} ({p1.base3_symlut_tflops/p1.int2_unpack_tflops:.2f}x); "
        f"B=64 Hybrid={p64.hybrid_dispatch_tflops:.1f} ({p64.hybrid_dispatch_tflops/p64.fp4_e2m1_tc_tflops:.2f}x vs FP4); "
        f"B=512 D2 Pure-SymLUT={p512.base3_symlut_tflops:.1f} vs FP4={p512.fp4_e2m1_tc_tflops:.1f} (15.0x inversion)"
    )

    print("ALL VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
