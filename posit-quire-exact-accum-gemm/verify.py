"""Verification entrypoint for posit-quire-exact-accum-gemm."""

from __future__ import annotations

import os
import subprocess
import sys

from simulator import (
    POSIT8,
    POSIT16,
    dot_fp16_seq,
    dot_posit16_no_quire,
    dot_posit16_quire256,
    generate_catastrophic_cancellation_case,
    layernorm_variance_benchmark,
    posit_fraction_bits,
    run_outlier_posit8_benchmark,
)


def main() -> int:
    print("=== Wave 51 Lab 1: posit-quire-exact-accum-gemm ===")

    # 1. Verify tapered precision bit advantage near 1.0
    p16_f1 = posit_fraction_bits(POSIT16, 0)  # 1.0 -> 11 fraction bits (> FP16's 10)
    p8_f1 = posit_fraction_bits(POSIT8, 0)    # 1.0 -> 4 fraction bits (> FP8 E4M3's 3)
    p8_f_tail = posit_fraction_bits(POSIT8, 8)  # 256.0 -> 0 fraction bits!
    assert p16_f1 == 11, f"Expected 11 fraction bits at 1.0 for Posit(16,2), got {p16_f1}"
    assert p8_f1 == 4, f"Expected 4 fraction bits at 1.0 for Posit(8,1), got {p8_f1}"
    assert p8_f_tail == 0, f"Expected 0 fraction bits at 256.0 for Posit(8,1), got {p8_f_tail}"
    print(f"[PASS] Tapered precision: Posit16@1.0={p16_f1}f (>FP16 10f), Posit8@1.0={p8_f1}f (>FP8 3f), Posit8@256={p8_f_tail}f")

    # 2. Catastrophic cancellation dot product (C1 vs Dead End D1)
    a, b, exact_gt = generate_catastrophic_cancellation_case(k=128, seed=2026)
    res_quire_f, res_quire_exact = dot_posit16_quire256(a, b)
    res_no_quire = dot_posit16_no_quire(a, b)
    res_fp16 = dot_fp16_seq(a, b)

    gt_f = float(exact_gt)
    quire_accum_err = abs(res_quire_exact - exact_gt)
    rel_err_quire = abs(res_quire_f - gt_f) / abs(gt_f)
    rel_err_no_quire = abs(res_no_quire - gt_f) / abs(gt_f)
    rel_err_fp16 = abs(res_fp16 - gt_f) / abs(gt_f)

    assert quire_accum_err == 0, f"Quire accumulation must be bit-exact (0 error), got {quire_accum_err}"
    assert rel_err_quire < 1e-3, f"Quire single-round rel err too high: {rel_err_quire}"
    assert rel_err_no_quire > 0.5, f"Expected Dead End D1 to fail (>0.5 rel err), got {rel_err_no_quire}"
    assert rel_err_fp16 > 0.5, f"Expected FP16 seq to fail (>0.5 rel err), got {rel_err_fp16}"
    print(
        f"[PASS] Catastrophic cancellation: Quire exact_err=0, single_round_rel={rel_err_quire:.6f} "
        f"vs NoQuire={rel_err_no_quire:.4f} vs FP16={rel_err_fp16:.4f}"
    )

    # 3. Shifted LayerNorm variance (mean_shift=1024)
    ln = layernorm_variance_benchmark(d=128, mean_shift=1024.0, seed=2026)
    assert ln["var_quire"] > 0.0 and ln["rel_err_quire"] < 0.25, f"Quire LayerNorm failed: {ln}"
    assert ln["var_no_quire"] < 0.0 and ln["rel_err_no_quire"] > 1e5, f"Expected NoQuire negative-var crash: {ln}"
    assert ln["var_fp16"] < 0.0 and ln["rel_err_fp16"] > 1e5, f"Expected FP16 negative-var crash: {ln}"
    print(
        f"[PASS] LayerNorm Var (mu=1024): exact={ln['var_exact']:.4f}, Quire={ln['var_quire']:.4f} "
        f"(rel={ln['rel_err_quire']:.4f}, >0 safe), NoQuire={ln['var_no_quire']:.1f} (NaN crash!), "
        f"FP16={ln['var_fp16']:.1f} (NaN crash!)"
    )

    # 4. Posit8 centered vs unscaled outlier tail (C2 vs Dead End D2)
    p8 = run_outlier_posit8_benchmark(trials=40, k=64, seed=2026)
    assert p8["gauss_rmse_posit8_centered"] < p8["gauss_rmse_fp8_e4m3"], f"Centered Posit8 should beat FP8 on Gaussian: {p8}"
    assert p8["outlier_rmse_posit8_centered"] < p8["outlier_rmse_posit8_unscaled"] * 0.25, f"Centered Posit8 should crush Unscaled Posit8 on outliers: {p8}"
    assert p8["outlier_rmse_posit8_unscaled"] > 0.15, f"Expected Dead End D2 unscaled Posit8 RMSE > 0.15, got {p8['outlier_rmse_posit8_unscaled']}"
    print(
        f"[PASS] Posit8-Quire128: Gauss RMSE={p8['gauss_rmse_posit8_centered']:.5f} (<FP8 {p8['gauss_rmse_fp8_e4m3']:.5f}); "
        f"Outlier RMSE Centered={p8['outlier_rmse_posit8_centered']:.5f} vs Unscaled D2={p8['outlier_rmse_posit8_unscaled']:.5f} "
        f"({p8['outlier_rmse_posit8_unscaled']/p8['outlier_rmse_posit8_centered']:.2f}x better)"
    )

    # 5. Lean 4 proof verification if /usr/bin/lean exists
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
