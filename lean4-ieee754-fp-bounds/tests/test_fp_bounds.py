"""
Unit and numerical-parity tests for lean4-ieee754-fp-bounds.
"""

from fractions import Fraction
import os
import shutil
import subprocess
import sys

import numpy as np

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from fp_model import (
    FMT_BF16,
    FMT_E4M3,
    FMT_E5M2,
    FMT_FP4,
    exhaustive_audit_small_format,
    falsify_naive_fixed_point_int8,
    falsify_rtne_stagnation,
    higham_dot_product_benchmark,
    quantize_grid_rtne,
    round_bf16_rtne,
    run_sr_monte_carlo,
)


def test_lean_proofs_compile_cleanly():
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_file = os.path.join(LAB_DIR, "proofs.lean")
    res = subprocess.run([lean_bin, proofs_file], capture_output=True, text=True)
    assert res.returncode == 0, f"Lean failed: {res.stdout}\n{res.stderr}"


def test_exhaustive_fp8_e4m3_all_256_codes():
    a = exhaustive_audit_small_format(FMT_E4M3)
    assert a["total_codes"] == 256
    assert a["finite_codes"] == 254
    assert a["counts"]["nan"] == 2
    assert a["counts"]["inf"] == 0
    assert a["min_sub"] == Fraction(1, 512)
    assert a["min_norm"] == Fraction(1, 64)
    assert a["max_finite"] == Fraction(448, 1)
    assert a["dyn_range"] == Fraction(229376, 1)
    assert a["continuity_ok"] is True
    assert a["max_norm_rel_err"] <= 2.0 ** (-4) + 1e-15
    assert a["max_sub_abs_err"] <= float(a["min_sub"]) / 2.0 + 1e-15


def test_exhaustive_fp8_e5m2_all_256_codes():
    a = exhaustive_audit_small_format(FMT_E5M2)
    assert a["total_codes"] == 256
    assert a["finite_codes"] == 248
    assert a["counts"]["inf"] == 2
    assert a["counts"]["nan"] == 6
    assert a["min_sub"] == Fraction(1, 65536)
    assert a["min_norm"] == Fraction(1, 16384)
    assert a["max_finite"] == Fraction(57344, 1)
    assert a["dyn_range"] == Fraction(3758096384, 1)
    assert a["continuity_ok"] is True
    assert a["max_norm_rel_err"] <= 2.0 ** (-3) + 1e-15
    assert a["max_sub_abs_err"] <= float(a["min_sub"]) / 2.0 + 1e-15


def test_exhaustive_fp4_e2m1_all_16_codes():
    a = exhaustive_audit_small_format(FMT_FP4)
    assert a["total_codes"] == 16
    assert a["finite_codes"] == 16
    assert a["counts"]["inf"] == 0
    assert a["counts"]["nan"] == 0
    assert a["min_sub"] == Fraction(1, 2)
    assert a["min_norm"] == Fraction(1, 1)
    assert a["max_finite"] == Fraction(6, 1)
    assert a["dyn_range"] == Fraction(12, 1)
    assert a["continuity_ok"] is True
    assert a["max_norm_rel_err"] <= 2.0 ** (-2) + 1e-15


def test_e5m2_vs_e4m3_exact_16384x_separation():
    a4 = exhaustive_audit_small_format(FMT_E4M3)
    a5 = exhaustive_audit_small_format(FMT_E5M2)
    assert a5["dyn_range"] == 16384 * a4["dyn_range"]
    assert a4["unit_roundoff"] * 2.0 == a5["unit_roundoff"]


def test_bf16_extrema_and_subnormal_continuity():
    min_sub = FMT_BF16.decode_code(0x0001)
    max_sub = FMT_BF16.decode_code(0x007F)
    min_norm = FMT_BF16.decode_code(0x0080)
    max_fin = FMT_BF16.decode_code(0x7F7F)
    assert min_sub == Fraction(1, 1 << 133)
    assert min_norm == Fraction(1, 1 << 126)
    assert min_norm - max_sub == min_sub
    assert max_fin == Fraction(255 << 120, 1)
    # Verify RTNE relative error <= 2^-8 on [1.0, 2.0]
    pts = np.linspace(1.0, 2.0, 5000)
    rels = [abs(round_bf16_rtne(float(x)) - float(x)) / float(x) for x in pts]
    assert max(rels) <= 2.0 ** (-8) + 1e-15


def test_sr_unbiasedness_and_exact_variance_bound():
    for fmt, x_val in [(FMT_FP4, 2.37), (FMT_E4M3, 1.31), (FMT_E5M2, 3.35)]:
        sr = run_sr_monte_carlo(fmt, x_val, n_samples=150_000, seed=123)
        assert sr["abs_bias"] < 5e-3
        assert abs(sr["emp_var"] - sr["exact_var"]) < 5e-3
        assert sr["exact_var"] <= sr["var_bound"] + 1e-15


def test_higham_dot_product_fp32_beats_bf16():
    h1024 = higham_dot_product_benchmark(1024, seed=42)
    h4096 = higham_dot_product_benchmark(4096, seed=42)
    assert h1024["pos_fp32_rel_err"] == 0.0
    assert h1024["pos_bf16_rel_err"] > 0.70
    assert h4096["pos_fp32_rel_err"] == 0.0
    assert h4096["pos_bf16_rel_err"] > 0.90
    assert h4096["gauss_fp32_cond_rel"] <= h4096["higham_gamma_fp32"]
    assert h4096["gauss_fp32_cond_rel"] * 1000.0 < h4096["gauss_bf16_cond_rel"]


def test_dead_end_rtne_stagnation_vs_sr_escape():
    res = falsify_rtne_stagnation(w0=1.0, step=0.001, n_steps=1000, seed=42)
    assert res["rtne_total_movement"] == 0.0
    assert res["w_rtne_final"] == 1.0
    assert res["sr_abs_err"] < 0.15


def test_dead_end_naive_fixed_point_int8():
    res = falsify_naive_fixed_point_int8(seed=42)
    assert res["int8_underflow_pct"] > 50.0
    assert res["int8_small_tail_zero_pct"] == 100.0
    assert res["e4m3_underflow_pct"] == 0.0
    assert res["e5m2_underflow_pct"] == 0.0
    assert res["e4m3_sqnr_db"] > 20.0
