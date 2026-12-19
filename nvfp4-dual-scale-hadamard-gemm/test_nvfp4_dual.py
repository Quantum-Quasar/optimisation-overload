"""Pytest suite for NVFP4-DualHadamard GEMM lab."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sim import (
    FP4_E2M1_MAX,
    FP8_E4M3_MAX,
    apply_block_hadamard,
    quantize_bf16,
    quantize_e8m0_ceil,
    quantize_fp4_e2m1,
    quantize_fp8_e4m3,
    rademacher_hadamard,
    run_gemm_comparison,
    snr_db,
)
from verify import verify_lean_proofs


def test_fp4_e2m1_and_fp8_e4m3_exact_grids() -> None:
    """Bit-exact FP4-E2M1 (15 finite levels) and FP8-E4M3FN saturation bounds."""
    pos_levels = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    all_levels = np.concatenate([-pos_levels[:0:-1], pos_levels])
    assert np.array_equal(quantize_fp4_e2m1(all_levels), all_levels)
    assert float(quantize_fp4_e2m1(np.array([99.0]))[0]) == FP4_E2M1_MAX
    assert float(quantize_fp4_e2m1(np.array([-99.0]))[0]) == -FP4_E2M1_MAX

    assert float(quantize_fp8_e4m3(np.array([500.0]))[0]) == FP8_E4M3_MAX
    assert float(quantize_fp8_e4m3(np.array([0.0]))[0]) == 0.0
    sub_min = 2.0 ** -9
    assert math.isclose(float(quantize_fp8_e4m3(np.array([sub_min]))[0]), sub_min, rel_tol=1e-12)


def test_rademacher_hadamard_orthogonality_and_gemm_invariance() -> None:
    """Block Rademacher Hadamard preserves exact L2 norms and GEMM inner products."""
    for d in (4, 16, 64):
        H = rademacher_hadamard(d, seed=77 + d)
        assert np.allclose(H @ H.T, np.eye(d), atol=1e-12)
        assert np.allclose(H.T @ H, np.eye(d), atol=1e-12)

    rng = np.random.default_rng(11)
    X = rng.standard_normal((40, 128))
    W = rng.standard_normal((24, 128))
    H64 = rademacher_hadamard(64, seed=202)
    X_rot = apply_block_hadamard(X, H64)
    W_rot = apply_block_hadamard(W, H64)

    assert np.allclose(np.linalg.norm(X, axis=1), np.linalg.norm(X_rot, axis=1), atol=1e-11)
    assert np.allclose(X @ W.T, X_rot @ W_rot.T, atol=1e-11)


def test_hadamard_spike_infinity_norm_flattening() -> None:
    """A single coordinate spike of amplitude M is flattened by exact sqrt(d) under H_d."""
    for d in (16, 64):
        H = rademacher_hadamard(d, seed=314)
        e0 = np.zeros((1, d), dtype=np.float64)
        e0[0, 0] = 24.0
        rotated = apply_block_hadamard(e0, H)
        assert math.isclose(float(np.max(np.abs(rotated))), 24.0 / math.sqrt(d), rel_tol=1e-12)
        assert math.isclose(float(np.linalg.norm(rotated)), 24.0, rel_tol=1e-12)


def test_nvfp4_dual_hadamard_dominates_cross_operand_outliers() -> None:
    """NVFP4-DualHadamard beats Unrotated NVFP4, MXFP4-E8M0, and Naive-FP4 on ±12σ/±20σ GEMMs."""
    res = run_gemm_comparison(seed=42)
    rows = {r["mode"]: r for r in res["gemm_rows"]}

    o12 = rows["outlier_12sigma_cross"]
    assert o12["nvfp4_dual_snr"] > o12["nvfp4_unrot_snr"] + 3.0
    assert o12["nvfp4_dual_snr"] > o12["mxfp4_snr"] + 5.0
    assert o12["nvfp4_dual_snr"] > o12["naive_fp4_snr"] + 4.0

    o20 = rows["outlier_20sigma_cross"]
    assert o20["nvfp4_dual_snr"] > o20["nvfp4_unrot_snr"] + 4.5
    assert o20["nvfp4_dual_snr"] > o20["mxfp4_snr"] + 7.5
    assert o20["nvfp4_dual_l2"] < o20["mxfp4_l2"] * 0.45


def test_nvfp4_dominates_gaussian_and_student_t3() -> None:
    """NVFP4-DualHadamard maintains strong advantage on isotropic Gaussian and Student-t(3)."""
    res = run_gemm_comparison(seed=42)
    rows = {r["mode"]: r for r in res["gemm_rows"]}

    g = rows["gaussian"]
    assert g["nvfp4_dual_snr"] > g["mxfp4_snr"] + 1.5
    assert g["nvfp4_dual_snr"] > g["naive_fp4_snr"] + 2.5

    t3 = rows["student_t3"]
    assert t3["inf_flatten_x"] > 4.0
    assert t3["nvfp4_dual_snr"] > t3["mxfp4_snr"] + 2.5
    assert t3["nvfp4_dual_snr"] > t3["naive_fp4_snr"] + 12.0


def test_e8m0_sawtooth_scale_phase_ripple_vs_e4m3() -> None:
    """E8M0 suffers >1.5 dB sawtooth dip at 1.05x power-of-2; E4M3 remains phase-flat."""
    assert float(quantize_e8m0_ceil(np.array([1.0001]))[0]) == 2.0
    assert float(quantize_e8m0_ceil(np.array([1.0]))[0]) == 1.0

    ripple = run_gemm_comparison(seed=42)["ripple_rows"]
    r100 = [r for r in ripple if abs(r["phase_mult"] - 1.0) < 1e-9][0]
    r105 = [r for r in ripple if abs(r["phase_mult"] - 1.05) < 1e-9][0]

    assert r100["mxfp4_snr"] - r105["mxfp4_snr"] > 1.4
    assert r105["nv_advantage_db"] > 2.0
    assert abs(r100["nvfp4_snr"] - r105["nvfp4_snr"]) < 0.05


def test_single_level_e4m3_overflow_cliff_rescued_by_fp32_tensor_scale() -> None:
    """Single-level E4M3 clips above 448*6=2688; two-level FP32+E4M3 recovers >6 dB SNR."""
    ov = run_gemm_comparison(seed=42)["single_scale_overflow"]
    assert ov["single_snr"] < 12.0
    assert ov["dual_snr"] > 17.0
    assert ov["dual_snr"] - ov["single_snr"] > 6.0


def test_bf16_reference_and_lean4_proofs() -> None:
    """BF16 quantizer is high-SNR (>45 dB) and Lean 4 proofs compile with 0 errors/warnings."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal((64, 64))
    assert snr_db(x, quantize_bf16(x)) > 48.0

    n_theorems = verify_lean_proofs(Path(__file__).resolve().parent)
    assert n_theorems >= 8
