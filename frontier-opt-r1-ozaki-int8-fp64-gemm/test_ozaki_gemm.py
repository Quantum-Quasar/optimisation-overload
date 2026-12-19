"""Unit and numerical-accuracy tests for Ozaki-I and Ozaki-II INT8 Tensor Core FP64-emulation."""

import math
import numpy as np
import pytest

from sim import (
    GPU_PROFILES,
    OZAKI2_COPRIME_MODULI,
    estimate_effective_tflops,
    ozaki1_eft_slice_int8,
    ozaki1_gemm,
    ozaki2_crt_gemm,
    verify_pairwise_coprime,
)


def test_eft_slice_exact_int8_bounds_and_reconstruction():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((24, 48), dtype=np.float64) * 1e5
    slices, exps, shifts = ozaki1_eft_slice_int8(X, num_slices=9, bits_per_slice=7, axis_scale="row")
    assert len(slices) == 9
    for s in slices:
        assert s.dtype == np.int8
        assert int(np.max(np.abs(s.astype(np.int32)))) <= 64

    recon_norm = sum(np.ldexp(s.astype(np.float64), -sh) for s, sh in zip(slices, shifts))
    recon = np.ldexp(recon_norm, exps[:, None])
    rel_err = np.linalg.norm(recon - X, ord="fro") / np.linalg.norm(X, ord="fro")
    assert rel_err < 1e-15


@pytest.mark.parametrize("S", [8, 9, 10, 12])
def test_triangular_pruning_exact_gemm_counts(S: int):
    rng = np.random.default_rng(11)
    A = rng.standard_normal((16, 32), dtype=np.float64)
    B = rng.standard_normal((32, 16), dtype=np.float64)
    res = ozaki1_gemm(A, B, num_slices=S, triangular_prune=True)
    expected_tri = S * (S + 1) // 2
    expected_elim = S * (S - 1) // 2
    assert res.int8_gemms_executed == expected_tri
    assert res.int8_gemms_eliminated == expected_elim
    assert res.int8_gemms_executed + res.int8_gemms_eliminated == S * S


def test_ozaki1_triangular_matches_full_fp64_precision():
    rng = np.random.default_rng(42)
    A = rng.standard_normal((48, 128), dtype=np.float64)
    B = rng.standard_normal((128, 48), dtype=np.float64)
    full = ozaki1_gemm(A, B, num_slices=9, triangular_prune=False)
    tri = ozaki1_gemm(A, B, num_slices=9, triangular_prune=True)
    assert full.rel_frob_err < 1e-15
    assert tri.rel_frob_err < 1e-15
    assert tri.int8_gemms_executed == 45
    assert tri.int8_gemms_eliminated == 36
    assert not tri.int32_overflow


def test_ozaki2_moduli_coprime_and_dynamic_range():
    assert len(OZAKI2_COPRIME_MODULI) == 18
    assert verify_pairwise_coprime(OZAKI2_COPRIME_MODULI)
    assert all(m <= 256 for m in OZAKI2_COPRIME_MODULI)
    log2_M16 = sum(math.log2(m) for m in OZAKI2_COPRIME_MODULI[:16])
    log2_M18 = sum(math.log2(m) for m in OZAKI2_COPRIME_MODULI[:18])
    assert log2_M16 > 125.0
    assert log2_M18 > 140.0


def test_ozaki2_crt_fp64_precision_with_16_gemms():
    rng = np.random.default_rng(99)
    A = rng.standard_normal((48, 128), dtype=np.float64)
    B = rng.standard_normal((128, 48), dtype=np.float64)
    res = ozaki2_crt_gemm(A, B, num_moduli=16, mantissa_bits=53)
    assert res.int8_gemms_executed == 16
    assert res.rel_frob_err < 1e-15
    assert not res.int32_overflow


def test_crt_wraparound_failure_mode_with_insufficient_moduli():
    rng = np.random.default_rng(42)
    A = rng.standard_normal((32, 128), dtype=np.float64)
    B = rng.standard_normal((128, 32), dtype=np.float64)
    # P=12 gives log2(M) = 94.76 < 107 + 7 -> guaranteed modular wraparound
    bad = ozaki2_crt_gemm(A, B, num_moduli=12, mantissa_bits=53)
    assert bad.rel_frob_err > 0.5


def test_undersliced_ozaki1_breaks_fp64_precision():
    rng = np.random.default_rng(42)
    A = rng.standard_normal((32, 128), dtype=np.float64)
    B = rng.standard_normal((128, 32), dtype=np.float64)
    bad = ozaki1_gemm(A, B, num_slices=5, triangular_prune=True)
    assert bad.rel_frob_err > 1e-11


def test_outlier_cancellation_exposes_ozaki2_uniform_scaling_limit():
    rng = np.random.default_rng(42)
    A = rng.standard_normal((32, 128), dtype=np.float64)
    B = rng.standard_normal((128, 32), dtype=np.float64)
    A[0, 0], A[0, 1] = 1e12, -1e12
    B[0, 0], B[1, 0] = 1.0, 1.0
    oz2 = ozaki2_crt_gemm(A, B, num_moduli=18, mantissa_bits=53)
    oz1_12 = ozaki1_gemm(A, B, num_slices=12, triangular_prune=True)
    # Ozaki-II uniform 53-bit row scaling loses accuracy on O(1) terms behind 1e12 outliers,
    # whereas adaptive 12-slice Ozaki-I retains >11 digits.
    assert oz2.max_rel_err > 1e-6
    assert oz1_12.max_rel_err < 1e-11


def test_roofline_monotonicity_and_speedup_on_int8_heavy_gpus():
    for gpu in GPU_PROFILES:
        tf_full, spd_full = estimate_effective_tflops(gpu, 81, matrix_dim=4096)
        tf_tri, spd_tri = estimate_effective_tflops(gpu, 45, matrix_dim=4096)
        tf_oz2, spd_oz2 = estimate_effective_tflops(gpu, 16, matrix_dim=4096)
        assert tf_oz2 > tf_tri > tf_full > 0.0
        assert spd_oz2 > spd_tri > spd_full > 0.0
        # Ozaki-II P=16 beats native FP64 on all 3 modeled GPU classes
        assert spd_oz2 > 1.0
