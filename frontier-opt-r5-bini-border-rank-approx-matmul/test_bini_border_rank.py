"""Unit and numerical tests for Bini's 10-mult border-rank matmul and Richardson extrapolation."""

import math
import numpy as np
import pytest

from sim import (
    MultCounter,
    bini_12x12,
    bini_223,
    naive_223,
    richardson_2pt,
    richardson_antithetic,
)


def test_bini_223_exact_10_multiplications_vs_naive_12():
    """Verify Bini <2,2,3> uses exactly 10 scalar multiplications vs 12 for naive."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((2, 2))
    B = rng.standard_normal((2, 3))

    c_naive, c_bini = MultCounter(), MultCounter()
    C_naive = naive_223(A, B, c_naive)
    C_bini = bini_223(A, B, 1e-5, c_bini)

    assert c_naive.mults == 12
    assert c_bini.mults == 10
    assert np.max(np.abs(C_naive - A @ B)) < 1e-14
    assert np.max(np.abs(C_bini - A @ B)) < 1e-4


@pytest.mark.parametrize("eps", [1e-2, 1e-4, 1e-6])
def test_bini_223_linear_order_eps_scaling(eps):
    """Verify Bini-10 error scales linearly with eps across 4 orders of magnitude."""
    rng = np.random.default_rng(42)
    A = rng.standard_normal((2, 2))
    B = rng.standard_normal((2, 3))
    C_ref = A @ B
    err_e = np.linalg.norm(bini_223(A, B, eps) - C_ref, "fro")
    err_half = np.linalg.norm(bini_223(A, B, 0.5 * eps) - C_ref, "fro")
    assert abs(err_e / err_half - 2.0) < 1e-4


def test_richardson_cancels_linear_error_to_machine_precision():
    """On single-level 2x2x3, Richardson 2*f(eps/2) - f(eps) cancels O(eps) to <1e-12."""
    rng = np.random.default_rng(7)
    A = rng.standard_normal((2, 2))
    B = rng.standard_normal((2, 3))
    C_ref = A @ B
    C_rich = richardson_2pt(bini_223, A, B, 1e-2)
    C_anti = richardson_antithetic(bini_223, A, B, 1e-2)
    assert np.max(np.abs(C_rich - C_ref)) < 1e-12
    assert np.max(np.abs(C_anti - C_ref)) < 1e-13


def test_cyclic_12x12_exact_1000_multiplications_and_quadratic_richardson():
    """Verify <12,12,12> uses exactly 1000 mults and antithetic Richardson drops ~100x per decade."""
    rng = np.random.default_rng(99)
    A = rng.standard_normal((12, 12))
    B = rng.standard_normal((12, 12))
    C_ref = A @ B
    norm_ref = np.linalg.norm(C_ref, "fro")

    c12 = MultCounter()
    _ = bini_12x12(A, B, 1e-2, c12)
    assert c12.mults == 1000

    err_e2 = np.linalg.norm(richardson_antithetic(bini_12x12, A, B, 1e-2) - C_ref, "fro") / norm_ref
    err_e3 = np.linalg.norm(richardson_antithetic(bini_12x12, A, B, 1e-3) - C_ref, "fro") / norm_ref
    assert 90.0 < (err_e2 / err_e3) < 110.0


def test_asymptotic_exponent_beats_strassen():
    """Verify log_12(1000) < log_2(7) < log_12(1331) < 3."""
    assert math.log(1000, 12) < math.log(7, 2) < math.log(11**3, 12) < 3.0


def test_graveyard_catastrophic_cancellation_and_fp32_instability():
    """Verify eps=1e-14 in FP64 and eps=1e-6 in FP32 suffer severe roundoff amplification."""
    rng = np.random.default_rng(2026)
    A = rng.standard_normal((2, 2))
    B = rng.standard_normal((2, 3))
    C_ref = A @ B
    norm_ref = np.linalg.norm(C_ref, "fro")

    err_eps14 = np.linalg.norm(bini_223(A, B, 1e-14) - C_ref, "fro") / norm_ref
    err_fp32 = np.linalg.norm(
        bini_223(A.astype(np.float32), B.astype(np.float32), np.float32(1e-6)).astype(np.float64) - C_ref,
        "fro",
    ) / norm_ref
    assert err_eps14 > 1e-3
    assert err_fp32 > 1e-2
