"""
Pytest Suite for Remez Minimax Polynomial & Rational Padé Approximation
of GELU / SiLU / Exp (`frontier-opt-r12-remes-minimax-poly-gelu-silu`).
"""

from __future__ import annotations

import math
import pathlib
import subprocess
import numpy as np
import pytest

from sim import (
    HALF_LN2,
    INV_SQRT2,
    chebyshev_truncation_coeffs,
    eval_horner,
    exact_erf_vec,
    exact_gelu,
    exact_silu,
    exp_remez_range_reduced,
    gelu_remez_2seg_even,
    pade_3_3_exp,
    remez_exchange,
    run_graveyard_diagnostics,
    silu_remez_via_exp,
    taylor_exp_coeffs,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


@pytest.fixture(scope="module")
def exp_deg5():
    return remez_exchange("exp_deg5", np.exp, math.exp, -HALF_LN2, HALF_LN2, degree=5)


def test_remez_exchange_convergence_and_equioscillation(exp_deg5):
    assert exp_deg5.equiosc_ratio < 1.001
    assert exp_deg5.sign_alternations == 6
    assert len(exp_deg5.extrema_x) == 7
    # Extrema must be strictly increasing
    assert np.all(np.diff(exp_deg5.extrema_x) > 0.0)


def test_equioscillation_sign_alternation_on_extrema(exp_deg5):
    errs = exp_deg5.extrema_err
    for i in range(len(errs) - 1):
        assert errs[i] * errs[i + 1] < 0.0
    # Magnitudes within 0.1% of each other
    assert np.max(np.abs(errs)) / np.min(np.abs(errs)) < 1.001


def test_linf_dominance_over_taylor_and_chebyshev(exp_deg5):
    grid = np.linspace(-HALF_LN2, HALF_LN2, 10001)
    y = np.exp(grid)
    err_taylor = float(np.max(np.abs(y - eval_horner(taylor_exp_coeffs(5), grid))))
    err_cheb = float(
        np.max(np.abs(y - eval_horner(chebyshev_truncation_coeffs(np.exp, -HALF_LN2, HALF_LN2, 5), grid)))
    )
    assert exp_deg5.max_err < err_cheb
    assert err_taylor / exp_deg5.max_err > 20.0


def test_range_reduced_exp_across_minus20_to_20(exp_deg5):
    x = np.linspace(-20.0, 20.0, 20001)
    y_exact = np.exp(x)
    y_approx = exp_remez_range_reduced(x, exp_deg5.coeffs)
    max_rel = float(np.max(np.abs(y_exact - y_approx) / y_exact))
    assert max_rel < 1e-6


def test_symmetric_gelu_fma_halving_and_sub_1e6_accuracy():
    def gelu_res_u(u):
        s = np.sqrt(np.maximum(u, 0.0))
        return 0.5 * s * exact_erf_vec(s * INV_SQRT2)

    def gelu_res_u_scalar(u):
        s = math.sqrt(max(u, 0.0))
        return 0.5 * s * math.erf(s * INV_SQRT2)

    s1 = remez_exchange("s1", gelu_res_u, gelu_res_u_scalar, 0.0, 9.0, degree=9)
    s2 = remez_exchange("s2", gelu_res_u, gelu_res_u_scalar, 9.0, 30.25, degree=9)

    # Even symmetry halves FMA count: 9 FMAs for full degree 18
    assert len(s1.coeffs) - 1 == 9
    assert len(s2.coeffs) - 1 == 9
    assert s1.equiosc_ratio < 1.001
    assert s2.equiosc_ratio < 1.001

    x = np.linspace(-10.0, 10.0, 20001)
    y_hat = gelu_remez_2seg_even(x, s1.coeffs, s2.coeffs, split=3.0, bound=5.5)
    max_err = float(np.max(np.abs(exact_gelu(x) - y_hat)))
    assert max_err < 1e-6

    # Verify exact even symmetry of GELU(x) - x/2
    res_pos = gelu_remez_2seg_even(x, s1.coeffs, s2.coeffs, 3.0, 5.5) - 0.5 * x
    res_neg = gelu_remez_2seg_even(-x, s1.coeffs, s2.coeffs, 3.0, 5.5) - 0.5 * (-x)
    assert np.max(np.abs(res_pos - res_neg)) < 1e-13


def test_silu_range_reduced_accuracy(exp_deg5):
    x = np.linspace(-20.0, 20.0, 20001)
    err = float(np.max(np.abs(exact_silu(x) - silu_remez_via_exp(x, exp_deg5.coeffs))))
    assert err < 1e-6


def test_pade_3_3_rational_accuracy():
    grid = np.linspace(-HALF_LN2, HALF_LN2, 10001)
    err_pade = float(np.max(np.abs(np.exp(grid) - pade_3_3_exp(grid))))
    err_t6 = float(np.max(np.abs(np.exp(grid) - eval_horner(taylor_exp_coeffs(6), grid))))
    assert err_pade < 1e-8
    assert err_t6 / err_pade > 10.0


def test_graveyard_failure_modes():
    gy = run_graveyard_diagnostics()
    assert gy["taylor_erf_deg13_max_err"] > 10.0
    assert gy["equispaced_lagrange_gelu_deg16_max_err"] > 0.01
    assert gy["unreduced_exp_deg_for_1e6_at_20"] > 40


def test_lean4_proofs_compile_cleanly():
    proc = subprocess.run(
        [LEAN_BIN, str(ROOT / "proofs.lean")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
