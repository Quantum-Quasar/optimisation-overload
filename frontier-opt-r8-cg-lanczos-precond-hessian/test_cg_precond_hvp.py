"""Pytest suite for Matrix-Free Preconditioned CG, Lanczos, Pearlmutter HVP, and Steihaug-CG."""

from __future__ import annotations

import pathlib
import sys
import numpy as np
import pytest

LAB_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    dense_cholesky_solve,
    lanczos_condition_estimate,
    make_indefinite_system,
    make_spd_system,
    matrix_free_cg,
    run_benchmark,
    steihaug_cg_trust_region,
)
from verify import check_lean_proofs  # noqa: E402


def test_lean_proofs_compile_and_hygiene() -> None:
    """Pure Lean 4 Init-only proofs compile cleanly with >= 12 theorems and zero sorry/axiom."""
    assert check_lean_proofs() >= 12


def test_pearlmutter_hvp_matches_dense_and_finite_diff() -> None:
    """Matrix-free Pearlmutter HVP matches dense H @ v to <1e-13 and central-FD to <1e-7."""
    sys_obj = make_spd_system(d=128, rank=16, seed=11)
    rng = np.random.default_rng(7)
    x = rng.standard_normal(128)
    v = rng.standard_normal(128)

    hvp_v = sys_obj.hvp(v)
    dense_hv = sys_obj.materialize_dense() @ v
    assert np.linalg.norm(hvp_v - dense_hv) / np.linalg.norm(dense_hv) < 1e-13

    eps = 1e-6
    fd = (sys_obj.loss_grad(x + eps * v) - sys_obj.loss_grad(x - eps * v)) / (2.0 * eps)
    assert np.linalg.norm(hvp_v - fd) / np.linalg.norm(hvp_v) < 1e-7


@pytest.mark.parametrize("d", [256, 1024])
def test_cg_and_pcg_exact_agreement_with_cholesky(d: int) -> None:
    """Both unpreconditioned CG and Jacobi-PCG match dense Cholesky to < 1e-9."""
    sys_obj = make_spd_system(d=d, rank=32, kappa_diag=2500.0, seed=42)
    x_dense, _, _ = dense_cholesky_solve(sys_obj)

    cg = matrix_free_cg(sys_obj.hvp, sys_obj.g, tol=1e-11, max_iters=2 * d)
    pcg = matrix_free_cg(
        sys_obj.hvp, sys_obj.g, M_inv_diag=1.0 / sys_obj.diag_hessian(), tol=1e-11, max_iters=d
    )

    assert np.linalg.norm(cg.x - x_dense) / np.linalg.norm(x_dense) < 1e-9
    assert np.linalg.norm(pcg.x - x_dense) / np.linalg.norm(x_dense) < 1e-9


def test_krylov_a_orthogonality_and_residual_orthogonality() -> None:
    """Consecutive Krylov search directions are A-orthogonal and residuals are mutually orthogonal."""
    sys_obj = make_spd_system(d=256, rank=16, kappa_diag=500.0, seed=5)
    res = matrix_free_cg(
        sys_obj.hvp,
        sys_obj.g,
        tol=1e-12,
        max_iters=256,
        record_orthogonality=True,
        orth_window=10,
    )
    assert res.max_a_orth_err < 1e-10
    assert res.max_r_orth_err < 1e-10


def test_jacobi_preconditioning_reduces_iterations_and_condition_number() -> None:
    """Jacobi preconditioning collapses condition number (>8x) and cuts Krylov iterations (>5x)."""
    d = 1024
    sys_obj = make_spd_system(d=d, rank=32, kappa_diag=2500.0, seed=42)
    M_inv = 1.0 / sys_obj.diag_hessian()

    cg = matrix_free_cg(sys_obj.hvp, sys_obj.g, tol=1e-11, max_iters=2 * d)
    pcg = matrix_free_cg(sys_obj.hvp, sys_obj.g, M_inv_diag=M_inv, tol=1e-11, max_iters=2 * d)

    _, _, kappa_h = lanczos_condition_estimate(sys_obj.hvp, d=d, steps=60, seed=42)
    inv_sqrt = np.sqrt(M_inv)
    _, _, kappa_mh = lanczos_condition_estimate(
        lambda v: inv_sqrt * sys_obj.hvp(inv_sqrt * v), d=d, steps=60, seed=42
    )

    assert cg.iters / pcg.iters >= 5.0
    assert kappa_h / kappa_mh >= 8.0


def test_steihaug_cg_truncates_negative_curvature_with_strict_descent() -> None:
    """Steihaug-CG detects p^T H p <= 0 on an indefinite Hessian and steps to trust-region boundary."""
    indef = make_indefinite_system(d=256, rank=16, seed=99)
    radius = 5.0
    res = steihaug_cg_trust_region(indef.hvp, indef.g, radius=radius)

    assert res.truncated_neg_curv is True
    assert res.hit_trust_boundary is True
    assert abs(float(np.linalg.norm(res.x)) - radius) < 1e-9
    # Strict quadratic model descent below Q(0) = 0
    assert indef.quad_model(res.x) < -100.0


def test_memory_and_wallclock_scaling_at_d2048() -> None:
    """At d=2048, matrix-free PCG cuts memory by >600x and beats dense Cholesky by >10x wall-clock."""
    rows = run_benchmark(dims=(256, 2048), seed=42)
    r256, r2048 = rows[0], rows[1]

    assert r256.mem_reduction_x >= 80.0
    assert r2048.mem_reduction_x >= 600.0
    # Memory ratio scales linearly with d (O(d^2) / O(d) = O(d))
    assert r2048.mem_reduction_x > 7.5 * r256.mem_reduction_x
    assert r2048.pcg_speedup_vs_dense_x >= 10.0


def test_preconditioned_krylov_orthogonality_under_M_inv_metric() -> None:
    """Preconditioned CG preserves A-conjugacy of search directions and M^{-1}-orthogonality of residuals."""
    sys_obj = make_spd_system(d=256, rank=16, kappa_diag=1000.0, seed=19)
    M_inv = 1.0 / sys_obj.diag_hessian()
    res = matrix_free_cg(
        sys_obj.hvp,
        sys_obj.g,
        M_inv_diag=M_inv,
        tol=1e-12,
        max_iters=256,
        record_orthogonality=True,
        orth_window=10,
    )
    assert res.max_a_orth_err < 1e-10
    assert res.max_r_orth_err < 1e-10
