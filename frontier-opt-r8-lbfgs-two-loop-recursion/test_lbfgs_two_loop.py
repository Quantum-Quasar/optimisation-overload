"""
Pytest suite for Nocedal's O(m d) Two-Loop L-BFGS Recursion (>= 8 tests).
Covers: exact equivalence, V^T H V cross-check, symmetry/SPD/secant properties,
curvature safeguard, BB scaling, convergence, complexity bounds, and m=0/m=1 edge cases.
"""

import numpy as np
import pytest

from sim import (
    dense_bfgs_matvec_flops,
    dense_bfgs_memory_bytes,
    dense_bfgs_step_flops,
    explicit_dense_lbfgs_direction,
    explicit_dense_lbfgs_matrix,
    explicit_dense_lbfgs_matrix_direct_vtv,
    lbfgs_memory_bytes,
    lbfgs_two_loop_flops,
    make_ill_conditioned_quadratic,
    make_logistic_problem,
    nocedal_two_loop_direction,
    run_lbfgs,
)


def _make_spd_pairs(d: int, m: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((d, d))
    A = M.T @ M + 0.5 * np.eye(d)
    s_list, y_list = [], []
    for _ in range(m):
        s = rng.standard_normal(d)
        y = A @ s
        s_list.append(s)
        y_list.append(y)
    g = rng.standard_normal(d)
    gamma = (
        float(np.dot(s_list[-1], y_list[-1])) / float(np.dot(y_list[-1], y_list[-1]))
        if m > 0
        else 1.0
    )
    return s_list, y_list, g, gamma


@pytest.mark.parametrize("d", [64, 256, 1024])
def test_exact_equivalence_vs_dense_bfgs(d: int):
    """Nocedal two-loop matches explicit dense BFGS direction to < 1e-12."""
    s_list, y_list, g, gamma = _make_spd_pairs(d=d, m=10, seed=100 + d)
    p_dense, _ = explicit_dense_lbfgs_direction(g, s_list, y_list, gamma=gamma)
    p_tl = nocedal_two_loop_direction(g, s_list, y_list, gamma=gamma)
    rel_err = np.linalg.norm(p_tl - p_dense) / np.linalg.norm(p_dense)
    assert rel_err < 1e-12
    assert np.dot(p_tl, g) < 0.0


def test_direct_vtv_symmetry_spd_and_secant():
    """Explicit V^T H V + rho s s^T matches two-loop, is symmetric SPD, and obeys H y = s."""
    s_list, y_list, g, gamma = _make_spd_pairs(d=48, m=6, seed=21)
    H_vtv = explicit_dense_lbfgs_matrix_direct_vtv(48, s_list, y_list, gamma=gamma)
    H_r2 = explicit_dense_lbfgs_matrix(48, s_list, y_list, gamma=gamma)
    p_tl = nocedal_two_loop_direction(g, s_list, y_list, gamma=gamma)

    assert np.max(np.abs(H_vtv - H_r2)) < 1e-12
    assert np.linalg.norm(p_tl - (-(H_vtv @ g))) / np.linalg.norm(p_tl) < 1e-12
    # Symmetry
    assert np.max(np.abs(H_vtv - H_vtv.T)) < 1e-12
    # Strict positive definiteness
    assert np.min(np.linalg.eigvalsh(0.5 * (H_vtv + H_vtv.T))) > 0.0
    # Secant equation on most recent pair: H_k y_{k-1} = s_{k-1}
    secant_err = np.linalg.norm(H_vtv @ y_list[-1] - s_list[-1]) / np.linalg.norm(
        s_list[-1]
    )
    assert secant_err < 1e-12


def test_edge_case_m_zero():
    """m = 0 reduces exactly to scaled steepest descent p = -gamma * g."""
    rng = np.random.default_rng(99)
    g = rng.standard_normal(128)
    gamma = 2.5
    p_tl = nocedal_two_loop_direction(g, [], [], gamma=gamma)
    p_dense, _ = explicit_dense_lbfgs_direction(g, [], [], gamma=gamma)
    assert np.allclose(p_tl, -gamma * g, atol=1e-15, rtol=1e-15)
    assert np.allclose(p_tl, p_dense, atol=1e-15, rtol=1e-15)
    assert np.dot(p_tl, g) < 0.0


def test_edge_case_m_one():
    """m = 1 single-pair L-BFGS matches explicit single-step BFGS to < 1e-13."""
    s_list, y_list, g, gamma = _make_spd_pairs(d=128, m=1, seed=55)
    p_tl = nocedal_two_loop_direction(g, s_list, y_list, gamma=gamma)
    p_dense, H = explicit_dense_lbfgs_direction(g, s_list, y_list, gamma=gamma)
    rel_err = np.linalg.norm(p_tl - p_dense) / np.linalg.norm(p_dense)
    assert rel_err < 1e-13
    # Verify H y_0 == s_0
    assert np.linalg.norm(H @ y_list[0] - s_list[0]) < 1e-12


def test_curvature_safeguard_prevents_ascent():
    """Negative curvature pair s^T y < 0 breaks SPD and causes ascent if unguarded,
    while curvature safeguard skips it and preserves descent."""
    rng = np.random.default_rng(17)
    d = 32
    s = rng.standard_normal(d)
    # Deliberately negative curvature y = -2 s => s^T y < 0
    y = -2.0 * s
    g = s.copy()  # aligned with s so p^T g flips sign!
    p_unguarded = nocedal_two_loop_direction(g, [s], [y], gamma=1.0)
    # Without safeguard, H_1 g = (s^T y)^{-1} s (s^T g) < 0 => p = -H_1 g has p^T g > 0!
    assert np.dot(p_unguarded, g) > 0.0, "Expected ascent direction under s^T y < 0"

    # Now test safeguard inside optimizer on a non-convex quartic saddle
    def nonconvex_fn(x: np.ndarray):
        # f(x) = sum(0.25 x^4 - 0.5 x^2) + 0.01 ||x||^2
        val = float(np.sum(0.25 * x**4 - 0.5 * x**2))
        grad = x**3 - x
        return val, grad

    res = run_lbfgs(
        nonconvex_fn,
        np.linspace(0.05, 0.2, 16),
        m=5,
        max_iter=40,
        use_curvature_safeguard=True,
    )
    assert res.history_f[-1] < res.history_f[0]
    assert np.isfinite(res.f_val)


def test_bb_initial_scaling_improves_ill_conditioned_quadratic():
    """Barzilai-Borwein initial scaling gamma_k = (s^T y)/(y^T y) drastically
    outperforms unscaled H_0 = I on an ill-conditioned quadratic."""
    prob = make_ill_conditioned_quadratic(d=128, kappa=1e4, seed=42)
    x0 = np.zeros(128)
    res_bb = run_lbfgs(
        prob.value_and_grad, x0, m=10, max_iter=1000, tol=1e-7, use_bb_scaling=True
    )
    res_unscaled = run_lbfgs(
        prob.value_and_grad, x0, m=10, max_iter=1000, tol=1e-7, use_bb_scaling=False
    )
    assert res_bb.all_descent
    assert res_bb.grad_norm < 1e-4
    assert res_bb.grad_norm < res_unscaled.grad_norm


def test_logistic_regression_convergence_and_parity():
    """L-BFGS converges smoothly on ill-conditioned L2 logistic regression while
    matching explicit dense L-BFGS to < 1e-12 along the trajectory."""
    prob = make_logistic_problem(n_samples=300, d=128, l2=1e-2, seed=42)
    w0 = np.zeros(128)
    res = run_lbfgs(
        prob.value_and_grad,
        w0,
        m=10,
        max_iter=60,
        tol=1e-7,
        use_bb_scaling=True,
        verify_against_dense_every=10,
    )
    assert res.all_descent
    assert res.grad_norm < 1e-6
    assert res.max_dir_err_vs_dense < 1e-12
    assert res.history_f[-1] < res.history_f[0]


def test_complexity_memory_and_flop_bounds():
    """Verify strict O(m d) vs O(d^2) memory and FLOP reductions for 2m < d."""
    m = 10
    for d in (256, 1024, 2048):
        assert 2 * m < d
        assert lbfgs_memory_bytes(d, m) < dense_bfgs_memory_bytes(d)
        assert lbfgs_two_loop_flops(d, m) < dense_bfgs_step_flops(d)
        if d >= 1024:
            assert dense_bfgs_memory_bytes(d) / lbfgs_memory_bytes(d, m) > 50.0
            assert dense_bfgs_matvec_flops(d) / lbfgs_two_loop_flops(d, m) > 20.0
