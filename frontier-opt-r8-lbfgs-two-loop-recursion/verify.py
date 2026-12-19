"""
Standalone verification script for Nocedal's O(m d) Two-Loop L-BFGS Recursion.

Asserts:
1. Exact search-direction numerical equivalence (< 1e-12) vs explicit dense BFGS
   across d = 256, 1024, 2048 (m = 10), plus direct V^T H V + rho s s^T check.
2. Strict descent property (p_k^T g_k < 0) across all dimensions and trajectories.
3. Analytical memory, FLOP, and empirical wall-clock speedups.
4. Convergence on ill-conditioned quadratic and logistic regression problems.

Exits 0 on pass.
"""

from __future__ import annotations

import sys
import numpy as np

from sim import (
    benchmark_direction_equivalence_and_speed,
    benchmark_optimization_problems,
    explicit_dense_lbfgs_matrix,
    explicit_dense_lbfgs_matrix_direct_vtv,
    nocedal_two_loop_direction,
)


def main() -> int:
    # 1. Cross-check rank-2 dense formula vs direct V^T H V + rho s s^T on d = 64
    rng = np.random.default_rng(123)
    d_small, m_small = 64, 8
    s_list, y_list = [], []
    # Build SPD operator A so s^T y = s^T A s > 0
    M = rng.standard_normal((d_small, d_small))
    A = M.T @ M + np.eye(d_small)
    for _ in range(m_small):
        s = rng.standard_normal(d_small)
        y = A @ s
        s_list.append(s)
        y_list.append(y)
    g = rng.standard_normal(d_small)
    gamma = float(np.dot(s_list[-1], y_list[-1])) / float(
        np.dot(y_list[-1], y_list[-1])
    )

    H_vtv = explicit_dense_lbfgs_matrix_direct_vtv(d_small, s_list, y_list, gamma=gamma)
    H_r2 = explicit_dense_lbfgs_matrix(d_small, s_list, y_list, gamma=gamma)
    p_vtv = -(H_vtv @ g)
    p_tl = nocedal_two_loop_direction(g, s_list, y_list, gamma=gamma)

    vtv_mat_err = float(np.max(np.abs(H_vtv - H_r2)))
    vtv_dir_err = float(np.linalg.norm(p_tl - p_vtv)) / float(np.linalg.norm(p_vtv))
    assert vtv_mat_err < 1e-12, f"V^T H V matrix mismatch: {vtv_mat_err}"
    assert vtv_dir_err < 1e-12, f"Two-loop vs V^T H V mismatch: {vtv_dir_err}"
    assert float(np.dot(p_tl, g)) < 0.0, "Non-descent direction!"
    # Symmetry and positive-definiteness check on explicit H_vtv
    sym_err = float(np.max(np.abs(H_vtv - H_vtv.T)))
    min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (H_vtv + H_vtv.T))))
    assert sym_err < 1e-12, f"H_k not symmetric: {sym_err}"
    assert min_eig > 0.0, f"H_k not positive definite: min_eig={min_eig}"
    # Secant equation check for most recent pair: H_k y_{k-1} == s_{k-1}
    secant_err = float(np.linalg.norm(H_vtv @ y_list[-1] - s_list[-1])) / float(
        np.linalg.norm(s_list[-1])
    )
    assert secant_err < 1e-12, f"Secant equation violated: {secant_err}"

    # 2. Multi-dimension equivalence, memory, FLOP, and wall-clock verification
    rows = benchmark_direction_equivalence_and_speed(dims=(256, 1024, 2048), m=10)
    for r in rows:
        d = r["d"]
        assert r["rel_err"] < 1e-12, f"d={d}: rel_err={r['rel_err']} >= 1e-12"
        assert r["max_abs_err"] < 1e-12, f"d={d}: max_abs_err={r['max_abs_err']} >= 1e-12"
        assert r["descent_dot"] < 0.0, f"d={d}: not a descent direction"
        assert r["tl_mem_bytes"] < r["dense_mem_bytes"], f"d={d}: no memory reduction"
        assert r["tl_flops"] < r["dense_step_flops"], f"d={d}: no FLOP reduction"
        if d >= 1024:
            assert r["mem_reduction"] > 50.0, f"d={d}: expected >50x memory reduction"
            assert r["flop_speedup_vs_step"] > 100.0, f"d={d}: expected >100x FLOP reduction"
            assert r["wall_speedup_vs_step"] > 5.0, (
                f"d={d}: expected >5x wall-clock speedup, got {r['wall_speedup_vs_step']:.2f}x"
            )

    # 3. Full optimization trajectory verification (quadratic & logistic regression)
    opt = benchmark_optimization_problems(m=10)
    q_bb = opt["quadratic_bb"]
    q_ns = opt["quadratic_noscale"]
    assert q_bb.all_descent, "Quadratic trajectory had non-descent step"
    assert q_bb.max_dir_err_vs_dense < 1e-12, (
        f"Quadratic trajectory dense mismatch: {q_bb.max_dir_err_vs_dense}"
    )
    assert q_bb.grad_norm < 1e-4, f"Quadratic did not converge: ||g||={q_bb.grad_norm}"
    assert q_bb.grad_norm < q_ns.grad_norm or q_bb.iters <= q_ns.iters, (
        "BB scaling did not improve over unscaled H_0 = I"
    )

    for d, res in opt["logreg"].items():
        assert res.all_descent, f"LogReg d={d} had non-descent step"
        assert res.grad_norm < 1e-6, f"LogReg d={d} did not converge: ||g||={res.grad_norm}"
        assert res.history_f[-1] < res.history_f[0], f"LogReg d={d} loss did not decrease"
        if d == 256:
            assert res.max_dir_err_vs_dense < 1e-12, (
                f"LogReg d=256 dense mismatch: {res.max_dir_err_vs_dense}"
            )

    print("VERIFY_OK: All exact equivalence (<1e-12), symmetry, SPD, secant, descent, "
          "memory/FLOP/wall-clock, and convergence invariants passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
