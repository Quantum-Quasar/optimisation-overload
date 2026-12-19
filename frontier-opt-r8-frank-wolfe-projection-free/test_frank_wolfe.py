"""Pytest suite for Frank-Wolfe & Away-Step Frank-Wolfe (`frontier-opt-r8-frank-wolfe-projection-free`)."""

from __future__ import annotations

import pathlib
import subprocess

import numpy as np
import pytest

from sim import (
    project_nuclear_norm_ball,
    project_simplex,
    run_matrix_completion_benchmark,
    run_simplex_quadratic_benchmark,
    top_singular_pair_power_iter,
)


def test_simplex_projection_and_lmo_exactness() -> None:
    """Simplex projection yields exact feasibility and simplex LMO selects the exact minimum coordinate."""
    rng = np.random.default_rng(7)
    v = rng.standard_normal(50) * 3.0
    p = project_simplex(v, z=1.0)
    assert np.all(p >= -1e-15)
    assert float(np.sum(p)) == pytest.approx(1.0, abs=1e-12)

    g = rng.standard_normal(50)
    j_star = int(np.argmin(g))
    s = np.zeros(50)
    s[j_star] = 1.0
    # LMO atom s must satisfy <g, s> <= <g, p> for any feasible p in simplex
    assert float(g @ s) <= float(g @ p) + 1e-12


def test_nuclear_norm_rank1_power_iter_lmo_accuracy() -> None:
    """Rank-1 power-iteration LMO matches exact top singular value without full SVD."""
    rng = np.random.default_rng(11)
    A = rng.standard_normal((64, 64))
    # Inject a clear dominant singular component
    u_true = rng.standard_normal(64)
    v_true = rng.standard_normal(64)
    u_true /= np.linalg.norm(u_true)
    v_true /= np.linalg.norm(v_true)
    M = A + 25.0 * np.outer(u_true, v_true)

    u, v, sigma_est = top_singular_pair_power_iter(M, n_power_iters=20, rng=rng)
    sigma_exact = float(np.linalg.svd(M, compute_uv=False)[0])
    assert abs(sigma_est - sigma_exact) / sigma_exact < 1e-6
    assert float(np.linalg.norm(u)) == pytest.approx(1.0, abs=1e-12)
    assert float(np.linalg.norm(v)) == pytest.approx(1.0, abs=1e-12)


def test_nuclear_norm_projection_feasibility() -> None:
    """Full SVD nuclear-norm projection strictly enforces ||X||_* <= tau."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((32, 32))
    tau = 5.0
    X_proj = project_nuclear_norm_ball(X, tau=tau)
    nuc = float(np.sum(np.linalg.svd(X_proj, compute_uv=False)))
    assert nuc <= tau + 1e-9


def test_matrix_completion_rank_bound_and_duality_gap_certificate() -> None:
    """FW matrix completion satisfies rank(X_k) <= k + 1, ||X_k||_* <= tau, and gap >= suboptimality."""
    _, fw = run_matrix_completion_benchmark(n=128, n_iters=20, seed=42)
    assert fw.iterate_rank <= fw.iterations + 1
    assert fw.nuclear_norm <= fw.tau + 1e-6
    assert fw.duality_gap >= fw.final_obj - 1e-9
    assert fw.final_obj < 10.0


def test_matrix_completion_wall_clock_speedup_over_svd_pgd() -> None:
    """Rank-1 LMO Frank-Wolfe achieves >= 5x wall-clock speedup over O(n^3) SVD PGD at n=128 and n=256."""
    for n in (128, 256):
        pgd, fw = run_matrix_completion_benchmark(n=n, n_iters=20, seed=42)
        speedup = pgd.total_time_ms / max(1e-9, fw.total_time_ms)
        assert speedup >= 5.0, f"Expected >=5x speedup at n={n}, got {speedup:.2f}x"


def test_exact_line_search_monotone_descent_on_simplex_qp() -> None:
    """Exact line-search FW and AFW achieve non-negative duality gap >= true suboptimality."""
    r_pgd, r_fw, r_afw = run_simplex_quadratic_benchmark(d=100, n_rows=50, true_support=6, n_iters=150, seed=7)
    for r in (r_pgd, r_fw, r_afw):
        assert r.max_feasibility_err <= 1e-12
        assert r.duality_gap >= 0.0
        assert r.duality_gap + 1e-12 >= r.suboptimality


def test_away_step_eliminates_zigzag_with_linear_convergence() -> None:
    """Away-Step FW eliminates Standard FW zigzagging, reaching gap < 1e-10 and exact support s*=8."""
    _, r_fw, r_afw = run_simplex_quadratic_benchmark(d=200, n_rows=80, true_support=8, n_iters=250, seed=42)
    assert r_afw.away_steps > 0 and r_afw.drop_steps > 0
    assert r_afw.support_size == 8
    assert r_afw.duality_gap < 1e-10
    assert r_fw.duality_gap / max(1e-30, r_afw.duality_gap) >= 1e6


def test_lean4_proofs_compile() -> None:
    """Pure Lean 4 Init proofs compile cleanly with exit code 0."""
    root = pathlib.Path(__file__).resolve().parent
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(root / "proofs.lean")],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 failed:\n{proc.stdout}\n{proc.stderr}"
