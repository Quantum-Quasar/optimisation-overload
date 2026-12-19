"""Pytest suite for ADMM Operator Splitting (Cholesky Caching & Distributed Consensus)."""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pathlib
import subprocess
import numpy as np

from sim import (
    make_correlated_quant_problem,
    make_lasso_problem,
    quantize_prox,
    run_all_benchmarks,
    soft_threshold,
    solve_distributed_consensus_admm,
    solve_lasso_admm_cached,
    solve_lasso_admm_uncached,
    solve_lasso_subgradient_graveyard,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def test_soft_threshold_exact_prox_optimality_and_nonexpansiveness() -> None:
    rng = np.random.default_rng(1)
    u = rng.normal(0.0, 2.0, size=100)
    v = rng.normal(0.0, 2.0, size=100)
    kappa = 0.6

    su = soft_threshold(u, kappa)
    sv = soft_threshold(v, kappa)
    # 1-Lipschitz / nonexpansiveness
    assert np.all(np.abs(su - sv) <= np.abs(u - v) + 1e-12)
    # Odd symmetry
    assert np.allclose(soft_threshold(-u, kappa), -su)
    # Exact proximal optimality
    obj_star = 0.5 * (su - u) ** 2 + kappa * np.abs(su)
    for shift in (-1.0, -0.25, 0.25, 1.0):
        cand = su + shift
        obj_cand = 0.5 * (cand - u) ** 2 + kappa * np.abs(cand)
        assert np.all(obj_star <= obj_cand + 1e-12)


def test_quantize_prox_projects_onto_grid() -> None:
    v = np.array([-2.1, -0.62, -0.1, 0.26, 0.74, 2.5])
    q = quantize_prox(v, step=0.5, clip_val=1.5)
    expected = np.array([-1.5, -0.5, 0.0, 0.5, 0.5, 1.5])
    assert np.allclose(q, expected)


def test_cholesky_cached_vs_uncached_exact_equivalence_and_speedup() -> None:
    res = run_all_benchmarks()
    assert res["cached_vs_uncached_err"] < 1e-12
    assert res["cached"].factorizations == 1
    assert res["uncached"].factorizations == 120
    assert res["cholesky_speedup"] > 4.0


def test_admm_kkt_optimality_vs_subgradient_stall() -> None:
    A, b, _, lam = make_lasso_problem(m=180, d=320, nnz=24, seed=42)
    admm = solve_lasso_admm_cached(A, b, lam, rho=1.0, max_iter=120)
    subg = solve_lasso_subgradient_graveyard(A, b, lam, max_iter=600)
    assert admm.kkt_violation < 1e-10
    assert admm.primal_res < 1e-10 and admm.dual_res < 1e-10
    assert subg.kkt_violation > 0.1
    assert admm.objective < subg.objective


def test_adaptive_rho_rescues_ill_conditioned_fixed_rho() -> None:
    A, b, _, lam = make_lasso_problem(m=180, d=320, nnz=24, seed=42)
    fixed_bad = solve_lasso_admm_cached(A, b, lam, rho=500.0, max_iter=120, adaptive_rho=False)
    adaptive = solve_lasso_admm_cached(A, b, lam, rho=500.0, max_iter=120, adaptive_rho=True)
    assert fixed_bad.kkt_violation > 0.5
    assert adaptive.kkt_violation < 1e-9
    assert adaptive.objective < fixed_bad.objective


def test_distributed_consensus_lasso_matches_centralized() -> None:
    A, b, _, lam = make_lasso_problem(m=256, d=96, nnz=16, seed=7)
    _, cl = solve_distributed_consensus_admm(A, b, lam, num_workers=8, rho=1.0, max_iter=200)
    assert cl.ref_parity_err < 1e-6
    assert cl.primal_res < 1e-6
    assert cl.dual_res < 1e-6


def test_distributed_consensus_quantization_beats_naive_rounding() -> None:
    A_q, b_q = make_correlated_quant_problem(m=256, d=64, seed=19)
    z, cq = solve_distributed_consensus_admm(
        A_q, b_q, lam=0.0, num_workers=8, rho=0.25, max_iter=120, quant_step=0.5
    )
    # Every coordinate must lie strictly on the 0.5 discrete grid
    assert np.allclose(z * 2.0, np.round(z * 2.0))
    assert cq.objective < cq.naive_baseline_obj


def test_consensus_mean_parallel_axis_identity() -> None:
    rng = np.random.default_rng(99)
    X = rng.normal(0.0, 2.0, size=(8, 12))
    m = np.mean(X, axis=0)
    z = rng.normal(0.0, 2.0, size=12)
    lhs = float(np.sum((X - z[None, :]) ** 2))
    rhs = float(np.sum((X - m[None, :]) ** 2)) + 8.0 * float(np.sum((m - z) ** 2))
    assert abs(lhs - rhs) < 1e-11


def test_lean4_proofs_compile_cleanly() -> None:
    res = subprocess.run(
        [LEAN_BIN, str(LAB_DIR / "proofs.lean")],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean 4 failed:\n{res.stdout}\n{res.stderr}"
