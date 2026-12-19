"""Pytest suite for Strang/Chan Circulant-Preconditioned FFT-Toeplitz Conjugate Gradient."""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pathlib
import subprocess
import numpy as np
from scipy.linalg import toeplitz

from sim import (
    build_circulant_embedding_rfft,
    chan_circulant_first_col,
    make_kms_toeplitz_col,
    make_matern32_toeplitz_col,
    run_scaling_benchmark,
    solve_toeplitz_dense_cholesky,
    solve_toeplitz_fft_cg,
    strang_circulant_first_col,
    toeplitz_fft_matvec,
    unpadded_circulant_graveyard_matvec,
    verify_chan_frobenius_optimality,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def test_circulant_embedding_matvec_exact_parity() -> None:
    rng = np.random.default_rng(1)
    for N in (17, 64, 128):
        t = make_kms_toeplitz_col(N, rho=0.92)
        x = rng.normal(size=N)
        y_dense = toeplitz(t) @ x
        y_fft = toeplitz_fft_matvec(build_circulant_embedding_rfft(t), x)
        assert np.max(np.abs(y_fft - y_dense)) < 1e-12


def test_unpadded_circulant_graveyard_causes_aliasing() -> None:
    t = make_kms_toeplitz_col(64, rho=0.95)
    x = np.random.default_rng(2).normal(size=64)
    y_dense = toeplitz(t) @ x
    y_alias = unpadded_circulant_graveyard_matvec(t, x)
    assert np.max(np.abs(y_alias - y_dense)) > 0.5


def test_chan_and_strang_preconditioner_symmetry_and_spd() -> None:
    t = make_kms_toeplitz_col(64, rho=0.96)
    c_chan = chan_circulant_first_col(t)
    c_strang = strang_circulant_first_col(t)
    # Symmetric circulant first column satisfies c[k] == c[N - k]
    assert np.allclose(c_chan[1:], c_chan[:0:-1])
    assert np.allclose(c_strang[1:], c_strang[:0:-1])
    # Chan preconditioner is guaranteed strictly SPD for SPD Toeplitz
    assert np.all(np.fft.rfft(c_chan).real > 0.0)


def test_chan_frobenius_optimality_beats_strang_and_perturbations() -> None:
    frob = verify_chan_frobenius_optimality(N=32, seed=7)
    assert frob["frob_chan"] < frob["frob_strang"]
    assert frob["frob_chan"] <= frob["min_perturbed_frob"] + 1e-12


def test_kms_o1_iterations_independent_of_N() -> None:
    rows = run_scaling_benchmark(kernel="kms", seed=42)
    for row in rows:
        assert row["err_chan"] < 1e-10
        assert row["err_strang"] < 1e-10
        assert row["cg_chan"].iterations <= 12
    # At N=4096, Chan/Strang PCG is vastly faster in iterations and wall-clock than unprec CG & Dense
    r4096 = rows[-1]
    assert r4096["cg_chan"].iterations <= 10
    assert r4096["cg_strang"].iterations <= 10
    assert r4096["cg_none"].iterations > 400
    assert r4096["speedup_chan_vs_dense"] > 50.0
    assert r4096["mem_ratio"] == 1024.0


def test_ill_conditioned_kms_rho_099_solver_accuracy() -> None:
    N = 512
    t = make_kms_toeplitz_col(N, rho=0.99)
    b = np.random.default_rng(13).normal(size=N)
    dense = solve_toeplitz_dense_cholesky(t, b)
    chan = solve_toeplitz_fft_cg(t, b, precond="chan", tol=1e-11, max_iter=200)
    unprec = solve_toeplitz_fft_cg(t, b, precond="none", tol=1e-11, max_iter=200)
    rel_err = float(np.linalg.norm(chan.x - dense.x) / np.linalg.norm(dense.x))
    assert rel_err < 1e-9
    assert chan.iterations < 25
    assert unprec.iterations == 200  # Unpreconditioned CG fails to converge within 200 iters!


def test_matern32_gp_kernel_parity_and_speedup() -> None:
    N = 1024
    t = make_matern32_toeplitz_col(N, lengthscale=12.0, nugget=1e-3)
    b = np.random.default_rng(21).normal(size=N)
    dense = solve_toeplitz_dense_cholesky(t, b)
    strang = solve_toeplitz_fft_cg(t, b, precond="strang", tol=1e-11, max_iter=100)
    chan = solve_toeplitz_fft_cg(t, b, precond="chan", tol=1e-11, max_iter=100)
    assert np.linalg.norm(strang.x - dense.x) / np.linalg.norm(dense.x) < 1e-10
    assert np.linalg.norm(chan.x - dense.x) / np.linalg.norm(dense.x) < 1e-10
    assert strang.iterations <= 10 and chan.iterations <= 25


def test_storage_memory_collapse_O_N_vs_O_N2() -> None:
    t = make_kms_toeplitz_col(1024, rho=0.95)
    b = np.ones(1024)
    dense = solve_toeplitz_dense_cholesky(t, b)
    chan = solve_toeplitz_fft_cg(t, b, precond="chan")
    assert dense.storage_bytes == 1024 * 1024 * 8
    assert chan.storage_bytes == 4 * 1024 * 8
    assert dense.storage_bytes // chan.storage_bytes == 256


def test_lean4_proofs_compile_cleanly() -> None:
    res = subprocess.run(
        [LEAN_BIN, str(LAB_DIR / "proofs.lean")],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean 4 failed:\n{res.stdout}\n{res.stderr}"
