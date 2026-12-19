"""Pytest suite for Levinson-Durbin `O(N^2)` Exact Toeplitz & Yule-Walker Solver
(`frontier-opt-r12-levinson-durbin-toeplitz-o-n2`).
"""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    build_dense_toeplitz,
    dense_toeplitz_solve,
    durbin_yule_walker,
    levinson_solve,
    levinson_solve_broken_no_reversal,
    make_spd_toeplitz_first_row,
    run_scaling_benchmark,
    trench_toeplitz_inverse,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def test_toeplitz_exact_persymmetry_and_symmetry() -> None:
    """Symmetric Toeplitz `T` satisfies `T = T^T` and `J T J = T` with `J^2 = I`."""
    n = 32
    r = make_spd_toeplitz_first_row(n)
    t_mat = build_dense_toeplitz(r)
    j_mat = np.eye(n)[::-1]
    assert np.allclose(j_mat @ j_mat, np.eye(n), atol=0.0)
    assert np.allclose(t_mat, t_mat.T, atol=0.0)
    assert np.allclose(j_mat @ t_mat @ j_mat, t_mat, atol=0.0)


@pytest.mark.parametrize("n", [16, 64, 256])
def test_durbin_yule_walker_exactness(n: int) -> None:
    """Durbin `O(N^2)` Yule-Walker solver matches dense `np.linalg.solve` to <1e-12."""
    r_full = make_spd_toeplitz_first_row(n + 1)
    a_durb, k_parcor, err_vars = durbin_yule_walker(r_full)
    a_dense = dense_toeplitz_solve(r_full[:n], -r_full[1 : n + 1])

    assert np.max(np.abs(a_durb - a_dense)) < 1e-12
    assert np.all(np.abs(k_parcor) < 1.0)
    assert np.all(err_vars > 0.0)
    assert np.all(np.diff(err_vars) <= 0.0)


@pytest.mark.parametrize("n", [17, 64, 256])
def test_general_levinson_arbitrary_rhs_exactness(n: int) -> None:
    """General Levinson `O(N^2)` solves `T x = b` for arbitrary RHS `b` to <1e-12."""
    rng = np.random.default_rng(100 + n)
    r = make_spd_toeplitz_first_row(n)
    b = rng.standard_normal(n).astype(np.float64)

    x_lev, k_parcor, err_vars = levinson_solve(r, b)
    x_dense = dense_toeplitz_solve(r, b)

    assert np.max(np.abs(x_lev - x_dense)) < 1e-12
    assert np.all(np.abs(k_parcor) < 1.0)
    assert np.all(err_vars > 0.0)


def test_durbin_variance_contraction_identity() -> None:
    """Exact identity `E_m = E_{m-1} * (1 - k_m^2)` holds to machine precision at every order."""
    r_full = make_spd_toeplitz_first_row(65)
    _, k_parcor, err_vars = durbin_yule_walker(r_full)
    for m in range(1, len(err_vars)):
        expected = err_vars[m - 1] * (1.0 - k_parcor[m - 1] ** 2)
        assert abs(err_vars[m] - expected) < 1e-15


def test_trench_gohberg_semencul_inverse_exactness() -> None:
    """Trench / Gohberg-Semencul `O(N^2)` inverse satisfies `T @ T_inv == I` to <1e-12."""
    n = 48
    r = make_spd_toeplitz_first_row(n)
    t_mat = build_dense_toeplitz(r)
    t_inv = trench_toeplitz_inverse(r)

    assert np.max(np.abs(t_mat @ t_inv - np.eye(n))) < 1e-12
    assert np.max(np.abs(t_inv - t_inv.T)) < 1e-12
    # Inverse of a persymmetric matrix is also persymmetric!
    j_mat = np.eye(n)[::-1]
    assert np.max(np.abs(j_mat @ t_inv @ j_mat - t_inv)) < 1e-12


def test_forgetting_persymmetry_reversal_j_breaks_solution() -> None:
    """Omitting exchange reversal `J` in Levinson update destroys solution accuracy."""
    rng = np.random.default_rng(7)
    r = make_spd_toeplitz_first_row(32)
    b = rng.standard_normal(32)
    x_bad = levinson_solve_broken_no_reversal(r, b)
    residual = float(np.max(np.abs(build_dense_toeplitz(r) @ x_bad - b)))
    assert residual > 0.1


def test_non_spd_zero_pivot_raises() -> None:
    """Non-SPD Toeplitz with singular leading principal submatrix (`r=[1, 1, ...]`) triggers ZeroDivisionError."""
    with pytest.raises(ZeroDivisionError):
        levinson_solve(np.array([1.0, 1.0, 0.5, 0.2]), np.array([1.0, 2.0, 3.0, 4.0]))


def test_scaling_speedup_and_flop_memory_collapse() -> None:
    """At `N=1024`, Levinson beats dense `O(N^3)` solve in wall-clock time with >300x FLOP/memory savings."""
    res = run_scaling_benchmark(sizes=(512, 1024), seed=42)
    assert res[1024].levinson_err < 1e-10
    assert res[1024].durbin_err < 1e-10
    assert res[1024].speedup_levinson_vs_dense > 1.5
    assert res[1024].flop_reduction_dense_vs_levinson > 300.0
    assert res[1024].mem_reduction_dense_vs_levinson > 300.0


def test_lean_proofs_pure_init_and_compile() -> None:
    """`proofs.lean` compiles cleanly with pure Init (>=12 theorems, 0 Mathlib/sorry/axiom)."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in text
    assert not re.search(r"\bsorry\b", text)
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", text, re.MULTILINE)
    assert len(theorems) >= 12

    proc = subprocess.run([str(LEAN_BIN), str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed: {proc.stderr}"
