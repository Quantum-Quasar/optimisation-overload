"""Pytest suite for FWHT + Monarch / Butterfly Block-Diagonal Matrix Factorization."""

from __future__ import annotations

import math
import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    MonarchMatrix,
    benchmark_fwht,
    benchmark_monarch,
    fwht_inplace,
    make_structured_monarch_plus_noise,
    monarch_project,
    sylvester_hadamard,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_sylvester_hadamard_orthogonality_and_involution() -> None:
    """H_n @ H_n^T = n * I_n and applying fwht_inplace twice yields n * x bit-exactly."""
    rng = np.random.default_rng(7)
    for n in (2, 4, 8, 64, 256):
        H = sylvester_hadamard(n, dtype=np.int64)
        assert np.array_equal(H @ H.T, n * np.eye(n, dtype=np.int64))
        x = rng.integers(-20, 21, size=(n,), dtype=np.int64)
        assert np.array_equal(fwht_inplace(fwht_inplace(x)), n * x)


def test_fwht_bit_exact_and_float64_parity() -> None:
    """Iterative butterfly FWHT matches dense H_N @ x with 0 int64 error and <1e-12 float64 error."""
    rows = benchmark_fwht(sizes=(64, 256, 1024), batch_size=16, seed=42)
    for r in rows:
        assert r.int_max_abs_err == 0
        assert r.float_max_abs_err < 1e-12
        assert r.fwht_adds == r.n * int(round(math.log2(r.n)))
        assert r.dense_macs == r.n * r.n
        assert r.op_reduction > 10.0


def test_fwht_rejects_non_power_of_two() -> None:
    """FWHT raises ValueError on non-power-of-2 dimensions."""
    with pytest.raises(ValueError):
        fwht_inplace(np.ones(100))


def test_monarch_matvec_matches_dense_to_machine_precision() -> None:
    """Batched BLAS GEMM Monarch matvec matches explicit dense matrix multiplication."""
    rng = np.random.default_rng(11)
    for m in (4, 8, 16, 32):
        B1 = rng.standard_normal((m, m, m)) / math.sqrt(m)
        B2 = rng.standard_normal((m, m, m)) / math.sqrt(m)
        M = MonarchMatrix(B1=B1, B2=B2)
        W_dense = M.to_dense()
        X = rng.standard_normal((12, m * m))
        y_mon = M.matvec(X)
        y_dense = X @ W_dense.T
        assert np.max(np.abs(y_mon - y_dense)) < 1e-12
        # Also verify 1D vector path
        assert np.max(np.abs(M.matvec(X[0]) - y_dense[0])) < 1e-12


def test_monarch_closed_form_exact_recovery_and_noisy_projection() -> None:
    """Closed-form m^2 rank-1 SVD projection recovers exact Monarch matrices to ~1e-15 and bounds 5% noise."""
    rows = benchmark_monarch(sizes=(64, 256, 1024), batch_size=16, seed=42)
    for r in rows:
        assert r.exact_rel_err < 1e-13
        assert r.noisy_rel_err < 0.055
        assert r.random_iid_rel_err > 0.75  # Unstructured i.i.d. Gaussian is incompressible
        assert r.monarch_macs == 2 * (r.m ** 3)
        assert r.flop_reduction == pytest.approx(r.m / 2.0)


def test_monarch_represents_hadamard_exactly_at_square_sizes() -> None:
    """Sylvester Hadamard H_{m^2} = H_m ⊗ H_m is an exact Monarch matrix (0 projection error)."""
    for n in (16, 64, 256):
        H = sylvester_hadamard(n, dtype=np.float64)
        M = monarch_project(H)
        rel_err = float(np.linalg.norm(H - M.to_dense()) / np.linalg.norm(H))
        assert rel_err < 1e-13


def test_monarch_rejects_non_square_dimension() -> None:
    """Monarch projection requires N = m^2."""
    with pytest.raises(ValueError):
        monarch_project(np.eye(10))


def test_lean4_proofs_compile_clean_pure_init() -> None:
    """proofs.lean compiles with pure Lean 4 Init only (>=8 theorems, 0 sorry, 0 axioms, 0 Mathlib)."""
    lean_file = LAB_DIR / "proofs.lean"
    code = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))
    assert "import Mathlib" not in code
    assert re.search(r"\bsorry\b", code) is None
    assert re.search(r"\baxiom\b", code) is None
    theorems = re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 failed:\n{proc.stdout}\n{proc.stderr}"
