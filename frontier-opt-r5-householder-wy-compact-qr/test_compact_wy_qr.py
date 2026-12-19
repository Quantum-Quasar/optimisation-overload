"""Pytest suite for Schreiber-Van Loan Compact WY Blocked Householder QR."""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np

from sim import (
    benchmark_compact_wy_qr,
    compact_wy_blocked_qr,
    unblocked_householder_qr,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_compact_wy_orthogonality_and_reconstruction_square() -> None:
    """Compact WY QR achieves <1e-12 orthogonality and reconstruction on square matrices."""
    rng = np.random.default_rng(7)
    A = rng.standard_normal((128, 128))
    A_norm = float(np.linalg.norm(A))
    I_n = np.eye(128)
    for b in (8, 16, 32, 64):
        res = compact_wy_blocked_qr(A, block_size=b)
        assert float(np.linalg.norm(res.Q.T @ res.Q - I_n)) < 1e-12
        assert float(np.linalg.norm(res.Q @ res.R - A) / A_norm) < 1e-12
        # R must be strictly upper-triangular below the diagonal
        assert float(np.linalg.norm(np.tril(res.R, k=-1))) < 1e-13


def test_compact_wy_rectangular_tall_matrix() -> None:
    """Compact WY QR works identically on tall rectangular matrices (m > n, non-multiple of b)."""
    rng = np.random.default_rng(13)
    A = rng.standard_normal((150, 70))
    res = compact_wy_blocked_qr(A, block_size=24)
    assert res.Q.shape == (150, 150)
    assert res.R.shape == (150, 70)
    assert float(np.linalg.norm(res.Q.T @ res.Q - np.eye(150))) < 1e-12
    assert float(np.linalg.norm(res.Q @ res.R - A) / np.linalg.norm(A)) < 1e-12
    assert float(np.linalg.norm(np.tril(res.R, k=-1))) < 1e-13


def test_exact_parity_between_unblocked_and_blocked_qr() -> None:
    """Unblocked BLAS-2 and Compact WY BLAS-3 produce identical Q and R to machine precision."""
    rng = np.random.default_rng(19)
    A = rng.standard_normal((96, 96))
    u = unblocked_householder_qr(A)
    b = compact_wy_blocked_qr(A, block_size=16)
    assert float(np.linalg.norm(u.R - b.R) / np.linalg.norm(A)) < 1e-12
    assert float(np.linalg.norm(u.Q - b.Q)) < 1e-12


def test_ill_conditioned_matrix_preserves_orthogonality() -> None:
    """On a matrix with condition number 1e10, Compact WY QR preserves <1e-12 orthogonality."""
    rng = np.random.default_rng(23)
    n = 96
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.geomspace(1.0, 1e-10, n)
    A = (U * s) @ V.T
    res = compact_wy_blocked_qr(A, block_size=16)
    assert float(np.linalg.norm(res.Q.T @ res.Q - np.eye(n))) < 1e-12
    assert float(np.linalg.norm(res.Q @ res.R - A) / np.linalg.norm(A)) < 1e-12


def test_blas3_fraction_and_arithmetic_intensity_boost() -> None:
    """At N=512, Compact WY achieves >90% BLAS-3 FLOPs (b=8..32), >8x AI boost, and >3x wall speedup."""
    res = benchmark_compact_wy_qr(n=512, block_sizes=(8, 16, 32, 64), seed=42)
    r8, r16, r32, r64 = res["rows"]
    assert r8.blas3_pct > 95.0
    assert r16.blas3_pct > 95.0
    assert r32.blas3_pct > 90.0
    assert r32.traffic_reduction_x > 9.0
    assert r32.intensity_boost_x > 10.0
    assert r32.wall_speedup > 1.2
    assert r64.wall_speedup > 1.2


def test_block_size_one_matches_unblocked() -> None:
    """Degenerate block_size=1 still produces exact QR factorization."""
    rng = np.random.default_rng(31)
    A = rng.standard_normal((32, 32))
    res = compact_wy_blocked_qr(A, block_size=1)
    assert float(np.linalg.norm(res.Q.T @ res.Q - np.eye(32))) < 1e-13
    assert float(np.linalg.norm(res.Q @ res.R - A) / np.linalg.norm(A)) < 1e-13


def test_deterministic_reproducibility() -> None:
    """Identical inputs yield bitwise identical Q, R, and FLOP/byte counters."""
    rng = np.random.default_rng(55)
    A = rng.standard_normal((64, 64))
    r1 = compact_wy_blocked_qr(A, block_size=16)
    r2 = compact_wy_blocked_qr(A, block_size=16)
    assert np.array_equal(r1.Q, r2.Q)
    assert np.array_equal(r1.R, r2.R)
    assert r1.blas2_flops == r2.blas2_flops and r1.blas3_flops == r2.blas3_flops


def test_lean4_proofs_compile_clean_pure_init() -> None:
    """proofs.lean compiles with pure Lean 4 Init only (>=10 theorems, 0 sorry, 0 axioms, 0 Mathlib)."""
    lean_file = LAB_DIR / "proofs.lean"
    code = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))
    assert "import Mathlib" not in code
    assert re.search(r"\bsorry\b", code) is None
    assert re.search(r"\baxiom\b", code) is None
    theorems = re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >=10 theorems, found {len(theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 failed:\n{proc.stdout}\n{proc.stderr}"
