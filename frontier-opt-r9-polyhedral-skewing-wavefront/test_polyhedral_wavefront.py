"""Pytest suite for Polyhedral Loop Skewing & Wavefront Hyperplane Parallelization."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

from sim import (
    check_dependence_legality,
    gauss_seidel_naive_inner_parallel_broken,
    gauss_seidel_seq,
    gauss_seidel_wavefront,
    run_benchmarks,
    skew_2d,
    smith_waterman_seq,
    smith_waterman_wavefront_packed,
    smith_waterman_wavefront_strided,
    stencil_3d_seq,
    stencil_3d_wavefront,
    unskew_2d,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_unimodular_skew_bijectivity() -> None:
    """Verify skewing matrix [[1, 1], [0, 1]] has det=1 and exact integer inverse."""
    mat = np.array([[1, 1], [0, 1]], dtype=np.int64)
    inv = np.array([[1, -1], [0, 1]], dtype=np.int64)
    assert round(float(np.linalg.det(mat))) == 1
    assert np.array_equal(mat @ inv, np.eye(2, dtype=np.int64))
    for i in range(-20, 21):
        for j in range(-20, 21):
            t, p = skew_2d(i, j)
            assert unskew_2d(t, p) == (i, j)
            assert skew_2d(*unskew_2d(t, p)) == (t, p)


def test_dependence_legality_zero_hazards() -> None:
    """Verify strict dependence legality for positive dependences and hazard detection for illegal ones."""
    legal, edges, hazards = check_dependence_legality(48, 36, ((1, 0), (0, 1), (1, 1)))
    assert legal is True
    assert hazards == 0
    assert edges > 0

    # Illegal anti-diagonal dependence (1, -1) has T(i+1, j-1) = T(i, j) -> intra-wavefront hazard!
    bad_legal, _, bad_hazards = check_dependence_legality(16, 16, ((1, -1),))
    assert bad_legal is False
    assert bad_hazards > 0


def test_smith_waterman_bit_exact_square() -> None:
    """Verify strided and diagonal-packed wavefront Smith-Waterman match sequential bit-for-bit."""
    rng = np.random.default_rng(101)
    seq_a = rng.integers(0, 4, size=128, dtype=np.int32)
    seq_b = rng.integers(0, 4, size=128, dtype=np.int32)

    dp_seq = smith_waterman_seq(seq_a, seq_b)
    dp_wf = smith_waterman_wavefront_strided(seq_a, seq_b)
    pk_score, pk_last = smith_waterman_wavefront_packed(seq_a, seq_b)

    assert np.array_equal(dp_wf, dp_seq)
    assert pk_score == int(dp_seq.max())
    assert np.array_equal(pk_last, dp_seq[-1])


def test_gauss_seidel_bit_exact_square() -> None:
    """Verify polyhedral wavefront 2D Gauss-Seidel matches sequential with exact 0.0 difference."""
    rng = np.random.default_rng(202)
    U0 = rng.standard_normal((128, 128))
    F = rng.standard_normal((128, 128))
    h2 = 1.0 / (128 * 128)

    gs_seq = gauss_seidel_seq(U0, F, h2)
    gs_wf = gauss_seidel_wavefront(U0, F, h2)
    assert float(np.max(np.abs(gs_wf - gs_seq))) == 0.0


def test_rectangular_grids_tall_and_wide() -> None:
    """Verify bit-exactness on non-square rectangular grids (both M > N and M < N)."""
    rng = np.random.default_rng(303)
    for M, N in [(96, 37), (37, 96)]:
        seq_a = rng.integers(0, 4, size=M, dtype=np.int32)
        seq_b = rng.integers(0, 4, size=N, dtype=np.int32)
        dp_seq = smith_waterman_seq(seq_a, seq_b)
        dp_wf = smith_waterman_wavefront_strided(seq_a, seq_b)
        pk_score, pk_last = smith_waterman_wavefront_packed(seq_a, seq_b)
        assert np.array_equal(dp_wf, dp_seq)
        assert pk_score == int(dp_seq.max())
        assert np.array_equal(pk_last, dp_seq[-1])

        U0 = rng.standard_normal((M, N))
        F = rng.standard_normal((M, N))
        gs_seq = gauss_seidel_seq(U0, F, 1.0 / (M * N))
        gs_wf = gauss_seidel_wavefront(U0, F, 1.0 / (M * N))
        assert float(np.max(np.abs(gs_wf - gs_seq))) == 0.0


def test_3d_hyperplane_skewing_bit_exact() -> None:
    """Verify 3D hyperplane schedule T(i, j, k) = i + j + k matches sequential bit-for-bit."""
    rng = np.random.default_rng(404)
    A0 = rng.standard_normal((12, 10, 9))
    assert float(np.max(np.abs(stencil_3d_wavefront(A0) - stencil_3d_seq(A0)))) == 0.0


def test_naive_inner_j_parallel_race_condition_fails() -> None:
    """Verify unskewed inner-j parallelization introduces a large race-condition error."""
    rng = np.random.default_rng(42)
    U0 = rng.standard_normal((128, 128))
    F = rng.standard_normal((128, 128))
    gs_ok = gauss_seidel_seq(U0, F, 1.0 / (128 * 128))
    gs_bad = gauss_seidel_naive_inner_parallel_broken(U0, F, 1.0 / (128 * 128))
    assert float(np.max(np.abs(gs_bad - gs_ok))) > 0.1


def test_512x512_parallelism_and_wall_clock_speedup() -> None:
    """Verify 512x512 benchmarks achieve bit-exactness, >256x critical-path parallelism, and wall speedup."""
    dp_res, gs_res = run_benchmarks(n_dp=512, n_gs=512, seed=42)
    assert dp_res.max_diff == 0.0
    assert dp_res.packed_max_diff == 0.0
    assert dp_res.theoretical_parallelism > 256.0
    assert dp_res.packed_wall_speedup is not None and dp_res.packed_wall_speedup > 1.5

    assert gs_res.max_diff == 0.0
    assert gs_res.theoretical_parallelism > 255.0
    assert gs_res.wall_speedup > 3.0


def test_lean4_proofs_pure_core_and_compile() -> None:
    """Verify proofs.lean uses pure Lean 4 Init only (>=12 theorems, 0 sorry/axiom/Mathlib) and compiles."""
    proofs_path = LAB_DIR / "proofs.lean"
    clean = _strip_lean_comments(proofs_path.read_text(encoding="utf-8"))
    theorems = re.findall(r"\btheorem\s+[A-Za-z0-9_']+", clean)
    assert len(theorems) >= 12
    assert not re.search(r"\bsorry\b", clean)
    assert not re.search(r"\baxiom\b", clean)
    assert not re.search(r"\bMathlib\b", clean)

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr.strip() == ""
