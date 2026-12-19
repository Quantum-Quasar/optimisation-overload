"""Pytest suite for BitNet b1.58 TL1/TL2 Sign-Symmetry Lookup-Table Ternary GEMM."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sim import (
    build_sign_symmetry_table,
    encode_ternary_weights_lut,
    run_bitnet_benchmark,
    tl_lut_gemv,
)
from verify import verify_lean_proofs


def test_sign_symmetry_lut_halving_exact_counts() -> None:
    """Sign symmetry halves 3^g LUT to exact (3^g - 1)/2 non-zero entries + 1 zero entry."""
    for g, expected_half in ((2, 4), (3, 13), (4, 40)):
        mapping, canon = build_sign_symmetry_table(g)
        assert len(mapping) == 3 ** g
        assert len(canon) == expected_half + 1
        assert 2 * expected_half + 1 == 3 ** g


def test_exact_fp64_parity_for_tl1_tl2_tl4() -> None:
    """Zero-multiplication TL1 (g=2), TL2 (g=3), and TL4 (g=4) match FP64 W@x to <1e-12."""
    res = run_bitnet_benchmark(seed=42)
    for row in res["lut_rows"]:
        assert row["multiplies"] == 0
        assert row["max_abs_err"] < 1e-12
        assert row["rel_l2"] < 1e-12


def test_tl2_matches_every_single_27_ternary_triple() -> None:
    """Exhaustive numerical verification of all 27 ternary triples for TL2 (g=3)."""
    triples = np.array(
        [[w0, w1, w2] for w0 in (-1, 0, 1) for w1 in (-1, 0, 1) for w2 in (-1, 0, 1)],
        dtype=np.float64,
    )
    x = np.array([1.73205, -0.84147, 2.71828], dtype=np.float64)
    y_ref = triples @ x

    signs, indices, canon = encode_ternary_weights_lut(triples, g=3)
    y_lut, st = tl_lut_gemv(signs, indices, x, g=3, canon_tuples=canon)

    assert st["multiplies"] == 0
    assert st["lut_entries_nonzero"] == 13
    assert np.max(np.abs(y_lut - y_ref)) < 1e-14


def test_tl1_and_tl2_fit_16b_simd_while_tl4_spills() -> None:
    """TL1 (5 entries) and TL2 (14 entries) fit in 16-byte SIMD pshufb/tbl; TL4 (41) spills."""
    res = run_bitnet_benchmark(seed=42)
    by_g = {r["g"]: r for r in res["lut_rows"]}
    assert by_g[2]["fits_16b_simd"] is True
    assert by_g[3]["fits_16b_simd"] is True
    assert by_g[4]["fits_16b_simd"] is False


def test_add_count_and_hbm_bandwidth_compression() -> None:
    """TL2 achieves ~3x add reduction (2.993x at 4096x12288) and exact 9.60x HBM compression vs FP16."""
    res = run_bitnet_benchmark(seed=42)
    by_g = {r["g"]: r for r in res["lut_rows"]}
    assert by_g[2]["add_reduction_vs_dense_x"] > 1.95
    assert by_g[3]["add_reduction_vs_dense_x"] > 2.90
    assert math.isclose(by_g[2]["hbm_compression_vs_fp16_x"], 8.0, rel_tol=1e-9)
    assert math.isclose(by_g[3]["hbm_compression_vs_fp16_x"], 9.6, rel_tol=1e-9)
    # TL2 beats TL4 on packing density (1.667 vs 1.750 bits/w)
    assert by_g[3]["bits_per_weight"] < by_g[4]["bits_per_weight"]


def test_unamortized_tiny_m_lut_overhead_boundary() -> None:
    """For tiny output dimension M = 2, TL2 build adds (9/group) exceed naive adds (break-even M >= 5)."""
    rng = np.random.default_rng(1)
    W_tiny = rng.choice([-1, 0, 1], size=(2, 300)).astype(np.float64)
    x = rng.standard_normal(300)
    signs, indices, canon = encode_ternary_weights_lut(W_tiny, g=3)
    _, st = tl_lut_gemv(signs, indices, x, g=3, canon_tuples=canon)
    assert st["total_adds"] > 2 * 300  # Unamortized when M < 5 (Theorem 8 boundary!)


def test_lean4_proofs_compile_cleanly() -> None:
    """All >= 10 pure Lean 4 Init theorems compile with 0 errors, 0 warnings, 0 sorry, 0 axioms."""
    n_theorems = verify_lean_proofs(Path(__file__).resolve().parent)
    assert n_theorems >= 10
