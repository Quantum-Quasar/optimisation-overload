"""Pytest test suite for Golomb-Rice & Elias-Gamma Sparse CSR Index Coding."""

from __future__ import annotations

import numpy as np
import pytest

from sim import (
    decode_elias_gamma_stream,
    decode_golomb_rice_stream,
    encode_elias_gamma_stream,
    encode_golomb_rice_stream,
    expected_gr_bits_geometric,
    gaps_to_indices,
    generate_sparse_csr_rows,
    indices_to_gaps,
    optimal_rice_k,
    run_graveyard_comparisons,
    run_sparsity_sweep,
    shannon_geometric_entropy,
)


def test_gap_transform_exact_bijection() -> None:
    """Gap transform is a 100% lossless bijection on strictly increasing CSR column indices."""
    rows = generate_sparse_csr_rows(16, 1024, sparsity=0.90, seed=11)
    for row in rows:
        gaps = indices_to_gaps(row)
        assert all(g >= 0 for g in gaps)
        assert gaps_to_indices(gaps) == row


def test_gap_transform_rejects_unsorted_indices() -> None:
    """Non-increasing index streams raise ValueError."""
    with pytest.raises(ValueError):
        indices_to_gaps([5, 5, 10])
    with pytest.raises(ValueError):
        indices_to_gaps([10, 3])


def test_golomb_rice_bit_exact_roundtrip_all_k() -> None:
    """Streaming Golomb-Rice round-trips bit-exactly across k = 0..8 and edge values."""
    vals = [0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 127, 255, 1023, 4095]
    for k in range(9):
        packed, nbits = encode_golomb_rice_stream(vals, k)
        expected_bits = sum((v >> k) + 1 + k for v in vals)
        assert nbits == expected_bits
        assert decode_golomb_rice_stream(packed, len(vals), k) == vals


def test_elias_gamma_bit_exact_roundtrip() -> None:
    """Streaming Elias-Gamma round-trips bit-exactly with exact 2*floor(log2(n+1))+1 length."""
    vals = [0, 1, 2, 3, 4, 7, 8, 15, 16, 63, 128, 1024, 4095]
    packed, nbits = encode_elias_gamma_stream(vals)
    expected_bits = sum(2 * ((v + 1).bit_length() - 1) + 1 for v in vals)
    assert nbits == expected_bits
    assert decode_elias_gamma_stream(packed, len(vals)) == vals


def test_optimal_k_star_tracks_theoretical_minimum() -> None:
    """Analytical k* = floor(log2(ln(2) * mean_gap)) is within 1 of exact geometric optimum."""
    for sparsity in (0.50, 0.75, 0.90, 0.95, 0.98, 0.99):
        mean_gap = sparsity / (1.0 - sparsity)
        k_star = optimal_rice_k(mean_gap)
        k_exact = min(range(12), key=lambda kk: expected_gr_bits_geometric(sparsity, kk))
        assert abs(k_star - k_exact) <= 1
        assert expected_gr_bits_geometric(sparsity, k_star) >= shannon_geometric_entropy(sparsity) - 1e-9


def test_golomb_rice_beats_int32_and_elias_gamma_across_sparsities() -> None:
    """Golomb-Rice achieves 3.9x-16x compression vs INT32 and beats Elias-Gamma at every sparsity."""
    sweep = run_sparsity_sweep(num_rows=32, num_cols=2048, seed=7)
    for row in sweep:
        assert row["gr_roundtrip_exact"] is True
        assert row["eg_roundtrip_exact"] is True
        assert row["gr_bits_per_nnz"] < row["eg_bits_per_nnz"]
        assert row["gr_index_compression_x"] > 3.9
        assert row["bf16_csr_hbm_savings_pct"] > 49.0


def test_graveyard_failure_modes() -> None:
    """All 4 rejected naive designs exhibit severe bit-rate regressions."""
    gy = run_graveyard_comparisons(seed=42)
    assert gy["s99_unary_k0_bits_per_nnz"] > 3.0 * 32.0  # Worse than raw INT32!
    assert gy["s99_elias_gamma_bits_per_nnz"] > 1.4 * gy["s99_gr_opt_bits_per_nnz"]
    assert gy["s90_raw_ungapped_gr_bits_per_nnz"] > 2.5 * gy["s90_gap_gr_bits_per_nnz"]
    assert gy["s50_oversized_k10_bits_per_nnz"] > 5.0 * gy["s50_opt_k0_bits_per_nnz"]


def test_deterministic_reproducibility() -> None:
    """Repeated simulation sweeps are bit-identical."""
    assert run_sparsity_sweep(num_rows=16, num_cols=1024, seed=42) == run_sparsity_sweep(
        num_rows=16, num_cols=1024, seed=42
    )
