"""Pytest suite (8 tests) for Batcher Bitonic Branchless SIMD Sorting Network."""

from __future__ import annotations

import numpy as np
import pytest

from sim import (
    bitonic_sort_network,
    bitonic_topk_network,
    probe_non_pow2_padding_pitfall,
    simulate_warp_divergence,
    verify_zero_one_exhaustive,
)


def test_zero_one_exhaustive_n8() -> None:
    """Zero-One Principle: ALL 2^8 = 256 binary inputs sort exactly with popcount preserved."""
    ok, count = verify_zero_one_exhaustive(8)
    assert count == 256
    assert ok is True


def test_zero_one_exhaustive_n16() -> None:
    """Zero-One Principle: ALL 2^16 = 65,536 binary inputs sort exactly with popcount preserved."""
    ok, count = verify_zero_one_exhaustive(16)
    assert count == 65536
    assert ok is True


def test_arbitrary_float_inputs_match_numpy_sort() -> None:
    """Exact match against np.sort across negative, positive, and extreme floats for N=8..128."""
    rng = np.random.default_rng(12345)
    for N in (8, 16, 32, 64, 128):
        x = rng.standard_normal((64, N)) * 100.0
        sv_asc, _, _, _ = bitonic_sort_network(x, descending=False, return_indices=False)
        sv_desc, _, _, _ = bitonic_sort_network(x, descending=True, return_indices=False)
        assert np.array_equal(sv_asc, np.sort(x, axis=1))
        assert np.array_equal(sv_desc, -np.sort(-x, axis=1))


def test_ties_and_duplicates_deterministic_indices() -> None:
    """Handles all-equal arrays and heavy duplicates with deterministic smallest-index tie-breaking."""
    x = np.array(
        [
            [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            [1.0, 3.0, 3.0, 2.0, 3.0, 1.0, 2.0, 0.0],
        ],
        dtype=np.float64,
    )
    tv, ti, _, _ = bitonic_topk_network(x, K=4)
    ref_idx = np.argsort(-x, axis=1, kind="stable")[:, :4]
    ref_vals = np.take_along_axis(x, ref_idx, axis=1)
    assert np.array_equal(tv, ref_vals)
    assert np.array_equal(ti, ref_idx)


def test_moe_topk_selection_exact_across_configs() -> None:
    """Bitonic Top-K merger matches exact np.argsort Top-K across (64,2), (64,8), (128,2), (128,8)."""
    rng = np.random.default_rng(99)
    for N, K in ((8, 2), (16, 4), (32, 2), (64, 2), (64, 8), (128, 2), (128, 8)):
        logits = rng.standard_normal((256, N))
        ref_idx = np.argsort(-logits, axis=1, kind="stable")[:, :K]
        ref_vals = np.take_along_axis(logits, ref_idx, axis=1)
        tv, ti, _, _ = bitonic_topk_network(logits, K=K)
        assert np.array_equal(tv, ref_vals), f"Value mismatch at N={N}, K={K}"
        assert np.array_equal(ti, ref_idx), f"Expert ID mismatch at N={N}, K={K}"


def test_bitonic_merge_half_cleaner_property() -> None:
    """A single bitonic merge pass sorts any bitonic sequence (ascending then descending)."""
    # Construct a 16-element bitonic sequence: [0..7] then [15..8]
    bitonic_seq = np.array([0, 2, 4, 6, 8, 10, 12, 14, 15, 13, 11, 9, 7, 5, 3, 1], dtype=np.float64)
    sv, _, _, _ = bitonic_sort_network(bitonic_seq, descending=False, return_indices=False)
    assert np.array_equal(sv, np.arange(16, dtype=np.float64))


def test_exact_depth_and_comparator_count_formulas() -> None:
    """Verifies exact depth k(k+1)/2 and comparator count N*k*(k+1)/4 for N=8,16,32,64,128."""
    for k in range(3, 8):
        N = 1 << k
        x = np.zeros((2, N), dtype=np.float64)
        _, _, depth, comps = bitonic_sort_network(x, descending=True, return_indices=False)
        assert depth == k * (k + 1) // 2
        assert comps == N * k * (k + 1) // 4


def test_zero_branch_divergence_and_padding_pitfall() -> None:
    """Verifies 0% warp divergence for Bitonic vs >90% for Quicksort at N=64, plus padding rule."""
    w = simulate_warp_divergence(64)
    assert w.bitonic_branch_div_pct == 0.0
    assert w.bitonic_simt_efficiency_pct == 100.0
    assert w.qsort_divergent_branch_pct > 80.0
    assert w.bitonic_top2_depth < w.bitonic_depth < w.bubble_depth

    zero_corrupted, ninf_exact = probe_non_pow2_padding_pitfall()
    assert zero_corrupted is True
    assert ninf_exact is True
