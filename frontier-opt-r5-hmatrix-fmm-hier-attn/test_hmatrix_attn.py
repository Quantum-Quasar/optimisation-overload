"""Pytest test suite for Dyadic H-Matrix / FMM Multi-Scale Attention."""

from __future__ import annotations

import numpy as np

from sim import (
    build_attention_inputs,
    dense_attention_macs,
    exact_dense_attention,
    hmatrix_attention_forward,
    hmatrix_attention_macs,
    hodlr_block_count,
    run_graveyard_comparisons,
    run_near_field_exactness_check,
    run_rank_convergence_experiment,
    run_scaling_sweep,
)


def test_dyadic_partition_zero_overlap_full_coverage() -> None:
    """Every cell (i, j) in N x N is covered by exactly one dyadic block (zero overlap)."""
    n, b = 256, 32
    m = n // b
    levels = int(round(np.log2(m)))
    counts = np.zeros((n, n), dtype=np.int32)

    # Diagonal leaf blocks
    for blk in range(m):
        s, e = blk * b, (blk + 1) * b
        counts[s:e, s:e] += 1

    # Off-diagonal dyadic blocks across levels 1..L
    for level in range(1, levels + 1):
        half = b * (2 ** (level - 1))
        step = 2 * half
        for start in range(0, n, step):
            mid = start + half
            end = start + step
            counts[mid:end, start:mid] += 1
            counts[start:mid, mid:end] += 1

    assert np.all(counts == 1), "Dyadic partition must cover every (i, j) exactly once"


def test_hodlr_block_count_and_olog_bound() -> None:
    """Exact HODLR block count equals 3*(N/b) - 2 <= 3*(N/b)*log2(N/b)."""
    b = 32
    for levels in range(1, 9):
        n = b * (2**levels)
        m = n // b
        blocks = hodlr_block_count(n, b)
        assert blocks == 3 * m - 2
        assert blocks <= 3 * m * levels


def test_near_field_exactness() -> None:
    """Near-field diagonal blocks match dense O(N^2) kernel to machine precision (<1e-12)."""
    nf = run_near_field_exactness_check(n=512, b=32, seed=42)
    assert nf["near_field_full_max_abs_err"] < 1e-12
    assert nf["near_field_causal_max_abs_err"] < 1e-12


def test_exponential_rank_convergence_full_and_causal() -> None:
    """Far-field error decays strictly and rapidly as rank r increases from 2 to 24."""
    rows = run_rank_convergence_experiment(n=512, b=32, seed=42)
    for i in range(1, len(rows)):
        assert rows[i]["full_rel_l2_err"] < rows[i - 1]["full_rel_l2_err"]
        assert rows[i]["causal_rel_l2_err"] < rows[i - 1]["causal_rel_l2_err"]
    assert rows[-1]["full_rel_l2_err"] < 2e-4
    assert rows[-1]["causal_rel_l2_err"] < 2e-4


def test_flop_crossover_and_asymptotic_speedup() -> None:
    """H-matrix beats dense iff b + 2*r*L < N, and speedup grows monotonically with N."""
    b, r = 32, 16
    prev_speedup = 0.0
    for levels in range(3, 9):  # N = 256..8192
        n = b * (2**levels)
        assert b + 2 * r * levels < n
        d_macs = dense_attention_macs(n, d_v=64, causal=False)
        h_macs = hmatrix_attention_macs(n, b, r, d_v=64, causal=False)
        assert h_macs < d_macs
        speedup = d_macs / h_macs
        assert speedup > prev_speedup
        prev_speedup = speedup
    assert prev_speedup > 28.0

    # Crossover violation at N=256, b=32, L=3, r=40 -> 32 + 240 = 272 > 256
    assert hmatrix_attention_macs(256, 32, 40, d_v=64) > dense_attention_macs(256, d_v=64)


def test_causal_exact_half_macs() -> None:
    """Causal H-Matrix MACs are exactly half of full bidirectional H-Matrix MACs."""
    for n in (256, 1024, 8192):
        assert 2 * hmatrix_attention_macs(n, 32, 16, d_v=64, causal=True) == hmatrix_attention_macs(
            n, 32, 16, d_v=64, causal=False
        )


def test_hmatrix_dominates_rejected_baselines() -> None:
    """H-matrix beats sliding-window, global low-rank, and per-block norm by >500x."""
    gy = run_graveyard_comparisons(n=512, b=32, r=16, seed=42)
    assert gy["sliding_window_rel_l2_err"] > 1000.0 * gy["hmatrix_rel_l2_err"]
    assert gy["global_low_rank_rel_l2_err"] > 500.0 * gy["hmatrix_rel_l2_err"]
    assert gy["per_block_norm_bug_rel_l2_err"] > 5000.0 * gy["hmatrix_rel_l2_err"]


def test_deterministic_reproducibility() -> None:
    """Repeated H-matrix forward passes are bit-identical."""
    q, k, v, _ = build_attention_inputs(256, seed=7)
    y1, m1 = hmatrix_attention_forward(q, k, v, block_size=32, rank=12, causal=True)
    y2, m2 = hmatrix_attention_forward(q, k, v, block_size=32, rank=12, causal=True)
    assert np.array_equal(y1, y2)
    assert m1 == m2
