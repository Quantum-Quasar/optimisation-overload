"""Unit and numerical-parity tests for `fp8-fp4-attention-bwd-stability/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from attention_bwd import (  # noqa: E402
    compute_grad_metrics,
    fp4_attention_backward,
    fp64_exact_attention_backward,
    fp64_tiled_flash_backward,
    generate_attention_workload,
    lse_guard_attention_backward,
    naive_fp8_e4m3_backward,
    split_fp8_e4m3_e5m2_backward,
    unanchored_lse_attention_backward,
)
from fp_formats import (  # noqa: E402
    FP4_E2M1_LEVELS,
    FP8_E4M3_DYNAMIC_RANGE,
    FP8_E4M3_GRID,
    FP8_E5M2_DYNAMIC_RANGE,
    FP8_E5M2_GRID,
    quantize_bf16,
    quantize_block_microscale,
    quantize_fp4_e2m1,
    quantize_fp8_e4m3,
    quantize_fp8_e5m2,
    rademacher_wht_matrix,
)


def test_fp8_fp4_format_constants_and_roundtrip() -> None:
    """All finite FP8-E4M3FN, FP8-E5M2, and FP4-E2M1 codes round-trip with 0 mismatches."""
    assert FP8_E4M3_DYNAMIC_RANGE == pytest.approx(229376.0)
    assert FP8_E5M2_DYNAMIC_RANGE == pytest.approx(3758096384.0)
    assert FP8_E5M2_DYNAMIC_RANGE / FP8_E4M3_DYNAMIC_RANGE == pytest.approx(16384.0)

    for grid, qfn in [
        (FP8_E4M3_GRID, quantize_fp8_e4m3),
        (FP8_E5M2_GRID, quantize_fp8_e5m2),
        (FP4_E2M1_LEVELS, quantize_fp4_e2m1),
    ]:
        full = np.concatenate([-grid[1:][::-1], grid])
        assert np.array_equal(qfn(full, stochastic=False), full)


def test_wht_orthogonality_and_inner_product_invariance() -> None:
    """Rademacher-signed WHT is orthogonal to <1e-13 and preserves Q K^T inner products."""
    H = rademacher_wht_matrix(64, seed=7)
    assert np.max(np.abs(H.T @ H - np.eye(64))) < 1e-13

    rng = np.random.default_rng(11)
    Q = rng.standard_normal((16, 64))
    K = rng.standard_normal((32, 64))
    assert np.max(np.abs((Q @ H) @ (K @ H).T - (Q @ K.T))) < 1e-12


def test_bf16_stochastic_rounding_unbiasedness() -> None:
    """BF16 stochastic rounding is unbiased on sub-half-ULP updates where RTNE flushes to zero."""
    rng = np.random.default_rng(123)
    base = np.ones(20000, dtype=np.float64)
    delta = 0.0015  # strictly below 0.5 * ulp_bf16(1.0) = 2^-8 = 0.00390625
    rtne = quantize_bf16(base + delta, stochastic=False)
    sr = quantize_bf16(base + delta, stochastic=True, rng=rng)

    # RTNE completely swamps delta -> exact 1.0
    assert np.all(rtne == 1.0)
    # SR mean recovers 1.0 + delta within 3 Monte Carlo standard errors
    assert abs(float(np.mean(sr)) - (1.0 + delta)) < 1e-4


def test_fp64_tiled_flash_backward_matches_dense_exact() -> None:
    """FP64 block-tiled FlashAttention backward matches dense FP64 autograd to <1e-13."""
    Q, K, V, dO, beta = generate_attention_workload(n_q=64, n_kv=128, d=64, sink_sigma=12.0, seed=1)
    ref = fp64_exact_attention_backward(Q, K, V, dO, beta)
    tiled = fp64_tiled_flash_backward(Q, K, V, dO, beta, block_r=16, block_c=32)
    m = compute_grad_metrics(tiled, ref)
    assert m["dQ_rel_l2"] < 1e-13
    assert m["dK_rel_l2"] < 1e-13
    assert m["dV_rel_l2"] < 1e-13


def test_lse_guard_beats_naive_and_split_fp8_under_sink_long_context() -> None:
    """LSE-Guard-AttnBwd beats both Naive E4M3 and Split FP8 at L=4096 with ±12sigma sink."""
    Q, K, V, dO, beta = generate_attention_workload(n_q=16, n_kv=4096, d=64, sink_sigma=12.0, seed=21)
    ref = fp64_exact_attention_backward(Q, K, V, dO, beta)
    naive = naive_fp8_e4m3_backward(Q, K, V, dO, beta, block_r=16, block_c=512)
    split = split_fp8_e4m3_e5m2_backward(Q, K, V, dO, beta, block_r=16, block_c=512)
    guard = lse_guard_attention_backward(Q, K, V, dO, beta, block_r=16, block_c=512, seed=21)

    mn = compute_grad_metrics(naive, ref)
    ms = compute_grad_metrics(split, ref)
    mg = compute_grad_metrics(guard, ref)

    assert mn["p_uf"] > 0.95
    assert ms["p_uf"] > 0.30
    assert mg["p_uf"] < 0.01
    assert mg["mean_rel_l2"] < 0.08
    assert mg["mean_rel_l2"] < ms["mean_rel_l2"] * 0.40
    assert mg["dK_nonsink_rel_l2"] < mn["dK_nonsink_rel_l2"] * 0.25


def test_fp4_unrotated_dq_diverges_vs_wht_rotated_lse_guard() -> None:
    """Graveyard 2: Unrotated FP4-E2M1 dQ diverges under ±12sigma outliers; WHT+Guard stabilizes it."""
    Q, K, V, dO, beta = generate_attention_workload(n_q=32, n_kv=1024, d=64, sink_sigma=12.0, seed=404)
    ref = fp64_exact_attention_backward(Q, K, V, dO, beta)
    unrot = fp4_attention_backward(
        Q, K, V, dO, beta, use_wht_rotation=False, use_lse_guard=False, block_r=32, block_c=256, seed=404
    )
    rot = fp4_attention_backward(
        Q, K, V, dO, beta, use_wht_rotation=True, use_lse_guard=True, block_r=32, block_c=256, seed=404
    )
    mu = compute_grad_metrics(unrot, ref)
    mr = compute_grad_metrics(rot, ref)
    assert mu["dQ_rel_l2"] > 0.45
    assert mr["dQ_rel_l2"] < mu["dQ_rel_l2"] * 0.50


def test_unanchored_lse_overflow_at_high_temperature() -> None:
    """Graveyard 3: Un-anchored exp(S) overflows to NaN at high beta while LSE-Guard has 0 overflows."""
    Q, K, V, dO, base_beta = generate_attention_workload(
        n_q=16, n_kv=128, d=64, sink_sigma=4.0, n_sinks=1, outlier_channels=1, seed=41
    )
    high_beta = 2.0 * base_beta
    ref = fp64_exact_attention_backward(Q, K, V, dO, high_beta)
    unanch_e4m3 = unanchored_lse_attention_backward(Q, K, V, dO, high_beta, exp_dtype="e4m3")
    unanch_fp16 = unanchored_lse_attention_backward(Q, K, V, dO, high_beta, exp_dtype="fp16")
    guard = lse_guard_attention_backward(Q, K, V, dO, high_beta, block_r=16, block_c=128, seed=41)

    assert unanch_e4m3.overflow_count > 0 and unanch_e4m3.nan_count > 0
    assert unanch_fp16.overflow_count > 0 and unanch_fp16.nan_count > 0
    assert guard.overflow_count == 0 and guard.nan_count == 0
    assert compute_grad_metrics(guard, ref)["mean_rel_l2"] < 0.08


def test_block_microscale_handles_non_divisible_last_dim() -> None:
    """Block micro-scaling pads and unpads non-multiple-of-16 last dimensions cleanly."""
    rng = np.random.default_rng(99)
    x = rng.standard_normal((8, 25))
    deq, uf = quantize_block_microscale(x, elem_fmt="e5m2", scale_fmt="e5m2", block_size=16)
    assert deq.shape == x.shape
    assert uf == 0.0
    assert np.linalg.norm(deq - x) / np.linalg.norm(x) < 0.12
