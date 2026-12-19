"""Pytest test suite for Liger-Kernel Fused Linear Cross-Entropy (FLCE) extraction."""

from __future__ import annotations

import numpy as np

import sim


def test_fp64_exact_parity_with_bias_ignore_and_smoothing() -> None:
    """Chunked FLCE must match materialized CE loss, dX, dW, db to <1e-12 in FP64."""
    p = sim.run_fp64_parity_check(bt=256, h=64, v=2048, label_smoothing=0.1, seed=42)
    assert p.loss_abs_err < 1e-12
    assert p.dx_max_abs_err < 1e-12
    assert p.dw_max_abs_err < 1e-12
    assert p.db_max_abs_err < 1e-12


def test_fp64_parity_non_divisible_chunk_sizes() -> None:
    """Chunked FLCE must handle arbitrary non-divisible BT and tail chunks with <1e-12 error."""
    rng = np.random.default_rng(123)
    X = rng.standard_normal((137, 48)).astype(np.float64)
    W = rng.standard_normal((513, 48)).astype(np.float64) * 0.2
    y = rng.integers(0, 513, size=(137,), dtype=np.int64)
    y[0] = -100
    y[-1] = -100

    loss_ref, dX_ref, dW_ref, _ = sim.materialized_linear_ce_fp64(X, W, y, bias=None, label_smoothing=0.0)
    for c in (7, 16, 33, 137):
        loss_f, dX_f, dW_f, _, _ = sim.liger_chunked_flce_fp64(X, W, y, bias=None, label_smoothing=0.0, chunk_size=c)
        assert abs(loss_f - loss_ref) < 1e-12
        assert float(np.max(np.abs(dX_f - dX_ref))) < 1e-12
        assert float(np.max(np.abs(dW_f - dW_ref))) < 1e-12


def test_liger_chunk_sizing_formula_matches_oss() -> None:
    """Verify Liger-Kernel's exact inc_factor & next_power_of_2 chunk sizing across V = 32K..256K."""
    assert sim.liger_chunk_size(bt=16384, h=4096, v=32768) == (2048, 8)
    assert sim.liger_chunk_size(bt=16384, h=4096, v=65536) == (1024, 16)
    assert sim.liger_chunk_size(bt=16384, h=4096, v=131072) == (512, 32)
    assert sim.liger_chunk_size(bt=16384, h=4096, v=262144) == (256, 64)


def test_all_ignored_targets_returns_zero_loss_and_grads() -> None:
    """When all targets equal ignore_index, FLCE must cleanly return 0 loss and zero gradients."""
    rng = np.random.default_rng(7)
    X = rng.standard_normal((32, 16))
    W = rng.standard_normal((128, 16))
    y = np.full((32,), -100, dtype=np.int64)
    loss, dX, dW, _, _ = sim.liger_chunked_flce_fp64(X, W, y)
    assert loss == 0.0
    assert float(np.max(np.abs(dX))) == 0.0
    assert float(np.max(np.abs(dW))) == 0.0


def test_peak_memory_reduction_and_constant_transient_footprint() -> None:
    """Peak logit memory must stay constant (~0.268 GB) and achieve 16x-128x reduction across 32K-256K."""
    rows = sim.run_vocab_scaling_benchmark()
    expected_x = [16.0, 32.0, 64.0, 128.0]
    for r, ex in zip(rows, expected_x):
        assert r.peak_mem_reduction_x == ex
        assert abs(r.flce_peak_logit_gb - 0.268435456) < 1e-6


def test_graveyard_c1_microchunk_blowup_and_unshifted_lse_overflow() -> None:
    """Verify C=1 micro-chunking explodes HBM traffic (>70 TB at 256K) and unshifted LSE overflows FP32."""
    rows = sim.run_vocab_scaling_benchmark()
    assert rows[-1].c1_total_hbm_tb > 70.0
    assert sim.check_unshifted_lse_overflow_fp32(95.0) is True
    assert sim.check_unshifted_lse_overflow_fp32(10.0) is False


def test_large_magnitude_logits_stable_under_max_shift() -> None:
    """FLCE with max-shift LSE must match materialized reference with finite loss/grads even at logits ~500."""
    rng = np.random.default_rng(99)
    X = rng.standard_normal((64, 32)).astype(np.float64) * 20.0
    W = rng.standard_normal((256, 32)).astype(np.float64) * 5.0
    y = rng.integers(0, 256, size=(64,), dtype=np.int64)
    loss_ref, dX_ref, dW_ref, _ = sim.materialized_linear_ce_fp64(X, W, y)
    loss_f, dX_f, dW_f, _, _ = sim.liger_chunked_flce_fp64(X, W, y, chunk_size=16)
    assert np.isfinite(loss_f)
    assert abs(loss_f - loss_ref) < 1e-11
    assert float(np.max(np.abs(dX_f - dX_ref))) < 1e-11
    assert float(np.max(np.abs(dW_f - dW_ref))) < 1e-11
