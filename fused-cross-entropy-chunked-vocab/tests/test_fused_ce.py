"""Unit and numerical-parity tests for `fused-cross-entropy-chunked-vocab`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    CEShape,
    double_buffered_splitk_ce_fp64,
    model_hardware_metrics,
    online_chunked_fused_ce_fp64,
    reference_full_ce_fp64,
    verify_numerical_parity,
)


def test_exact_fp64_parity_and_outlier_stability():
    parity = verify_numerical_parity(seed=123)
    assert parity["a1_loss_err"] < 1e-13
    assert parity["a1_dH_err"] < 1e-13
    assert parity["a1_dW_err"] < 1e-13
    assert parity["a2_loss_err"] < 1e-13
    assert parity["a2_dH_err"] < 1e-13
    assert parity["a2_dW_err"] < 1e-13


def test_non_divisible_chunk_shapes():
    rng = np.random.default_rng(7)
    H = rng.standard_normal((53, 19))
    W = rng.standard_normal((137, 19)) * 0.2
    y = rng.integers(0, 137, size=53)
    l_ref, dH_ref, dW_ref = reference_full_ce_fp64(H, W, y)
    l_a1, dH_a1, dW_a1 = online_chunked_fused_ce_fp64(H, W, y, chunk_t=16, chunk_v=32)
    l_a2, dH_a2, dW_a2 = double_buffered_splitk_ce_fp64(H, W, y, chunk_t=16, chunk_v=32, split_k_groups=3)
    assert abs(l_a1 - l_ref) < 1e-13
    assert np.max(np.abs(dH_a1 - dH_ref)) < 1e-13
    assert np.max(np.abs(dW_a1 - dW_ref)) < 1e-13
    assert abs(l_a2 - l_ref) < 1e-13
    assert np.max(np.abs(dW_a2 - dW_ref)) < 1e-13


def test_gradient_conservation_zero_row_sum():
    rng = np.random.default_rng(99)
    H = rng.standard_normal((16, 8))
    W = np.ones((32, 8))  # constant columns -> dW summed over vocab must be 0
    y = rng.integers(0, 32, size=16)
    _, _, dW = online_chunked_fused_ce_fp64(H, W, y, chunk_t=8, chunk_v=8)
    assert np.max(np.abs(np.sum(dW, axis=0))) < 1e-13


def test_bf16_dead_end_drift_falsified():
    parity = verify_numerical_parity(seed=42)
    assert parity["d2_bf16_loss_err"] > 1e-4


def test_256k_vocab_eliminates_hbm_oom():
    shape = CEShape("Test-256K-N32K", 32768, 4096, 262144)
    m = model_hardware_metrics(shape)
    assert m["d1"].oom_80gb is True
    assert m["alg1"].oom_80gb is False
    assert m["alg2"].oom_80gb is False
    assert m["d1"].peak_logit_hbm_bytes // m["alg1"].peak_logit_hbm_bytes >= 2000


def test_atomic_dw_dead_end_slower_than_splitk():
    shape = CEShape("Test-512K-N32K", 32768, 5120, 524288)
    m = model_hardware_metrics(shape)
    assert m["d3"].fwd_bwd_time_ms > 1.10 * m["alg2"].fwd_bwd_time_ms
    assert m["alg2"].total_hbm_bytes < m["d3"].total_hbm_bytes
