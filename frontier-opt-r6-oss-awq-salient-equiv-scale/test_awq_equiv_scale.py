"""Pytest suite for `frontier-opt-r6-oss-awq-salient-equiv-scale`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    compute_awq_scales,
    quantize_int4_groupwise_rtn,
    rmsnorm,
    run_benchmarks,
    search_awq_optimal_scales,
)


def test_exact_pre_quant_diagonal_scaling_invariance() -> None:
    """(X diag(s)^{-1}) (diag(s) W) must equal X W to <1e-12 for any positive s."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((64, 256))
    W = rng.standard_normal((256, 128))
    s = rng.uniform(0.2, 5.0, size=256)

    Y_ref = X @ W
    Y_scaled = (X / s[None, :]) @ (W * s[:, None])
    assert np.max(np.abs(Y_ref - Y_scaled)) < 1e-12


def test_zero_overhead_rmsnorm_absorption_invariance() -> None:
    """Absorbing s^{-1} into RMSNorm gain gamma' = gamma / s must preserve output to <1e-12."""
    rng = np.random.default_rng(2)
    H = rng.standard_normal((64, 256))
    gamma = rng.uniform(0.5, 10.0, size=256)
    W = rng.standard_normal((256, 128))
    s = rng.uniform(0.3, 4.0, size=256)

    Y_ref = rmsnorm(H, gamma) @ W
    Y_fused = rmsnorm(H, gamma / s) @ (W * s[:, None])
    assert np.max(np.abs(Y_ref - Y_fused)) < 1e-12


def test_quantized_rmsnorm_fusion_matches_explicit_unscale() -> None:
    """Fused RMSNorm(H, gamma/s) @ Q(diag(s) W) must match X @ (Q(diag(s) W) / s) to <1e-12."""
    rng = np.random.default_rng(3)
    H = rng.standard_normal((64, 256))
    gamma = rng.uniform(0.8, 1.2, size=256)
    gamma[:3] *= 20.0
    W = rng.standard_normal((256, 128)) / np.sqrt(256)
    X = rmsnorm(H, gamma)
    s = compute_awq_scales(X, alpha=0.35)

    W_q = quantize_int4_groupwise_rtn(W * s[:, None], group_size=128)
    Y_explicit = X @ (W_q / s[:, None])
    Y_fused = rmsnorm(H, gamma / s) @ W_q
    assert np.max(np.abs(Y_explicit - Y_fused)) < 1e-12


def test_awq_grid_search_strictly_dominates_naive_rtn() -> None:
    """Grid-searched AWQ must achieve >=3x MSE reduction over naive INT4 RTN on outlier activations."""
    res = run_benchmarks(seed=42, batch_tokens=256, d_in=512, d_out=512, group_size=128)
    assert res["awq_optimal"]["mse_reduction_x"] >= 3.0
    assert res["awq_optimal"]["sqnr_gain_db"] >= 4.5
    assert res["awq_optimal"]["mse"] < res["weight_only_scaling"]["mse"]


def test_overscaling_alpha2_degrades_mse() -> None:
    """Over-scaling (alpha=2.0) must inflate group scales and degrade MSE well past naive RTN."""
    res = run_benchmarks(seed=42, batch_tokens=256, d_in=512, d_out=512, group_size=128)
    assert res["overscaled_alpha2"]["mse"] > res["naive_rtn_int4"]["mse"] * 5.0


def test_awq_grid_search_never_worse_than_rtn_even_without_outliers() -> None:
    """On isotropic activations with no salient outliers, AWQ grid search (including alpha=0) <= RTN."""
    rng = np.random.default_rng(7)
    X = rng.standard_normal((64, 256))
    W = rng.standard_normal((256, 128)) / np.sqrt(256)
    Y_ref = X @ W
    mse_rtn = float(np.mean((Y_ref - X @ quantize_int4_groupwise_rtn(W, group_size=128)) ** 2))
    _, _, _, mse_awq = search_awq_optimal_scales(X, W, group_size=128, n_grid=20)
    assert mse_awq <= mse_rtn + 1e-12


def test_int4_groupwise_quantizer_has_at_most_15_symmetric_levels_per_group() -> None:
    """Symmetric signed INT4 [-7, 7] produces at most 15 distinct quantized values per group."""
    rng = np.random.default_rng(9)
    W = rng.standard_normal((256, 16))
    W_q = quantize_int4_groupwise_rtn(W, group_size=128)
    for g in range(2):
        for col in range(16):
            unique_vals = np.unique(W_q[g * 128 : (g + 1) * 128, col])
            assert len(unique_vals) <= 15
