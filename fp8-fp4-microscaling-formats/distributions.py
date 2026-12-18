"""Deterministic synthetic LLM tensor distributions for quantization experiments.

Covers:
  - gaussian:          Standard N(0, 1)
  - laplace:           Unit-variance Laplace(0, 1/sqrt(2))
  - student_t_df3:     Heavy-tailed Student-t (nu=3), normalized to unit variance
  - llm_outlier_12s:   Channel-outlier LLM activation tensor (2% salient channels with +/-12 sigma spikes)
  - llm_weight:        Near-Gaussian LLM weight matrix with mild per-channel scale drift
  - bwd_grad_wide:     Wide-dynamic-range backward gradient tensor spanning ~7 orders of magnitude
"""

from __future__ import annotations

import numpy as np


def make_gaussian(shape: tuple[int, ...], seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape).astype(np.float64)


def make_laplace(shape: tuple[int, ...], seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.laplace(loc=0.0, scale=1.0 / np.sqrt(2.0), size=shape).astype(np.float64)


def make_student_t(shape: tuple[int, ...], df: float = 3.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_t(df=df, size=shape).astype(np.float64)
    # Theoretical variance of Student-t(df) is df / (df - 2) for df > 2
    if df > 2.0:
        x = x / np.sqrt(df / (df - 2.0))
    return x


def make_llm_channel_outlier(
    shape: tuple[int, int],
    outlier_frac: float = 0.02,
    outlier_sigma: float = 12.0,
    seed: int = 42,
) -> np.ndarray:
    """LLM activation tensor (M tokens x K channels) with persistent +/-12 sigma outlier channels."""
    rng = np.random.default_rng(seed)
    M, K = shape
    x = rng.standard_normal((M, K)).astype(np.float64)
    n_out = max(1, int(round(K * outlier_frac)))
    out_cols = rng.choice(K, size=n_out, replace=False)
    # Persistent high-magnitude channel spikes (both positive and negative, with token-level jitter)
    signs = rng.choice([-1.0, 1.0], size=(M, n_out))
    mag = outlier_sigma * (0.85 + 0.30 * rng.random((M, n_out)))
    x[:, out_cols] = signs * mag
    return x


def make_llm_weight(shape: tuple[int, int], seed: int = 123) -> np.ndarray:
    """LLM linear weight matrix (N out x K in) with mild per-row scale variation."""
    rng = np.random.default_rng(seed)
    N, K = shape
    row_scales = np.exp(rng.normal(0.0, 0.25, size=(N, 1)))
    return (rng.standard_normal((N, K)) * row_scales / np.sqrt(K)).astype(np.float64)


def make_wide_dynamic_range_gradient(
    shape: tuple[int, int],
    seed: int = 77,
) -> np.ndarray:
    """Wide-dynamic-range backward gradient tensor mimicking deep Transformer dY.

    Combines:
      - Log-normal per-token gradient magnitude spread across ~6-7 orders of magnitude
        (from ~1e-6 up to ~1e1), plus rare outlier gradient spikes (1% tokens at 10x).
      - Represents real mixed-precision training gradients where E4M3 per-tensor scaling
        flushes small gradients to zero while E5M2 or per-block scaling preserves them.
    """
    rng = np.random.default_rng(seed)
    M, K = shape
    # Per-row log10 scale uniformly spanning [-5.5, -0.5] + 1% spike rows at +1.0
    log10_scales = rng.uniform(-5.5, -0.5, size=(M, 1))
    n_spike = max(1, int(round(M * 0.01)))
    spike_rows = rng.choice(M, size=n_spike, replace=False)
    log10_scales[spike_rows] = 1.0
    scales = 10.0 ** log10_scales
    return (rng.standard_normal((M, K)) * scales).astype(np.float64)
