"""Rotary Position Embedding (RoPE) utilities for exact attention parity tests."""

from __future__ import annotations

import numpy as np


def build_rope_cache(
    max_seq_len: int,
    dim: int,
    base: float = 10000.0,
    dtype: np.dtype = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute (cos, sin) tables of shape (max_seq_len, dim // 2)."""
    if dim % 2 != 0:
        raise ValueError(f"RoPE dim must be even, got {dim}")
    half = dim // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) / half))
    positions = np.arange(max_seq_len, dtype=np.float64)
    freqs = np.outer(positions, inv_freq)  # (max_seq_len, half)
    return np.cos(freqs).astype(dtype), np.sin(freqs).astype(dtype)


def apply_rope(
    x: np.ndarray,
    positions: np.ndarray,
    cos_cache: np.ndarray,
    sin_cache: np.ndarray,
) -> np.ndarray:
    """Apply rotary position embedding along the last axis of x.

    Supports shapes:
      - (seq, dim) with positions (seq,)
      - (seq, heads, dim) with positions (seq,)
      - (batch, seq, heads, dim) with positions (seq,)
    """
    cos = cos_cache[positions]  # (seq, half)
    sin = sin_cache[positions]  # (seq, half)

    if x.ndim == 2:
        pass
    elif x.ndim == 3:
        cos = cos[:, None, :]
        sin = sin[:, None, :]
    elif x.ndim == 4:
        cos = cos[None, :, None, :]
        sin = sin[None, :, None, :]
    else:
        raise ValueError(f"Unsupported x.ndim={x.ndim} for apply_rope")

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


def stable_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
