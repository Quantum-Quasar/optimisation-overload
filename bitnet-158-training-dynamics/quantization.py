"""
BitNet b1.58 ternary quantization, hysteresis dead-zone flip damping,
exact multiplication-free add-only ternary matmul, base-3 5-trits-per-byte
packing (1.60 bits/weight = 10x BF16 compression), and BF16 simulation.

All operations are deterministic FP64 / INT32.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def simulate_bf16(x: np.ndarray) -> np.ndarray:
    """
    Round FP32/FP64 array to IEEE-like BF16 precision (1 sign, 8 exp, 7 mantissa bits)
    by truncating/rounding the lower 16 bits of the FP32 representation.
    """
    f32 = np.asarray(x, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even on lower 16 bits
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u32_rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return u32_rounded.view(np.float32).astype(np.float64)


def absmean_quantize_ternary(
    w: np.ndarray,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, float]:
    """
    Standard BitNet b1.58 AbsMean ternary quantization:
        gamma = mean(|W|) + eps
        Q = clip(round(W / gamma), -1, +1) in {-1, 0, +1}
    Returns (Q as int8 array, gamma as float).
    """
    gamma = float(np.mean(np.abs(w))) + eps
    q = np.clip(np.round(w / gamma), -1.0, 1.0).astype(np.int8)
    return q, gamma


def raw_quantize_ternary_no_absmean(w: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Ablation baseline: ternary quantization WITHOUT AbsMean scaling
    (fixed unit threshold +/-0.5, gamma = 1.0).
    """
    q = np.clip(np.round(w), -1.0, 1.0).astype(np.int8)
    return q, 1.0


def hysteresis_absmean_quantize_ternary(
    w: np.ndarray,
    prev_q: Optional[np.ndarray],
    margin: float,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, float]:
    """
    Novel `HystBit-158` hysteresis dead-zone ternary quantizer:
    Standard AbsMean scaling `gamma = mean(|W|) + eps`, with a symmetric
    hysteresis band `margin >= 0` around the +/-0.5 thresholds:
      - If prev_q == +1: stays +1 unless (W / gamma) < 0.5 - margin
      - If prev_q == -1: stays -1 unless (W / gamma) > -0.5 + margin
      - If prev_q ==  0: stays  0 unless |W / gamma| > 0.5 + margin
    When `prev_q is None` or `margin <= 0.0`, reduces identically to `absmean_quantize_ternary`.
    """
    gamma = float(np.mean(np.abs(w))) + eps
    w_norm = w / gamma
    if prev_q is None or margin <= 0.0:
        q = np.clip(np.round(w_norm), -1.0, 1.0).astype(np.int8)
        return q, gamma

    q = prev_q.copy()
    # Transitions out of +1
    from_pos = prev_q == 1
    q[from_pos & (w_norm < (0.5 - margin))] = 0
    q[from_pos & (w_norm < (-0.5 - margin))] = -1

    # Transitions out of -1
    from_neg = prev_q == -1
    q[from_neg & (w_norm > (-0.5 + margin))] = 0
    q[from_neg & (w_norm > (0.5 + margin))] = 1

    # Transitions out of 0
    from_zero = prev_q == 0
    q[from_zero & (w_norm > (0.5 + margin))] = 1
    q[from_zero & (w_norm < (-0.5 - margin))] = -1

    return q, gamma


def absmax_quantize_int8_activations(
    x: np.ndarray,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-token (per-row) AbsMax symmetric 8-bit activation quantization:
        beta_i = max_j |X_{ij}| + eps
        Q8(X)_{ij} = clip(round(127 * X_{ij} / beta_i), -127, 127)
    """
    beta = np.max(np.abs(x), axis=-1, keepdims=True) + eps
    x_q = np.clip(np.round(127.0 * x / beta), -127.0, 127.0).astype(np.int32)
    return x_q, beta


def ternary_matmul_add_only(
    x: np.ndarray,
    q: np.ndarray,
    gamma: float = 1.0,
) -> np.ndarray:
    """
    Exact multiplication-free ternary matrix multiplication: Y = (X @ Q^T) * gamma
    where X has shape (B, K) and Q has shape (N, K) with entries in {-1, 0, +1}.

    Inner loop uses ZERO multiplications: only addition for Q == +1, subtraction
    for Q == -1, and skipping for Q == 0. Post-multiplies once by scalar `gamma`.
    """
    B, K = x.shape
    N, K2 = q.shape
    if K != K2:
        raise ValueError(f"Dimension mismatch: x.shape={x.shape}, q.shape={q.shape}")

    out = np.zeros((B, N), dtype=np.float64)
    for j in range(N):
        pos_idx = np.flatnonzero(q[j] == 1)
        neg_idx = np.flatnonzero(q[j] == -1)
        acc = np.zeros(B, dtype=np.float64)
        if pos_idx.size > 0:
            acc += np.sum(x[:, pos_idx], axis=1)
        if neg_idx.size > 0:
            acc -= np.sum(x[:, neg_idx], axis=1)
        out[:, j] = acc
    if gamma != 1.0:
        out = out * gamma
    return out


def ternary_matmul_int8_add_only(
    x_int8: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """
    Exact integer multiplication-free ternary matmul: Y_int32 = X_int8 @ Q^T.
    Zero multiplications anywhere; exact 0-mismatch integer arithmetic.
    """
    B, K = x_int8.shape
    N, K2 = q.shape
    if K != K2:
        raise ValueError(f"Dimension mismatch: x.shape={x_int8.shape}, q.shape={q.shape}")

    x32 = np.asarray(x_int8, dtype=np.int32)
    out = np.zeros((B, N), dtype=np.int32)
    for j in range(N):
        pos_idx = np.flatnonzero(q[j] == 1)
        neg_idx = np.flatnonzero(q[j] == -1)
        acc = np.zeros(B, dtype=np.int32)
        if pos_idx.size > 0:
            acc += np.sum(x32[:, pos_idx], axis=1, dtype=np.int32)
        if neg_idx.size > 0:
            acc -= np.sum(x32[:, neg_idx], axis=1, dtype=np.int32)
        out[:, j] = acc
    return out


def pack_ternary_5_per_byte(q: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """
    Losslessly pack ternary weights {-1, 0, +1} at 5 trits per byte (3^5 = 243 <= 256):
      1.60 bits/weight = exact 10.0x memory compression vs BF16 (16 bits/weight).
    Returns (packed uint8 1D array, original shape).
    """
    orig_shape = q.shape
    flat = np.asarray(q, dtype=np.int8).ravel()
    if not np.all((flat >= -1) & (flat <= 1)):
        raise ValueError("Input must contain only ternary values in {-1, 0, +1}")
    n = flat.size
    pad = (5 - (n % 5)) % 5
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int8)])
    shifted = (flat.astype(np.uint16) + 1).reshape(-1, 5)
    powers = np.array([1, 3, 9, 27, 81], dtype=np.uint16)
    packed = np.sum(shifted * powers, axis=1).astype(np.uint8)
    return packed, orig_shape


def unpack_ternary_5_per_byte(packed: np.ndarray, orig_shape: Tuple[int, ...]) -> np.ndarray:
    """Losslessly unpack 5-trits-per-byte uint8 array back to int8 {-1, 0, +1}."""
    n_total = int(np.prod(orig_shape))
    vals = packed.astype(np.uint16)
    digits = np.empty((vals.size, 5), dtype=np.int8)
    rem = vals.copy()
    for i in range(5):
        digits[:, i] = (rem % 3).astype(np.int8) - 1
        rem //= 3
    return digits.ravel()[:n_total].reshape(orig_shape)
