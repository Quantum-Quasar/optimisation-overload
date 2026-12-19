"""Bit-exact IEEE/OCP FP8 (E4M3FN, E5M2), FP4 (E2M1), and BF16 quantizers + WHT rotation.

Provides deterministic vectorized NumPy implementations of:
  - FP8-E4M3FN (max=448, min_normal=2^-6, min_subnormal=2^-9, 3 mantissa bits)
  - FP8-E5M2   (max=57344, min_normal=2^-14, min_subnormal=2^-16, 2 mantissa bits)
  - FP4-E2M1   (max=6.0, min_normal=1.0, min_subnormal=0.5, 1 mantissa bit)
  - BF16       (7 mantissa bits, RTNE and unbiased Stochastic Rounding)
  - Block micro-scaling (B=16 / B=32) with E4M3 or E5M2 scales
  - Orthogonal Rademacher-signed Walsh-Hadamard Transform (WHT) for outlier spreading
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Format constants (exact IEEE/OCP FP8 & FP4 specifications)
# ---------------------------------------------------------------------------
FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN_NORMAL = 2.0 ** (-6)      # 0.015625
FP8_E4M3_MIN_SUBNORMAL = 2.0 ** (-9)   # 0.001953125
FP8_E4M3_DYNAMIC_RANGE = FP8_E4M3_MAX / FP8_E4M3_MIN_SUBNORMAL  # 229,376

FP8_E5M2_MAX = 57344.0
FP8_E5M2_MIN_NORMAL = 2.0 ** (-14)     # 6.103515625e-5
FP8_E5M2_MIN_SUBNORMAL = 2.0 ** (-16)  # 1.52587890625e-5
FP8_E5M2_DYNAMIC_RANGE = FP8_E5M2_MAX / FP8_E5M2_MIN_SUBNORMAL  # 3,758,096,384

FP4_E2M1_MAX = 6.0
FP4_E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def _build_fp8_grid(exp_bits: int, mant_bits: int, bias: int, has_inf: bool) -> np.ndarray:
    """Build exact sorted non-negative finite representable grid for an FP8 format."""
    vals = []
    max_exp_code = (1 << exp_bits) - 1
    mant_count = 1 << mant_bits
    for e in range(max_exp_code + 1):
        for m in range(mant_count):
            if has_inf:
                # E5M2: e == 31 is Inf/NaN
                if e == max_exp_code:
                    continue
            else:
                # E4M3FN: e == 15, m == 7 is NaN (no Inf)
                if e == max_exp_code and m == mant_count - 1:
                    continue
            if e == 0:
                val = (m / float(mant_count)) * (2.0 ** (1 - bias))
            else:
                val = (1.0 + m / float(mant_count)) * (2.0 ** (e - bias))
            vals.append(val)
    return np.array(sorted(vals), dtype=np.float64)


FP8_E4M3_GRID = _build_fp8_grid(exp_bits=4, mant_bits=3, bias=7, has_inf=False)
FP8_E5M2_GRID = _build_fp8_grid(exp_bits=5, mant_bits=2, bias=15, has_inf=True)


def _quantize_to_grid(
    x: np.ndarray,
    grid: np.ndarray,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Quantize real array `x` to symmetric grid `±grid` using RTNE or unbiased SR."""
    arr = np.asarray(x, dtype=np.float64)
    sign = np.sign(arr)
    ax = np.abs(arr)
    max_val = grid[-1]
    clipped = np.minimum(ax, max_val)

    # Find upper bracket index: grid[hi - 1] <= clipped <= grid[hi]
    hi = np.searchsorted(grid, clipped, side="left")
    hi = np.clip(hi, 1, len(grid) - 1)
    lo = hi - 1

    v_lo = grid[lo]
    v_hi = grid[hi]

    if stochastic:
        if rng is None:
            rng = np.random.default_rng(0)
        denom = np.maximum(v_hi - v_lo, 1e-300)
        prob_hi = np.clip((clipped - v_lo) / denom, 0.0, 1.0)
        u = rng.random(size=clipped.shape)
        chosen = np.where(u < prob_hi, v_hi, v_lo)
    else:
        # Round-to-nearest-even (tie breaks to even grid index)
        dist_lo = clipped - v_lo
        dist_hi = v_hi - clipped
        choose_hi = (dist_hi < dist_lo) | ((dist_hi == dist_lo) & ((hi & 1) == 0))
        chosen = np.where(choose_hi, v_hi, v_lo)

    out = sign * chosen
    # Preserve exact 0.0 sign cleanly
    out = np.where(chosen == 0.0, 0.0, out)
    return out


def quantize_fp8_e4m3(
    x: np.ndarray,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Bit-exact FP8-E4M3FN quantization (saturating at ±448.0)."""
    return _quantize_to_grid(x, FP8_E4M3_GRID, stochastic=stochastic, rng=rng)


def quantize_fp8_e5m2(
    x: np.ndarray,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Bit-exact FP8-E5M2 quantization (saturating at ±57344.0)."""
    return _quantize_to_grid(x, FP8_E5M2_GRID, stochastic=stochastic, rng=rng)


def quantize_fp4_e2m1(
    x: np.ndarray,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Bit-exact FP4-E2M1 quantization (saturating at ±6.0)."""
    return _quantize_to_grid(x, FP4_E2M1_LEVELS, stochastic=stochastic, rng=rng)


def quantize_bf16(
    x: np.ndarray,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Bit-exact BF16 quantization (IEEE 754 float32 truncated/rounded to 7 mantissa bits)."""
    f32 = np.asarray(x, dtype=np.float32)
    bits = f32.view(np.uint32)

    if stochastic:
        if rng is None:
            rng = np.random.default_rng(0)
        # Add 16-bit uniform random noise to lower 16 bits of float32
        noise = rng.integers(0, 1 << 16, size=bits.shape, dtype=np.uint32)
        # Avoid corrupting NaN/Inf (exponent == 0xFF)
        is_finite = ((bits & np.uint32(0x7F800000)) != np.uint32(0x7F800000))
        rounded = np.where(is_finite, (bits + noise) & np.uint32(0xFFFF0000), bits)
    else:
        # Standard IEEE RTNE to BF16
        is_finite = ((bits & np.uint32(0x7F800000)) != np.uint32(0x7F800000))
        lsb = (bits >> np.uint32(16)) & np.uint32(1)
        rounding_bias = np.uint32(0x7FFF) + lsb
        rounded = np.where(is_finite, (bits + rounding_bias) & np.uint32(0xFFFF0000), bits)

    return rounded.view(np.float32).astype(np.float64)


def quantize_per_tensor_fp8(
    x: np.ndarray,
    fmt: str = "e4m3",
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, float]:
    """Per-tensor amax-scaled FP8 quantization (returns dequantized array and scale)."""
    arr = np.asarray(x, dtype=np.float64)
    amax = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if amax == 0.0:
        return np.zeros_like(arr), 1.0

    if fmt == "e4m3":
        fmax = FP8_E4M3_MAX
        scale = amax / fmax
        q = quantize_fp8_e4m3(arr / scale, stochastic=stochastic, rng=rng)
    elif fmt == "e5m2":
        fmax = FP8_E5M2_MAX
        scale = amax / fmax
        q = quantize_fp8_e5m2(arr / scale, stochastic=stochastic, rng=rng)
    else:
        raise ValueError(f"Unknown FP8 format: {fmt}")

    return q * scale, scale


def quantize_block_microscale(
    x: np.ndarray,
    elem_fmt: str = "e5m2",
    scale_fmt: str = "e5m2",
    block_size: int = 16,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, float]:
    """Block-wise micro-scaled quantization along the last dimension.

    Returns (dequantized_array, underflow_fraction_of_nonzero_inputs).
    Uses a two-level scale: FP32 tensor global scale + FP8 (E4M3 or E5M2) block scale.
    """
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    last_dim = orig_shape[-1]
    pad = (block_size - (last_dim % block_size)) % block_size
    if pad > 0:
        padded = np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(0, pad)], mode="constant")
    else:
        padded = arr

    blocks = padded.reshape(-1, block_size)
    block_amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    global_amax = float(np.max(block_amax)) if block_amax.size > 0 else 0.0
    if global_amax == 0.0:
        return np.zeros_like(arr), 0.0

    if elem_fmt == "e4m3":
        elem_max = FP8_E4M3_MAX
        q_elem_fn = quantize_fp8_e4m3
    elif elem_fmt == "e5m2":
        elem_max = FP8_E5M2_MAX
        q_elem_fn = quantize_fp8_e5m2
    elif elem_fmt == "fp4":
        elem_max = FP4_E2M1_MAX
        q_elem_fn = quantize_fp4_e2m1
    else:
        raise ValueError(f"Unknown elem_fmt: {elem_fmt}")

    if scale_fmt == "e4m3":
        scale_max = FP8_E4M3_MAX
        q_scale_fn = quantize_fp8_e4m3
    elif scale_fmt == "e5m2":
        scale_max = FP8_E5M2_MAX
        q_scale_fn = quantize_fp8_e5m2
    elif scale_fmt == "fp32":
        scale_max = 1.0
        q_scale_fn = None
    else:
        raise ValueError(f"Unknown scale_fmt: {scale_fmt}")

    # Desired local scale per block: s_b = block_amax / elem_max
    desired_scale = block_amax / elem_max
    if q_scale_fn is not None:
        global_scale = (global_amax / elem_max) / scale_max
        if global_scale == 0.0:
            return np.zeros_like(arr), 0.0
        norm_local_scale = desired_scale / global_scale
        q_local_scale = q_scale_fn(norm_local_scale, stochastic=False)
        eff_scale = q_local_scale * global_scale
    else:
        eff_scale = desired_scale

    safe_scale = np.where(eff_scale > 0.0, eff_scale, 1.0)
    scaled_blocks = np.where(eff_scale > 0.0, blocks / safe_scale, 0.0)
    q_blocks = q_elem_fn(scaled_blocks, stochastic=stochastic, rng=rng)
    deq_blocks = q_blocks * eff_scale

    deq_padded = deq_blocks.reshape(padded.shape)
    if pad > 0:
        deq = deq_padded[..., :last_dim]
    else:
        deq = deq_padded

    nz_mask = np.abs(arr) > 0.0
    nz_count = int(np.sum(nz_mask))
    if nz_count == 0:
        uf_rate = 0.0
    else:
        uf_rate = float(np.sum(nz_mask & (deq == 0.0)) / nz_count)

    return deq, uf_rate


def hadamard_matrix(n: int) -> np.ndarray:
    """Normalized orthogonal Walsh-Hadamard matrix H of size n x n (n power of 2)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"n must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def rademacher_wht_matrix(n: int, seed: int = 42) -> np.ndarray:
    """Orthogonal Rademacher-signed WHT matrix Q = diag(s) @ H (Q^T Q = I)."""
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=n)
    return hadamard_matrix(n) * signs[:, None]
