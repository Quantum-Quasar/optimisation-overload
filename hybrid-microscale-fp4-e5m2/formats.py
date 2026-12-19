"""Bit-exact IEEE/OCP low-precision format encoders/decoders and stochastic rounding.

Formats supported:
  - BF16 (1-8-7, bias=127) RTNE reference
  - FP4 E2M1 (1-2-1, bias=1, max=6.0, min_norm=1.0, min_sub=0.5) RTNE & Stochastic Rounding (SR)
  - FP8 E4M3FN (1-4-3, bias=7, max=448.0, min_norm=2^-6, min_sub=2^-9, no Inf)
  - FP8 E5M2 (1-5-2, bias=15, max=57344.0, min_norm=2^-14, min_sub=2^-16)
  - E8M0 (0-8-0, bias=127, power-of-two microscaling exponent 2^-127 .. 2^127)
"""

from __future__ import annotations

import numpy as np

# Exact representable non-negative magnitudes for FP4 E2M1 (8 levels, 16 signed codes)
FP4_E2M1_POS_GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
FP4_E2M1_MAX = 6.0

# Dynamic range constants
FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN_NORM = 2.0 ** -6   # 0.015625
FP8_E4M3_MIN_SUB = 2.0 ** -9    # 0.001953125
FP8_E4M3_DYN_RANGE = FP8_E4M3_MAX / FP8_E4M3_MIN_SUB  # 229,376 (5.3605 decades)

FP8_E5M2_MAX = 57344.0
FP8_E5M2_MIN_NORM = 2.0 ** -14  # 6.103515625e-5
FP8_E5M2_MIN_SUB = 2.0 ** -16   # 1.52587890625e-5
FP8_E5M2_DYN_RANGE = FP8_E5M2_MAX / FP8_E5M2_MIN_SUB  # 3,758,096,384 (9.5750 decades)


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    """Round float64/float32 array to IEEE BFloat16 (RTNE) and return float64."""
    x32 = np.asarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    # Round-to-nearest-even on lower 16 bits
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaNs by only rounding finite values
    is_nan = np.isnan(x32)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), (u32 + rounding_bias) & np.uint32(0xFFFF0000))
    return rounded.view(np.float32).astype(np.float64)


def build_fp8_e4m3_table() -> np.ndarray:
    """Return exact sorted array of all 127 non-negative finite FP8-E4M3FN values."""
    vals = []
    # 7-bit unsigned magnitude codes 0..126 (code 127 = 0b1111111 is NaN in E4M3FN)
    for code in range(127):
        exp = (code >> 3) & 0xF
        man = code & 0x7
        if exp == 0:
            v = (man / 8.0) * (2.0 ** -6)
        else:
            v = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    return np.array(vals, dtype=np.float64)


def build_fp8_e5m2_table() -> np.ndarray:
    """Return exact sorted array of all 124 non-negative finite FP8-E5M2 values."""
    vals = []
    # 7-bit unsigned magnitude codes 0..123 (exp=31 codes 124..127 are Inf/NaN)
    for code in range(124):
        exp = (code >> 2) & 0x1F
        man = code & 0x3
        if exp == 0:
            v = (man / 4.0) * (2.0 ** -14)
        else:
            v = (1.0 + man / 4.0) * (2.0 ** (exp - 15))
        vals.append(v)
    return np.array(vals, dtype=np.float64)


FP8_E4M3_POS_GRID = build_fp8_e4m3_table()
FP8_E5M2_POS_GRID = build_fp8_e5m2_table()


def _quantize_to_pos_grid_rtne(abs_x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Exact RTNE quantization of non-negative values onto a sorted finite grid."""
    clipped = np.clip(abs_x, 0.0, grid[-1])
    idx = np.searchsorted(grid, clipped, side="right")
    idx_hi = np.minimum(idx, len(grid) - 1)
    idx_lo = np.maximum(idx_hi - 1, 0)

    lo = grid[idx_lo]
    hi = grid[idx_hi]
    d_lo = clipped - lo
    d_hi = hi - clipped

    # Ties to even index (matches IEEE/OCP LSB-even rule on monotonic grids)
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    return np.where(choose_hi, hi, lo)


def _quantize_to_pos_grid_sr(
    abs_x: np.ndarray, grid: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Exact unbiased stochastic rounding onto a sorted non-negative finite grid.

    For x in [lo, hi], rounds to hi with probability (x - lo) / (hi - lo),
    else lo. Guarantees E[SR(x)] == x for all x in [0, grid[-1]].
    """
    clipped = np.clip(abs_x, 0.0, grid[-1])
    idx = np.searchsorted(grid, clipped, side="right")
    idx_hi = np.minimum(idx, len(grid) - 1)
    idx_lo = np.maximum(idx_hi - 1, 0)

    lo = grid[idx_lo]
    hi = grid[idx_hi]
    span = hi - lo
    prob_hi = np.where(span > 0.0, (clipped - lo) / np.where(span > 0.0, span, 1.0), 0.0)
    u = rng.random(size=clipped.shape)
    return np.where(u < prob_hi, hi, lo)


def quantize_fp4_e2m1(
    x: np.ndarray,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Quantize array to FP4 E2M1 (RTNE or unbiased Stochastic Rounding)."""
    x64 = np.asarray(x, dtype=np.float64)
    sign = np.where(x64 < 0.0, -1.0, 1.0)
    abs_x = np.abs(x64)
    if stochastic:
        if rng is None:
            raise ValueError("rng must be provided for deterministic stochastic rounding")
        q_abs = _quantize_to_pos_grid_sr(abs_x, FP4_E2M1_POS_GRID, rng)
    else:
        q_abs = _quantize_to_pos_grid_rtne(abs_x, FP4_E2M1_POS_GRID)
    return sign * q_abs


def quantize_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    """Quantize array to FP8 E4M3FN (RTNE, saturating at +/-448.0)."""
    x64 = np.asarray(x, dtype=np.float64)
    sign = np.where(x64 < 0.0, -1.0, 1.0)
    q_abs = _quantize_to_pos_grid_rtne(np.abs(x64), FP8_E4M3_POS_GRID)
    return sign * q_abs


def quantize_fp8_e5m2(x: np.ndarray) -> np.ndarray:
    """Quantize array to FP8 E5M2 (RTNE, saturating at +/-57344.0)."""
    x64 = np.asarray(x, dtype=np.float64)
    sign = np.where(x64 < 0.0, -1.0, 1.0)
    q_abs = _quantize_to_pos_grid_rtne(np.abs(x64), FP8_E5M2_POS_GRID)
    return sign * q_abs


def quantize_e8m0_ceil(scale: np.ndarray) -> np.ndarray:
    """Quantize positive scales to OCP E8M0 power-of-two (ceil mode, 2^-127..2^127)."""
    s = np.asarray(scale, dtype=np.float64)
    out = np.zeros_like(s)
    pos = s > 0.0
    if np.any(pos):
        exp = np.ceil(np.log2(s[pos]))
        exp = np.clip(exp, -127.0, 127.0)
        out[pos] = np.exp2(exp)
    return out


def effective_bits_per_element(
    elem_bits: int,
    scale_bits: int,
    block_size: int,
    global_bits: int = 0,
    num_elements: int = 131072,
    row_guard_bits: int = 0,
    row_width: int = 1024,
) -> float:
    """Exact effective bits per element including micro-scale, global, and row-guard metadata."""
    b_micro = scale_bits / block_size if block_size > 0 else 0.0
    b_global = global_bits / num_elements if num_elements > 0 else 0.0
    b_guard = row_guard_bits / row_width if (row_guard_bits > 0 and row_width > 0) else 0.0
    return float(elem_bits + b_micro + b_global + b_guard)


def verify_exhaustive_format_roundtrips() -> dict[str, int]:
    """Verify 0 bit-level round-trip mismatches across all finite positive codes."""
    mismatches = 0
    total_codes = 0

    for name, grid, fn in [
        ("FP4_E2M1", FP4_E2M1_POS_GRID, lambda a: quantize_fp4_e2m1(a, stochastic=False)),
        ("FP8_E4M3", FP8_E4M3_POS_GRID, quantize_fp8_e4m3),
        ("FP8_E5M2", FP8_E5M2_POS_GRID, quantize_fp8_e5m2),
    ]:
        # Test both positive and negative finite codes
        signed = np.concatenate([-grid[1:], grid])
        rt = fn(signed)
        bad = int(np.sum(rt != signed))
        mismatches += bad
        total_codes += len(signed)

    # E8M0: 255 finite exponents -127..127
    e8m0_vals = np.exp2(np.arange(-127, 128, dtype=np.float64))
    e8m0_rt = quantize_e8m0_ceil(e8m0_vals)
    mismatches += int(np.sum(e8m0_rt != e8m0_vals))
    total_codes += len(e8m0_vals)

    return {"mismatches": mismatches, "total_codes": total_codes}
