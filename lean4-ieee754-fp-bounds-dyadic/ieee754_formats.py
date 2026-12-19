"""Exact bit-level IEEE-754 / OCP floating-point format models (pure Python + NumPy).

Supported formats:
- FP4-E2M1:   1 sign, 2 exp, 1 mantissa, bias 1, max = 6.0 (no inf/nan)
- FP8-E5M2:   1 sign, 5 exp, 2 mantissa, bias 15, max = 57344.0 (IEEE inf/nan)
- FP8-E4M3FN: 1 sign, 4 exp, 3 mantissa, bias 7, max = 448.0 (OCP FN: no inf, NaN=0x7F/0xFF)
- BF16:       1 sign, 8 exp, 7 mantissa, bias 127 (exact RTNE from FP32)
- FP32:       1 sign, 8 exp, 23 mantissa, bias 127 (native NumPy float32)
- FP64:       1 sign, 11 exp, 52 mantissa, bias 1023 (native NumPy float64)
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np


@dataclass(frozen=True)
class FPFormat:
    name: str
    exp_bits: int
    mant_bits: int
    bias: int
    has_inf: bool
    has_nan_all_ones: bool
    max_finite: float
    min_normal: float
    min_subnormal: float

    @property
    def total_bits(self) -> int:
        return 1 + self.exp_bits + self.mant_bits

    @property
    def unit_roundoff(self) -> Fraction:
        """Exact rational unit roundoff u = 2^(-(p + 1))."""
        return Fraction(1, 2 ** (self.mant_bits + 1))

    @property
    def unit_roundoff_float(self) -> float:
        return float(self.unit_roundoff)

    @property
    def ulp_min_subnormal(self) -> float:
        return self.min_subnormal

    @property
    def half_ulp_min_subnormal(self) -> float:
        return 0.5 * self.min_subnormal

    @property
    def higham_pole_n(self) -> int:
        """Smallest n where n * u = 1 (Higham gamma_n denominator hits zero)."""
        return 2 ** (self.mant_bits + 1)

    def higham_gamma(self, n: int) -> Fraction:
        """Exact rational Higham gamma_n = n*u / (1 - n*u) for n*u < 1."""
        u = self.unit_roundoff
        if n * u >= 1:
            raise ValueError(
                f"Higham gamma_n diverges for {self.name} at n={n} (pole at n={self.higham_pole_n})"
            )
        return (n * u) / (1 - n * u)

    def ulp_at(self, x: float) -> float:
        """Exact ULP step at magnitude |x| for finite non-zero x (subnormal floor)."""
        ax = abs(float(x))
        if ax == 0.0:
            return self.min_subnormal
        if ax < self.min_normal:
            return self.min_subnormal
        e = math.floor(math.log2(ax))
        return math.ldexp(1.0, e - self.mant_bits)


FP4_E2M1 = FPFormat(
    name="FP4-E2M1",
    exp_bits=2,
    mant_bits=1,
    bias=1,
    has_inf=False,
    has_nan_all_ones=False,
    max_finite=6.0,
    min_normal=1.0,
    min_subnormal=0.5,
)

FP8_E5M2 = FPFormat(
    name="FP8-E5M2",
    exp_bits=5,
    mant_bits=2,
    bias=15,
    has_inf=True,
    has_nan_all_ones=False,
    max_finite=57344.0,
    min_normal=2.0 ** -14,
    min_subnormal=2.0 ** -16,
)

FP8_E4M3 = FPFormat(
    name="FP8-E4M3",
    exp_bits=4,
    mant_bits=3,
    bias=7,
    has_inf=False,
    has_nan_all_ones=True,
    max_finite=448.0,
    min_normal=2.0 ** -6,
    min_subnormal=2.0 ** -9,
)

BF16 = FPFormat(
    name="BF16",
    exp_bits=8,
    mant_bits=7,
    bias=127,
    has_inf=True,
    has_nan_all_ones=False,
    max_finite=3.3895313892515355e38,
    min_normal=2.0 ** -126,
    min_subnormal=2.0 ** -133,
)

FP32 = FPFormat(
    name="FP32",
    exp_bits=8,
    mant_bits=23,
    bias=127,
    has_inf=True,
    has_nan_all_ones=False,
    max_finite=float(np.finfo(np.float32).max),
    min_normal=float(np.finfo(np.float32).tiny),
    min_subnormal=2.0 ** -149,
)

FP64 = FPFormat(
    name="FP64",
    exp_bits=11,
    mant_bits=52,
    bias=1023,
    has_inf=True,
    has_nan_all_ones=False,
    max_finite=float(np.finfo(np.float64).max),
    min_normal=float(np.finfo(np.float64).tiny),
    min_subnormal=2.0 ** -1074,
)

ALL_FORMATS = [FP4_E2M1, FP8_E5M2, FP8_E4M3, BF16, FP32]


def _build_positive_grid(fmt: FPFormat) -> np.ndarray:
    """Enumerate all exact positive finite values (including +0.0) in sorted order."""
    n_codes = 1 << (fmt.exp_bits + fmt.mant_bits)
    exp_mask = (1 << fmt.exp_bits) - 1
    mant_mask = (1 << fmt.mant_bits) - 1
    vals = []
    for code in range(n_codes):
        exp = (code >> fmt.mant_bits) & exp_mask
        mant = code & mant_mask
        if fmt.has_inf and exp == exp_mask:
            continue
        if fmt.has_nan_all_ones and exp == exp_mask and mant == mant_mask:
            continue
        if exp == 0:
            val = mant * (2.0 ** (1 - fmt.bias - fmt.mant_bits))
        else:
            val = (1.0 + mant / (1 << fmt.mant_bits)) * (2.0 ** (exp - fmt.bias))
        vals.append(val)
    arr = np.array(sorted(vals), dtype=np.float64)
    return arr


FP4_E2M1_POS_GRID = _build_positive_grid(FP4_E2M1)
FP8_E5M2_POS_GRID = _build_positive_grid(FP8_E5M2)
FP8_E4M3_POS_GRID = _build_positive_grid(FP8_E4M3)

_SMALL_GRIDS = {
    "FP4-E2M1": FP4_E2M1_POS_GRID,
    "FP8-E5M2": FP8_E5M2_POS_GRID,
    "FP8-E4M3": FP8_E4M3_POS_GRID,
}


def round_to_format_rtne(x: np.ndarray | float, fmt: FPFormat) -> np.ndarray:
    """Exact bit-level round-to-nearest-even (RTNE) projection into `fmt`.

    Returns a float64 array holding the exact representable value in `fmt`.
    For small formats (FP4, FP8-E5M2, FP8-E4M3), uses exact binary search on the
    complete enumerated finite code grid with exact midpoint tie-to-even rules.
    For BF16, performs exact IEEE-754 bit-level RTNE rounding on FP32 bit patterns.
    """
    arr = np.asarray(x, dtype=np.float64)
    scalar_input = arr.ndim == 0
    arr_flat = np.atleast_1d(arr).ravel()

    if fmt.name == "FP64":
        out = arr_flat.copy()
    elif fmt.name == "FP32":
        out = arr_flat.astype(np.float32).astype(np.float64)
    elif fmt.name == "BF16":
        f32 = arr_flat.astype(np.float32)
        bits = f32.view(np.uint32)
        is_nan = np.isnan(f32)
        # Exact IEEE-754 RTNE from FP32 (23 mant) to BF16 (7 mant): shift 16 bits
        lsb = (bits >> np.uint32(16)) & np.uint32(1)
        rounding_bias = np.uint32(0x7FFF) + lsb
        rounded_bits = (bits + rounding_bias) & np.uint32(0xFFFF0000)
        # Preserve quiet NaN bit pattern
        rounded_bits = np.where(is_nan, np.uint32(0x7FC00000), rounded_bits)
        out = rounded_bits.view(np.float32).astype(np.float64)
    elif fmt.name in _SMALL_GRIDS:
        grid = _SMALL_GRIDS[fmt.name]
        sign = np.signbit(arr_flat)
        ax = np.abs(arr_flat)
        is_nan = np.isnan(arr_flat)
        # Position where ax would be inserted into sorted positive grid
        idx = np.searchsorted(grid, ax, side="left")
        hi_idx = np.minimum(idx, len(grid) - 1)
        lo_idx = np.maximum(idx - 1, 0)
        lo = grid[lo_idx]
        hi = grid[hi_idx]
        d_lo = ax - lo
        d_hi = hi - ax
        # Tie-to-even: even code index has bit 0 == 0
        pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((lo_idx & 1) == 1))
        chosen = np.where(pick_hi, hi, lo)
        # Overflow handling: saturate for FN formats without inf, inf for E5M2
        if fmt.has_inf:
            overflow_thresh = fmt.max_finite + 0.5 * fmt.ulp_at(fmt.max_finite)
            chosen = np.where(ax >= overflow_thresh, np.inf, chosen)
        else:
            chosen = np.where(ax > fmt.max_finite, fmt.max_finite, chosen)
        chosen = np.where(is_nan, np.nan, chosen)
        out = np.where(sign, -chosen, chosen)
    else:
        raise ValueError(f"Unsupported format: {fmt.name}")

    out = out.reshape(arr.shape)
    return out.item() if scalar_input else out


def round_scalar_rtne(x: float, fmt: FPFormat) -> float:
    return float(round_to_format_rtne(np.float64(x), fmt))


def enumerate_all_finite_values(fmt: FPFormat) -> np.ndarray:
    """Return all finite signed values for small formats (FP4, FP8)."""
    if fmt.name not in _SMALL_GRIDS:
        raise ValueError(f"Cannot enumerate all finite values for {fmt.name}")
    pos = _SMALL_GRIDS[fmt.name]
    neg = -pos[:0:-1]  # exclude -0.0 duplicate
    return np.concatenate([neg, pos])
