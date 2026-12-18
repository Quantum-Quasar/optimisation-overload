"""Exact bit-level IEEE/OCP floating-point and microscaling format simulators.

Implements bit-exact encode/decode (RTNE with ties-to-even) and lookup tables for:
  - FP4 E2M1  (OCP MX v1.0: 1s 2e 1m, bias=1, no Inf/NaN, max=6.0)
  - FP6 E3M2  (OCP MX v1.0: 1s 3e 2m, bias=3, no Inf/NaN, max=28.0)
  - FP6 E2M3  (OCP MX v1.0: 1s 2e 3m, bias=1, no Inf/NaN, max=7.5)
  - FP8 E4M3  (OCP E4M3FN:  1s 4e 3m, bias=7, no Inf, NaN=x1111111, max=448.0)
  - FP8 E5M2  (OCP E5M2:    1s 5e 2m, bias=15, Inf=x1111100, NaN=x11111{01,10,11}, max=57344.0)
  - E8M0      (OCP MX v1.0: 8-bit unsigned biased exponent 2^(e-127), e=255 is NaN)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FloatFormatSpec:
    name: str
    total_bits: int
    exp_bits: int
    mant_bits: int
    bias: int
    has_inf: bool
    has_nan: bool
    max_normal: float
    min_normal: float
    min_subnormal: float
    max_finite_mag_code: int
    inf_mag_code: int | None
    nan_mag_codes: tuple[int, ...]
    pos_vals: np.ndarray  # float64 array of length max_finite_mag_code + 1
    decode_lut: np.ndarray  # float64 array of length 2**total_bits


def _build_decode_lut(
    total_bits: int,
    exp_bits: int,
    mant_bits: int,
    bias: int,
    has_inf: bool,
    has_nan: bool,
    e4m3fn_nan: bool = False,
) -> tuple[np.ndarray, np.ndarray, int, int | None, tuple[int, ...]]:
    n_codes = 1 << total_bits
    sign_shift = total_bits - 1
    mag_mask = (1 << sign_shift) - 1
    exp_mask = (1 << exp_bits) - 1
    mant_mask = (1 << mant_bits) - 1
    max_exp = exp_mask

    lut = np.empty(n_codes, dtype=np.float64)
    inf_mag_code: int | None = None
    nan_mag_codes: list[int] = []
    max_finite_mag_code = 0

    for code in range(n_codes):
        sign = -1.0 if ((code >> sign_shift) & 1) else 1.0
        mag = code & mag_mask
        exp = (mag >> mant_bits) & exp_mask
        mant = mag & mant_mask

        if e4m3fn_nan and exp == max_exp and mant == mant_mask:
            val = np.nan
            if sign > 0:
                nan_mag_codes.append(mag)
        elif has_inf and exp == max_exp:
            if mant == 0:
                val = sign * np.inf
                if sign > 0:
                    inf_mag_code = mag
            else:
                val = np.nan
                if sign > 0:
                    nan_mag_codes.append(mag)
        else:
            if exp == 0:
                # Subnormal or signed zero
                val = sign * (2.0 ** (1 - bias)) * (mant / (1 << mant_bits))
            else:
                val = sign * (2.0 ** (exp - bias)) * (1.0 + mant / (1 << mant_bits))
            if sign > 0 and mag > max_finite_mag_code:
                max_finite_mag_code = mag

        lut[code] = val

    pos_vals = lut[: max_finite_mag_code + 1].copy()
    return lut, pos_vals, max_finite_mag_code, inf_mag_code, tuple(nan_mag_codes)


def _make_spec(
    name: str,
    exp_bits: int,
    mant_bits: int,
    bias: int,
    has_inf: bool,
    has_nan: bool,
    e4m3fn_nan: bool = False,
) -> FloatFormatSpec:
    total_bits = 1 + exp_bits + mant_bits
    lut, pos_vals, max_finite_mag_code, inf_mag_code, nan_mag_codes = _build_decode_lut(
        total_bits=total_bits,
        exp_bits=exp_bits,
        mant_bits=mant_bits,
        bias=bias,
        has_inf=has_inf,
        has_nan=has_nan,
        e4m3fn_nan=e4m3fn_nan,
    )
    return FloatFormatSpec(
        name=name,
        total_bits=total_bits,
        exp_bits=exp_bits,
        mant_bits=mant_bits,
        bias=bias,
        has_inf=has_inf,
        has_nan=has_nan,
        max_normal=float(pos_vals[-1]),
        min_normal=float(2.0 ** (1 - bias)),
        min_subnormal=float(2.0 ** (1 - bias - mant_bits)),
        max_finite_mag_code=max_finite_mag_code,
        inf_mag_code=inf_mag_code,
        nan_mag_codes=nan_mag_codes,
        pos_vals=pos_vals,
        decode_lut=lut,
    )


FP4_E2M1 = _make_spec("fp4_e2m1", exp_bits=2, mant_bits=1, bias=1, has_inf=False, has_nan=False)
FP6_E3M2 = _make_spec("fp6_e3m2", exp_bits=3, mant_bits=2, bias=3, has_inf=False, has_nan=False)
FP6_E2M3 = _make_spec("fp6_e2m3", exp_bits=2, mant_bits=3, bias=1, has_inf=False, has_nan=False)
FP8_E4M3 = _make_spec("fp8_e4m3", exp_bits=4, mant_bits=3, bias=7, has_inf=False, has_nan=True, e4m3fn_nan=True)
FP8_E5M2 = _make_spec("fp8_e5m2", exp_bits=5, mant_bits=2, bias=15, has_inf=True, has_nan=True)

FORMATS: dict[str, FloatFormatSpec] = {
    "fp4_e2m1": FP4_E2M1,
    "fp6_e3m2": FP6_E3M2,
    "fp6_e2m3": FP6_E2M3,
    "fp8_e4m3": FP8_E4M3,
    "fp8_e5m2": FP8_E5M2,
}


def encode_float(x: np.ndarray, spec: FloatFormatSpec, saturate: bool = True) -> np.ndarray:
    """Bit-exact RTNE (round-to-nearest-ties-to-even) encoder into uint8 bit-codes."""
    arr = np.asarray(x, dtype=np.float64)
    shape = arr.shape
    flat = arr.ravel()

    sign_bit = np.signbit(flat).astype(np.uint8)
    ax = np.abs(flat)
    pos = spec.pos_vals
    max_code = spec.max_finite_mag_code

    # Locate upper bracket in sorted positive finite values
    hi = np.searchsorted(pos, ax, side="left")
    hi_clamped = np.minimum(hi, max_code)
    lo = np.maximum(hi_clamped - 1, 0)

    d_lo = ax - pos[lo]
    d_hi = pos[hi_clamped] - ax

    # Tie-to-even: magnitude code parity equals (code & 1) for all IEEE/OCP formats
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi_clamped & 1) == 0))
    mag_code = np.where(choose_hi, hi_clamped, lo).astype(np.uint8)

    # Overflow handling
    if not saturate and spec.has_inf and spec.inf_mag_code is not None:
        # Overflow threshold for E5M2: halfway between max_normal (57344) and 2^16 (65536) = 61440
        # Exact IEEE overflow threshold = max_normal + 0.5 * ULP(max_normal)
        ulp_max = pos[max_code] - pos[max_code - 1]
        ovf_thresh = pos[max_code] + 0.5 * ulp_max
        is_ovf = ax >= ovf_thresh
        mag_code = np.where(is_ovf, np.uint8(spec.inf_mag_code), mag_code)
    else:
        # Saturate finite values > max_normal to max_finite_mag_code
        mag_code = np.where(ax >= pos[max_code], np.uint8(max_code), mag_code)

    # NaN / Inf inputs
    is_nan = np.isnan(flat)
    if spec.has_nan and spec.nan_mag_codes:
        mag_code = np.where(is_nan, np.uint8(spec.nan_mag_codes[0]), mag_code)
    elif np.any(is_nan):
        mag_code = np.where(is_nan, np.uint8(max_code), mag_code)

    if spec.has_inf and spec.inf_mag_code is not None and not saturate:
        mag_code = np.where(np.isinf(flat), np.uint8(spec.inf_mag_code), mag_code)

    codes = (sign_bit << (spec.total_bits - 1)) | mag_code
    return codes.reshape(shape)


def decode_float(codes: np.ndarray, spec: FloatFormatSpec) -> np.ndarray:
    """Bit-exact decoder from uint8 bit-codes to float64."""
    c = np.asarray(codes, dtype=np.uint8)
    return spec.decode_lut[c]


def quantize_dequantize_scalar(
    x: np.ndarray,
    spec: FloatFormatSpec,
    saturate: bool = True,
) -> np.ndarray:
    """Exact bit-level encode -> decode roundtrip in float64."""
    return decode_float(encode_float(x, spec, saturate=saturate), spec)


# ---------------------------------------------------------------------------
# E8M0 (OCP MX v1.0 shared power-of-two scale format)
# ---------------------------------------------------------------------------

E8M0_NAN_CODE = np.uint8(255)
E8M0_BIAS = 127


def encode_e8m0(scale: np.ndarray, mode: str = "ceil") -> np.ndarray:
    """Encode positive scales into OCP E8M0 uint8 codes (2^(e-127), e in [0, 254]).

    Modes:
      - 'ceil':    smallest power-of-two >= scale (eliminates clipping)
      - 'floor':   largest power-of-two <= scale (OCP v1.0 floor exponent)
      - 'nearest': nearest power-of-two in log2 space
    """
    s = np.asarray(scale, dtype=np.float64)
    shape = s.shape
    flat = s.ravel()

    out = np.zeros(flat.shape, dtype=np.uint8)
    is_nan = np.isnan(flat)
    pos_mask = (~is_nan) & (flat > 0.0) & np.isfinite(flat)

    if np.any(pos_mask):
        log2_s = np.log2(flat[pos_mask])
        if mode == "ceil":
            exp_unbiased = np.ceil(log2_s)
        elif mode == "floor":
            exp_unbiased = np.floor(log2_s)
        elif mode == "nearest":
            exp_unbiased = np.round(log2_s)
        else:
            raise ValueError(f"Unknown E8M0 mode: {mode}")

        biased = np.clip(exp_unbiased + E8M0_BIAS, 0, 254).astype(np.uint8)
        out[pos_mask] = biased

    out[np.isinf(flat) & (flat > 0)] = np.uint8(254)
    out[is_nan | (flat < 0)] = E8M0_NAN_CODE
    return out.reshape(shape)


def decode_e8m0(codes: np.ndarray) -> np.ndarray:
    """Decode OCP E8M0 uint8 codes to float64 scales (2^(e-127), 255 -> NaN)."""
    c = np.asarray(codes, dtype=np.uint8)
    out = np.empty(c.shape, dtype=np.float64)
    is_nan = c == E8M0_NAN_CODE
    valid = ~is_nan
    out[valid] = np.ldexp(1.0, c[valid].astype(np.int32) - E8M0_BIAS)
    out[is_nan] = np.nan
    return out
