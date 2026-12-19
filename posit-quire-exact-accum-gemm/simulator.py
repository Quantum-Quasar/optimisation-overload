"""Posit-8/16 + Quire exact fused dot-product simulator and Transformer benchmarks.

Implements:
- Novel Algorithm 1: `Posit16-Quire256-FusedDot` (exact Posit(16, 2) + 256-bit fixed-point Quire)
- Novel Algorithm 2: `Posit8-Quire128-TaperedAttn` (block-scale-centered Posit(8, 1) + 128-bit Quire)
- Dead End D1: `Naive-Posit16-NoQuire-SeqAccum` (sequential Posit(16, 2) rounding without Quire)
- Dead End D2: `Unscaled-Posit8-OutlierTail-GEMM` (unscaled Posit(8, 1) under +-12sigma outliers)
- Baselines: FP64 exact / arbitrary-precision Fraction, FP16/BF16 sequential MAC, FP8 E4M3 MAC.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import random
from typing import List, Tuple


@dataclass(frozen=True)
class PositSpec:
    nbits: int
    es: int

    @property
    def useed_exp(self) -> int:
        return 1 << self.es  # log2(useed) = 2^es

    @property
    def max_k(self) -> int:
        return self.nbits - 2

    @property
    def max_exp(self) -> int:
        return self.max_k * self.useed_exp


POSIT16 = PositSpec(nbits=16, es=2)  # useed = 16, max_exp = 56
POSIT8 = PositSpec(nbits=8, es=1)    # useed = 4, max_exp = 12


def posit_fraction_bits(spec: PositSpec, exp_val: int) -> int:
    """Exact number of fraction bits available for a value with floor(log2(|x|)) = exp_val."""
    u = spec.useed_exp
    k = exp_val // u  # floor division in Python
    if k >= 0:
        regime_len = k + 2  # (k+1) ones + 1 terminating zero
    else:
        regime_len = (-k) + 1  # (-k) zeros + 1 terminating one
    # 1 sign bit + regime_len + es exponent bits
    rem = spec.nbits - 1 - regime_len - spec.es
    return max(0, rem)


def encode_decode_posit_exact(x: float, spec: PositSpec) -> Fraction:
    """Quantize a finite float to exact Posit(nbits, es) rational value (round-to-nearest-even)."""
    if x == 0.0:
        return Fraction(0)
    sign = -1 if x < 0 else 1
    ax = abs(x)
    # Clamp to [minpos, maxpos]
    max_e = spec.max_exp
    min_e = -spec.max_exp
    e = math.floor(math.log2(ax))
    if e >= max_e:
        return Fraction(sign * (1 << max_e), 1)
    if e < min_e:
        # Underflow to minpos or 0 depending on midpoint
        minpos = 2.0 ** min_e
        if ax >= 0.5 * minpos:
            return Fraction(sign, 1 << (-min_e))
        return Fraction(0)

    # Determine regime k and exponent remainder
    u = spec.useed_exp
    k = e // u
    if k >= 0:
        regime_len = k + 2
    else:
        regime_len = (-k) + 1

    bits_after_regime = spec.nbits - 1 - regime_len
    if bits_after_regime <= 0:
        # Only regime bits fit; snap to nearest power of useed
        # Effective exponent is k * u (or (k+1)*u if closer)
        low_e = k * u
        high_e = min(max_e, (k + 1) * u)
        low_v = 2.0 ** low_e
        high_v = 2.0 ** high_e
        chosen_e = high_e if (ax - low_v) > (high_v - ax) else low_e
        return _pow2_fraction(sign, chosen_e)

    if bits_after_regime < spec.es:
        # Truncated exponent bits, 0 fraction bits
        step_e = 1 << (spec.es - bits_after_regime)
        rem_e = e - k * u
        q_rem = (rem_e // step_e) * step_e
        low_e = k * u + q_rem
        high_e = min(max_e, low_e + step_e)
        low_v = 2.0 ** low_e
        high_v = 2.0 ** high_e
        chosen_e = high_e if (ax - low_v) > (high_v - ax) else low_e
        return _pow2_fraction(sign, chosen_e)

    frac_bits = bits_after_regime - spec.es
    # Mantissa in [1, 2)
    mant = ax / (2.0 ** e)
    scale = 1 << frac_bits
    q_mant = int(round(mant * scale))
    if q_mant >= 2 * scale:
        q_mant = scale
        e += 1
        if e > max_e:
            return _pow2_fraction(sign, max_e)
    # Exact rational value = sign * (q_mant / 2^frac_bits) * 2^e
    shift = e - frac_bits
    if shift >= 0:
        return Fraction(sign * (q_mant << shift), 1)
    return Fraction(sign * q_mant, 1 << (-shift))


def _pow2_fraction(sign: int, exp_val: int) -> Fraction:
    if exp_val >= 0:
        return Fraction(sign * (1 << exp_val), 1)
    return Fraction(sign, 1 << (-exp_val))


class QuireAccumulator:
    """Exact fixed-point Quire superaccumulator.

    For Posit(16, 2): 256-bit fixed-point register covering 2^(-112) to 2^(+112) + 31 carry bits.
    For Posit(8, 1): 128-bit fixed-point register covering 2^(-24) to 2^(+24) + 79 carry bits.
    """

    def __init__(self, frac_bits: int, total_bits: int) -> None:
        self.frac_bits = frac_bits
        self.total_bits = total_bits
        self.accum_int: int = 0
        self.scale = 1 << frac_bits

    def fma_exact(self, a: Fraction, b: Fraction) -> None:
        prod = a * b
        # Product of two Posits is an exact dyadic rational representable at 2^(-frac_bits)
        scaled = prod * self.scale
        assert scaled.denominator == 1, f"Non-dyadic product in Quire: {scaled}"
        self.accum_int += scaled.numerator

    def to_fraction(self) -> Fraction:
        return Fraction(self.accum_int, self.scale)

    def to_float(self) -> float:
        return float(self.to_fraction())

    def to_posit(self, spec: PositSpec) -> Fraction:
        return encode_decode_posit_exact(self.to_float(), spec)


def quantize_fp16(x: float) -> float:
    """Simulate IEEE-754 binary16 (1 sign, 5 exp, 10 mantissa) round-to-nearest."""
    if x == 0.0:
        return 0.0
    sign = -1.0 if x < 0 else 1.0
    ax = abs(x)
    if ax > 65504.0:
        return sign * 65504.0
    if ax < 2.0 ** -24:
        return 0.0
    if ax < 2.0 ** -14:
        # Subnormal step 2^-24
        return sign * round(ax * (2.0 ** 24)) * (2.0 ** -24)
    e = math.floor(math.log2(ax))
    mant = ax / (2.0 ** e)
    q = round(mant * 1024.0) / 1024.0
    return sign * q * (2.0 ** e)


def quantize_bf16(x: float) -> float:
    """Simulate BFloat16 (1 sign, 8 exp, 7 mantissa) round-to-nearest."""
    if x == 0.0:
        return 0.0
    sign = -1.0 if x < 0 else 1.0
    ax = abs(x)
    e = math.floor(math.log2(ax))
    mant = ax / (2.0 ** e)
    q = round(mant * 128.0) / 128.0
    return sign * q * (2.0 ** e)


def quantize_fp8_e4m3(x: float) -> float:
    """Simulate OCP FP8 E4M3 (1 sign, 4 exp bias 7, 3 mantissa, max 448)."""
    if x == 0.0:
        return 0.0
    sign = -1.0 if x < 0 else 1.0
    ax = abs(x)
    if ax > 448.0:
        return sign * 448.0
    if ax < 2.0 ** -9:
        return 0.0
    if ax < 2.0 ** -6:
        return sign * round(ax * (2.0 ** 9)) * (2.0 ** -9)
    e = math.floor(math.log2(ax))
    mant = ax / (2.0 ** e)
    q = round(mant * 8.0) / 8.0
    return sign * q * (2.0 ** e)


# --- Novel Algorithm 1: Posit16-Quire256-FusedDot ---
def dot_posit16_quire256(a: List[float], b: List[float]) -> Tuple[float, Fraction]:
    """Encode inputs to Posit(16,2), accumulate exactly in 256-bit Quire, single final round."""
    q = QuireAccumulator(frac_bits=112, total_bits=256)
    pa = [encode_decode_posit_exact(x, POSIT16) for x in a]
    pb = [encode_decode_posit_exact(y, POSIT16) for y in b]
    for x, y in zip(pa, pb):
        q.fma_exact(x, y)
    exact_sum = q.to_fraction()
    return float(q.to_posit(POSIT16)), exact_sum


# --- Dead End D1: Naive-Posit16-NoQuire-SeqAccum ---
def dot_posit16_no_quire(a: List[float], b: List[float]) -> float:
    """Sequential Posit(16,2) multiply-add rounding after every term (no Quire)."""
    acc = Fraction(0)
    for x, y in zip(a, b):
        px = encode_decode_posit_exact(x, POSIT16)
        py = encode_decode_posit_exact(y, POSIT16)
        prod = encode_decode_posit_exact(float(px * py), POSIT16)
        acc = encode_decode_posit_exact(float(acc + prod), POSIT16)
    return float(acc)


# --- Baseline: FP16 sequential MAC ---
def dot_fp16_seq(a: List[float], b: List[float]) -> float:
    acc = 0.0
    for x, y in zip(a, b):
        prod = quantize_fp16(quantize_fp16(x) * quantize_fp16(y))
        acc = quantize_fp16(acc + prod)
    return acc


# --- Novel Algorithm 2: Posit8-Quire128-TaperedAttn ---
def dot_posit8_quire128_centered(a: List[float], b: List[float]) -> float:
    """Block-scale-centered Posit(8,1) + 128-bit Quire keeping values in golden tapered zone [0.25, 4]."""
    rms_a = math.sqrt(sum(x * x for x in a) / max(1, len(a)))
    rms_b = math.sqrt(sum(y * y for y in b) / max(1, len(b)))
    exp_a = math.floor(math.log2(rms_a)) if rms_a > 0 else 0
    exp_b = math.floor(math.log2(rms_b)) if rms_b > 0 else 0
    sa = 2.0 ** exp_a
    sb = 2.0 ** exp_b

    q = QuireAccumulator(frac_bits=32, total_bits=128)
    for x, y in zip(a, b):
        px = encode_decode_posit_exact(x / sa, POSIT8)
        py = encode_decode_posit_exact(y / sb, POSIT8)
        q.fma_exact(px, py)
    return q.to_float() * sa * sb


# --- Dead End D2: Unscaled-Posit8-OutlierTail-GEMM ---
def dot_posit8_unscaled(a: List[float], b: List[float]) -> float:
    """Unscaled Posit(8,1) + Quire without block centering (loses mantissa in outlier tail)."""
    q = QuireAccumulator(frac_bits=32, total_bits=128)
    for x, y in zip(a, b):
        px = encode_decode_posit_exact(x, POSIT8)
        py = encode_decode_posit_exact(y, POSIT8)
        q.fma_exact(px, py)
    return q.to_float()


# --- Baseline: FP8 E4M3 with FP32 accum ---
def dot_fp8_e4m3(a: List[float], b: List[float]) -> float:
    acc = 0.0
    for x, y in zip(a, b):
        acc += quantize_fp8_e4m3(x) * quantize_fp8_e4m3(y)
    return acc


def generate_catastrophic_cancellation_case(k: int = 128, seed: int = 2026) -> Tuple[List[float], List[float], Fraction]:
    """Construct an ill-conditioned attention/LayerNorm dot product with condition number ~1e6.

    Large opposing pairs (+1024, -1024) cancel out, leaving a true small residual signal ~1.0.
    """
    rng = random.Random(seed)
    a: List[float] = []
    b: List[float] = []
    half = k // 2
    for i in range(half):
        if i % 8 == 0:
            # Large cancelling pair (exact powers of 2 / small Posit16 values)
            mag = 512.0 if (i % 16 == 0) else 256.0
            a.extend([mag, -mag])
            b.extend([128.0, 128.0])
        else:
            # Small residual signal
            x = round(rng.uniform(-0.25, 0.25), 3)
            y = round(rng.uniform(-0.25, 0.25), 3)
            a.extend([x, x])
            b.extend([y, y])
    # Exact ground truth over Posit16-encoded operands
    exact_gt = sum(
        encode_decode_posit_exact(x, POSIT16) * encode_decode_posit_exact(y, POSIT16)
        for x, y in zip(a, b)
    )
    return a, b, exact_gt


def layernorm_variance_benchmark(d: int = 128, mean_shift: float = 1024.0, seed: int = 2026) -> dict:
    """Compute shifted LayerNorm variance: Var(x) = E[x^2] - (E[x])^2 under large mean shift.

    Compares Posit16+Quire256 vs Naive Posit16 (no Quire) vs FP16 sequential.
    """
    rng = random.Random(seed)
    xs = [mean_shift + rng.gauss(0.0, 1.0) for _ in range(d)]
    # Exact FP64 two-pass ground truth
    mu_exact = sum(xs) / d
    var_exact = sum((x - mu_exact) ** 2 for x in xs) / d

    # Posit16 + Quire256 single-pass exact accumulation
    q_sq = QuireAccumulator(frac_bits=112, total_bits=256)
    q_sum = QuireAccumulator(frac_bits=112, total_bits=256)
    one = Fraction(1)
    for x in xs:
        px = encode_decode_posit_exact(x, POSIT16)
        q_sq.fma_exact(px, px)
        q_sum.fma_exact(px, one)
    e_x2_q = q_sq.to_fraction() / d
    e_x_q = q_sum.to_fraction() / d
    var_quire = float(e_x2_q - e_x_q * e_x_q)

    # Naive Posit16 (no Quire) single-pass
    s_sq_nq = dot_posit16_no_quire(xs, xs)
    s_x_nq = dot_posit16_no_quire(xs, [1.0] * d)
    var_no_quire = (s_sq_nq / d) - (s_x_nq / d) ** 2

    # FP16 sequential single-pass
    s_sq_fp16 = dot_fp16_seq(xs, xs)
    s_x_fp16 = dot_fp16_seq(xs, [1.0] * d)
    var_fp16 = (s_sq_fp16 / d) - (s_x_fp16 / d) ** 2

    return {
        "var_exact": var_exact,
        "var_quire": var_quire,
        "var_no_quire": var_no_quire,
        "var_fp16": var_fp16,
        "rel_err_quire": abs(var_quire - var_exact) / max(1e-12, var_exact),
        "rel_err_no_quire": abs(var_no_quire - var_exact) / max(1e-12, var_exact),
        "rel_err_fp16": abs(var_fp16 - var_exact) / max(1e-12, var_exact),
    }


def run_outlier_posit8_benchmark(trials: int = 40, k: int = 64, seed: int = 2026) -> dict:
    """Compare Centered Posit8+Quire128 vs Unscaled Posit8 vs FP8 E4M3 on Gaussian + outlier vectors."""
    rng = random.Random(seed)
    err_centered_gauss, err_fp8_gauss = 0.0, 0.0
    err_centered_out, err_unscaled_out, err_fp8_out = 0.0, 0.0, 0.0
    norm_gauss, norm_out = 0.0, 0.0

    for _ in range(trials):
        # 1) Normal attention regime (scale ~ 1.0, golden tapered zone)
        a = [rng.gauss(0.0, 0.8) for _ in range(k)]
        b = [rng.gauss(0.0, 0.8) for _ in range(k)]
        gt = sum(x * y for x, y in zip(a, b))
        norm_gauss += gt * gt
        err_centered_gauss += (dot_posit8_quire128_centered(a, b) - gt) ** 2
        err_fp8_gauss += (dot_fp8_e4m3(a, b) - gt) ** 2

        # 2) Outlier-heavy regime (activations scaled up with +-12sigma outliers around 96..160)
        ao = [rng.gauss(0.0, 8.0) for _ in range(k)]
        bo = [rng.gauss(0.0, 8.0) for _ in range(k)]
        ao[0] = 112.0
        bo[0] = 96.0
        ao[1] = -104.0
        bo[1] = 88.0
        gto = sum(x * y for x, y in zip(ao, bo))
        norm_out += gto * gto
        err_centered_out += (dot_posit8_quire128_centered(ao, bo) - gto) ** 2
        err_unscaled_out += (dot_posit8_unscaled(ao, bo) - gto) ** 2
        err_fp8_out += (dot_fp8_e4m3(ao, bo) - gto) ** 2

    return {
        "gauss_rmse_posit8_centered": math.sqrt(err_centered_gauss / norm_gauss),
        "gauss_rmse_fp8_e4m3": math.sqrt(err_fp8_gauss / norm_gauss),
        "outlier_rmse_posit8_centered": math.sqrt(err_centered_out / norm_out),
        "outlier_rmse_posit8_unscaled": math.sqrt(err_unscaled_out / norm_out),
        "outlier_rmse_fp8_e4m3": math.sqrt(err_fp8_out / norm_out),
    }
