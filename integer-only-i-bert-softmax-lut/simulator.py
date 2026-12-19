"""Pure integer-only (INT8/INT32) Softmax/GELU/RMSNorm NPU simulator.

Implements:
- Novel Algorithm 1: `IntOnly-RangeReduced-LUT256-Softmax` (max-sub + base-2 range reduction + 256x16b LUT)
- Novel Algorithm 2: `IntOnly-I-BERT-PolyGELU-ISQRT-RMSNorm` (INT32 2nd-order poly GELU + exact integer isqrt RMSNorm)
- Dead End D1: `Direct-Unreduced-LUT256-Softmax` (coarse uniform LUT over [0, 64] without range reduction)
- Dead End D2: `FixedPoint-Taylor3-Unclamped-Exp` (unreduced cubic Taylor exp producing negative probabilities for x < -2.5)
- Edge NPU hardware area/energy model comparing Pure-INT32 NPU vs Hybrid INT8+FP32 Vector Unit NPU.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import List, Tuple

# Precomputed 256-entry uint16 LUT for 2^(-r/256) in Q16 (512 bytes SRAM total)
EXP2_FRAC_LUT256: Tuple[int, ...] = tuple(
    int(round((2.0 ** (-r / 256.0)) * 65535)) for r in range(256)
)

# Precomputed Dead End D1: Direct unreduced 256-entry LUT for exp(-d) over d in [0, 64) (step = 0.25)
DIRECT_EXP_LUT256: Tuple[int, ...] = tuple(
    int(round(math.exp(-r * 0.25) * 65535)) for r in range(256)
)


def softmax_fp64(xs: List[float]) -> List[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def gelu_fp64(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def rmsnorm_fp64(xs: List[float], eps: float = 1e-8) -> List[float]:
    rms = math.sqrt(sum(x * x for x in xs) / len(xs) + eps)
    return [x / rms for x in xs]


# --- Novel Algorithm 1: IntOnly-RangeReduced-LUT256-Softmax ---
def softmax_int_only_lut256(q_logits: List[int], scale_q16: int) -> List[int]:
    """Pure INT32 Softmax returning Q16 probabilities (0..65536). Zero FP32 ops!

    x_i = q_logits[i] * (scale_q16 / 65536).
    """
    q_max = max(q_logits)
    # 1 / ln(2) in Q16 = round(1.4426950408889634 * 65536) = 94548
    INV_LN2_Q16 = 94548
    # Combined multiplier mapping delta_q -> Q8 units of log2(e) * delta_x:
    # u_i = delta_q * (scale_q16 / 2^16) * (INV_LN2_Q16 / 2^16) * 2^8
    mult_q24 = (scale_q16 * INV_LN2_Q16) >> 8  # Q24

    exps: List[int] = []
    sum_exp = 0
    for q in q_logits:
        d = q_max - q  # >= 0
        u_q8 = (d * mult_q24) >> 16  # Q8 fixed-point value of d_x / ln(2)
        z = u_q8 >> 8
        r = u_q8 & 0xFF
        val = (EXP2_FRAC_LUT256[r] >> z) if z < 16 else 0
        exps.append(val)
        sum_exp += val

    if sum_exp == 0:
        sum_exp = 1
    return [(e << 16) // sum_exp for e in exps]


# --- Dead End D1: Direct-Unreduced-LUT256-Softmax ---
def softmax_direct_unreduced_lut256(q_logits: List[int], scale_q16: int) -> List[int]:
    """Direct 256-entry LUT over [0, 64) with step=0.25 (no base-2 range reduction)."""
    q_max = max(q_logits)
    exps: List[int] = []
    sum_exp = 0
    for q in q_logits:
        d = q_max - q
        # idx = floor((d * scale_q16 / 65536) / 0.25) = (d * scale_q16) >> 14
        idx = (d * scale_q16) >> 14
        val = DIRECT_EXP_LUT256[idx] if idx < 256 else 0
        exps.append(val)
        sum_exp += val
    if sum_exp == 0:
        sum_exp = 1
    return [(e << 16) // sum_exp for e in exps]


# --- Dead End D2: FixedPoint-Taylor3-Unclamped-Exp ---
def exp_fixed_taylor3_unclamped_q16(x_q16: int) -> int:
    """Unclamped 3rd-order Taylor polynomial 1 + x + x^2/2 + x^3/6 in Q16 integer arithmetic."""
    one = 1 << 16
    x2 = (x_q16 * x_q16) >> 16
    x3 = (x2 * x_q16) >> 16
    # Note: for x < -2.5, this goes strictly negative!
    return one + x_q16 + (x2 >> 1) + (x3 // 6)


# --- Novel Algorithm 2: IntOnly-I-BERT-PolyGELU + Exact Integer ISQRT RMSNorm ---
def gelu_int_only_q16(x_q16: int) -> int:
    """Pure INT32 I-BERT 2nd-order polynomial GELU in Q16 fixed-point. Zero FP32 ops!"""
    # Compute z = x / sqrt(2) in Q16: 1/sqrt(2) * 65536 = 46341
    z = (x_q16 * 46341) >> 16
    sgn = -1 if z < 0 else 1
    az = -z if z < 0 else z
    # I-BERT erf approximation on [0, 1.769]: erf(az) ~= 1 - 0.2888 * (az - 1.769)^2
    # In Q16: b = round(1.769 * 65536) = 115933, a = round(0.2888 * 65536) = 18927
    B_Q16 = 115933
    A_Q16 = 18927
    ONE_Q16 = 65536
    if az >= B_Q16:
        erf_abs = ONE_Q16
    else:
        diff = B_Q16 - az
        diff2 = (diff * diff) >> 16
        erf_abs = ONE_Q16 - ((A_Q16 * diff2) >> 16)
        if erf_abs < 0:
            erf_abs = 0
        elif erf_abs > ONE_Q16:
            erf_abs = ONE_Q16
    erf_z = sgn * erf_abs
    # GELU(x) = x * (1 + erf(z)) / 2
    return (x_q16 * (ONE_Q16 + erf_z)) >> 17


def isqrt_newton_int(n: int) -> int:
    """Exact bit-shift integer Newton-Raphson square root returning floor(sqrt(n)). Zero FP ops!"""
    if n <= 0:
        return 0
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


def rmsnorm_int_only_q16(xs_q16: List[int]) -> List[int]:
    """Pure INT64/INT32 RMSNorm using exact integer Newton-Raphson isqrt. Zero FP32 ops!"""
    d = len(xs_q16)
    sum_sq = sum(x * x for x in xs_q16)
    mean_sq = sum_sq // d
    # rms_q16 = floor(sqrt(mean_sq)) since xs_q16 is Q16 -> mean_sq is Q32 -> sqrt is Q16
    rms_q16 = max(1, isqrt_newton_int(mean_sq))
    return [(x << 16) // rms_q16 for x in xs_q16]


@dataclass(frozen=True)
class EdgeNpuNonlinUnit:
    name: str
    area_um2: float
    energy_pj_per_vec64: float
    fp32_units_required: int


EDGE_NPU_MODELS = {
    "Pure-INT32-LUT256-NPU": EdgeNpuNonlinUnit("Pure-INT32-LUT256-NPU", area_um2=1450.0, energy_pj_per_vec64=4.8, fp32_units_required=0),
    "Hybrid-INT8-FP32-VecUnit": EdgeNpuNonlinUnit("Hybrid-INT8-FP32-VecUnit", area_um2=6800.0, energy_pj_per_vec64=20.4, fp32_units_required=16),
}


def run_nonlin_accuracy_suite(seed: int = 2026) -> dict:
    """Deterministic accuracy audit for Softmax, GELU, RMSNorm, and Dead Ends D1 & D2."""
    rng = random.Random(seed)
    scale_q16 = int(round(0.05 * 65536))  # s = 0.05 -> supports logits in [-32, +32] with INT10

    max_err_lut256 = 0.0
    max_err_direct_d1 = 0.0
    for _ in range(50):
        # Sharp attention logits with competing top peaks separated by ~0.10..0.20 + tail down to -30
        q_logits = [rng.randint(-600, -100) for _ in range(30)] + [0, -3]
        xs = [q * (scale_q16 / 65536.0) for q in q_logits]
        gt = softmax_fp64(xs)
        p_lut = [p / 65536.0 for p in softmax_int_only_lut256(q_logits, scale_q16)]
        p_d1 = [p / 65536.0 for p in softmax_direct_unreduced_lut256(q_logits, scale_q16)]
        max_err_lut256 = max(max_err_lut256, max(abs(a - b) for a, b in zip(p_lut, gt)))
        max_err_direct_d1 = max(max_err_direct_d1, max(abs(a - b) for a, b in zip(p_d1, gt)))

    # Dead End D2: Taylor3 at x = -4.0
    taylor_at_neg4 = exp_fixed_taylor3_unclamped_q16(-4 * 65536) / 65536.0

    # GELU max error on [-4, 4]
    max_err_gelu = 0.0
    for i in range(-400, 401):
        x = i * 0.01
        xq = int(round(x * 65536))
        got = gelu_int_only_q16(xq) / 65536.0
        max_err_gelu = max(max_err_gelu, abs(got - gelu_fp64(x)))

    # RMSNorm max error across 30 random vectors
    max_err_rms = 0.0
    for _ in range(30):
        xs = [rng.gauss(0.0, 2.0) for _ in range(64)]
        xq = [int(round(x * 65536)) for x in xs]
        gt = rmsnorm_fp64([v / 65536.0 for v in xq])
        got = [v / 65536.0 for v in rmsnorm_int_only_q16(xq)]
        max_err_rms = max(max_err_rms, max(abs(a - b) for a, b in zip(got, gt)))

    return {
        "softmax_lut256_max_err": max_err_lut256,
        "softmax_direct_d1_max_err": max_err_direct_d1,
        "taylor3_at_neg4": taylor_at_neg4,
        "gelu_int_max_err": max_err_gelu,
        "rmsnorm_int_max_err": max_err_rms,
    }
