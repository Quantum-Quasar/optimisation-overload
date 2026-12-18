"""
lean4-ieee754-fp-bounds/fp_model.py

Bit-exact IEEE-754 / OCP low-precision floating-point codecs (FP32, BF16,
FP8-E4M3FN, FP8-E5M2, FP4-E2M1), exact Fraction/dyadic decoder mirroring
`proofs.lean`, Stochastic Rounding (SR) engine, Higham dot-product simulator,
and concrete dead-end falsification benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class FPFormatSpec:
    name: str
    ebits: int
    mbits: int
    bias: int
    max_raw_exp: int
    max_top_mant: int
    has_inf: bool

    @property
    def total_bits(self) -> int:
        return 1 + self.ebits + self.mbits

    @property
    def precision(self) -> int:
        return self.mbits + 1

    @property
    def unit_roundoff(self) -> Fraction:
        return Fraction(1, 1 << self.precision)

    @property
    def min_sub_exp(self) -> int:
        return 1 - self.bias - self.mbits

    def decode_code(self, code: int) -> Optional[Fraction]:
        """Exact dyadic decoding mirroring Lean `decodeDyadic`.
        Returns None for NaN or Inf (distinguished via `classify_code`).
        """
        cls = self.classify_code(code)
        if cls in ("nan", "inf"):
            return None
        sign = (code >> (self.ebits + self.mbits)) & 1
        exp_raw = (code >> self.mbits) & ((1 << self.ebits) - 1)
        mant = code & ((1 << self.mbits) - 1)
        if exp_raw == 0:
            mag = mant
            exp = 1 - self.bias - self.mbits
        else:
            mag = (1 << self.mbits) + mant
            exp = exp_raw - self.bias - self.mbits
        if exp >= 0:
            val = Fraction(mag << exp, 1)
        else:
            val = Fraction(mag, 1 << (-exp))
        return -val if sign else val

    def classify_code(self, code: int) -> str:
        """Classify raw bit pattern as 'zero', 'subnormal', 'normal', 'inf', or 'nan'."""
        exp_mask = (1 << self.ebits) - 1
        mant_mask = (1 << self.mbits) - 1
        exp_raw = (code >> self.mbits) & exp_mask
        mant = code & mant_mask
        if self.has_inf:
            if exp_raw == exp_mask:
                return "inf" if mant == 0 else "nan"
        else:
            # E4M3FN: only exp_raw == max_raw_exp and mant > max_top_mant is NaN
            if exp_raw > self.max_raw_exp or (
                exp_raw == self.max_raw_exp and mant > self.max_top_mant
            ):
                return "nan"
        if exp_raw == 0:
            return "zero" if mant == 0 else "subnormal"
        return "normal"

    def all_finite_sorted_nonneg(self) -> List[Fraction]:
        """Return all unique non-negative finite representable dyadic values sorted ascending."""
        vals = set()
        for code in range(1 << self.total_bits):
            v = self.decode_code(code)
            if v is not None and v >= 0:
                vals.add(v)
        return sorted(vals)

    def all_finite_sorted(self) -> np.ndarray:
        """Return all unique finite representable float64 values sorted ascending."""
        pos = [float(v) for v in self.all_finite_sorted_nonneg()]
        neg = [-v for v in reversed(pos) if v > 0.0]
        return np.array(neg + pos, dtype=np.float64)


FMT_E4M3 = FPFormatSpec("FP8-E4M3FN", 4, 3, 7, 15, 6, has_inf=False)
FMT_E5M2 = FPFormatSpec("FP8-E5M2", 5, 2, 15, 30, 3, has_inf=True)
FMT_FP4 = FPFormatSpec("FP4-E2M1", 2, 1, 1, 3, 1, has_inf=False)
FMT_BF16 = FPFormatSpec("BF16", 8, 7, 127, 254, 127, has_inf=True)
FMT_FP32 = FPFormatSpec("FP32", 8, 23, 127, 254, 8388607, has_inf=True)


def float_to_bf16_bits_rtne(x: float) -> int:
    """Exact IEEE-754 round-to-nearest-even from float32 to BF16 16-bit integer."""
    f32_bits = struct.unpack(">I", struct.pack(">f", float(x)))[0]
    exp = (f32_bits >> 23) & 0xFF
    if exp == 0xFF:
        # Inf or NaN
        return (f32_bits >> 16) & 0xFFFF
    # Round-to-nearest-even on lower 16 bits
    lsb = (f32_bits >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    rounded = f32_bits + rounding_bias
    return (rounded >> 16) & 0xFFFF


def bf16_bits_to_float(bits: int) -> float:
    """Exact decode of 16-bit BF16 integer to Python float."""
    f32_bits = (bits & 0xFFFF) << 16
    return struct.unpack(">f", struct.pack(">I", f32_bits))[0]


def round_bf16_rtne(x: float) -> float:
    return bf16_bits_to_float(float_to_bf16_bits_rtne(x))


def round_bf16_rtne_vec(arr: np.ndarray) -> np.ndarray:
    """Vectorized bit-exact BF16 round-to-nearest-even."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).astype(np.float64)


def round_bf16_sr_scalar(x: float, rng: np.random.Generator) -> float:
    """Exact stochastic rounding of a finite float to adjacent BF16 grid points."""
    if x == 0.0:
        return 0.0
    sign = -1.0 if x < 0.0 else 1.0
    ax = abs(float(x))
    f32_bits = struct.unpack(">I", struct.pack(">f", ax))[0]
    lo_bits = (f32_bits >> 16) & 0xFFFF
    lo = bf16_bits_to_float(lo_bits)
    if lo == ax:
        return sign * lo
    hi = bf16_bits_to_float(lo_bits + 1)
    p = (ax - lo) / (hi - lo)
    chosen = hi if rng.random() < p else lo
    return sign * chosen


def quantize_grid_rtne(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Round-to-nearest (ties to lower/even) onto a sorted 1D finite grid."""
    x_arr = np.asarray(x, dtype=np.float64)
    idx = np.searchsorted(grid, x_arr, side="left")
    idx_hi = np.clip(idx, 0, len(grid) - 1)
    idx_lo = np.clip(idx - 1, 0, len(grid) - 1)
    q0 = grid[idx_lo]
    q1 = grid[idx_hi]
    d0 = np.abs(x_arr - q0)
    d1 = np.abs(q1 - x_arr)
    return np.where(d0 <= d1, q0, q1)


def quantize_grid_sr(
    x: np.ndarray, grid: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Adjacent-bracket stochastic rounding onto a sorted 1D finite grid."""
    x_arr = np.clip(np.asarray(x, dtype=np.float64), grid[0], grid[-1])
    idx = np.searchsorted(grid, x_arr, side="right")
    idx_hi = np.clip(idx, 0, len(grid) - 1)
    idx_lo = np.clip(idx - 1, 0, len(grid) - 1)
    q0 = grid[idx_lo]
    q1 = grid[idx_hi]
    span = q1 - q0
    p = np.where(span > 0.0, (x_arr - q0) / np.where(span > 0.0, span, 1.0), 0.0)
    u = rng.random(size=x_arr.shape)
    return np.where(u < p, q1, q0)


def exhaustive_audit_small_format(fmt: FPFormatSpec) -> Dict[str, object]:
    """Exhaustively audit all 2^(total_bits) bit patterns of FP8/FP4 formats."""
    total = 1 << fmt.total_bits
    counts = {"zero": 0, "subnormal": 0, "normal": 0, "inf": 0, "nan": 0}
    pos_sub: List[Fraction] = []
    pos_norm: List[Fraction] = []
    for code in range(total):
        cls = fmt.classify_code(code)
        counts[cls] += 1
        val = fmt.decode_code(code)
        if val is not None and val > 0:
            if cls == "subnormal":
                pos_sub.append(val)
            elif cls == "normal":
                pos_norm.append(val)

    min_sub = min(pos_sub)
    max_sub = max(pos_sub)
    min_norm = min(pos_norm)
    max_norm = max(pos_norm)
    # Check subnormal-normal continuity: min_norm - max_sub == min_sub
    continuity_ok = (min_norm - max_sub) == min_sub

    # Dense RTNE relative error audit across normal & subnormal intervals
    grid = fmt.all_finite_sorted()
    pos_grid = np.array([float(v) for v in fmt.all_finite_sorted_nonneg()], dtype=np.float64)
    # Test 17 interior points per adjacent pair
    max_norm_rel_err = 0.0
    max_sub_abs_err = 0.0
    min_norm_f = float(min_norm)
    for q0, q1 in zip(pos_grid[:-1], pos_grid[1:]):
        pts = np.linspace(q0, q1, 19)
        q = quantize_grid_rtne(pts, grid)
        errs = np.abs(q - pts)
        if q0 >= min_norm_f:
            rel = errs / pts
            max_norm_rel_err = max(max_norm_rel_err, float(np.max(rel)))
        else:
            max_sub_abs_err = max(max_sub_abs_err, float(np.max(errs)))

    return {
        "name": fmt.name,
        "total_codes": total,
        "finite_codes": counts["zero"] + counts["subnormal"] + counts["normal"],
        "counts": counts,
        "min_sub": min_sub,
        "max_sub": max_sub,
        "min_norm": min_norm,
        "max_finite": max_norm,
        "dyn_range": max_norm / min_sub,
        "continuity_ok": continuity_ok,
        "unit_roundoff": float(fmt.unit_roundoff),
        "max_norm_rel_err": max_norm_rel_err,
        "max_sub_abs_err": max_sub_abs_err,
        "min_sub_half": float(min_sub) / 2.0,
    }


def run_sr_monte_carlo(
    fmt: FPFormatSpec, x_val: float, n_samples: int = 200_000, seed: int = 42
) -> Dict[str, float]:
    """Monte Carlo verification of SR unbiasedness and exact variance bound."""
    rng = np.random.default_rng(seed)
    grid = fmt.all_finite_sorted()
    idx = int(np.searchsorted(grid, x_val, side="right"))
    q0 = float(grid[idx - 1])
    q1 = float(grid[idx])
    delta = q1 - q0
    samples = quantize_grid_sr(np.full(n_samples, x_val, dtype=np.float64), grid, rng)
    emp_mean = float(np.mean(samples))
    emp_var = float(np.var(samples))
    exact_var = (x_val - q0) * (q1 - x_val)
    var_bound = (delta * delta) / 4.0
    return {
        "x": x_val,
        "q0": q0,
        "q1": q1,
        "delta": delta,
        "emp_mean": emp_mean,
        "abs_bias": abs(emp_mean - x_val),
        "emp_var": emp_var,
        "exact_var": exact_var,
        "var_bound": var_bound,
    }


def higham_dot_product_benchmark(K: int, seed: int = 42) -> Dict[str, float]:
    """Compare FP64 exact, FP32 accumulation, and BF16 sequential accumulation
    on both positive-summand (swamping) and Gaussian inner products of length K.
    """
    rng = np.random.default_rng(seed + K)
    # 1. Positive constant/near-constant inner product (worst-case swamping)
    a_pos = np.ones(K, dtype=np.float32)
    b_pos = np.ones(K, dtype=np.float32)
    exact_pos = float(np.dot(a_pos.astype(np.float64), b_pos.astype(np.float64)))
    fp32_pos = float(np.float32(0.0))
    bf16_pos = 0.0
    for i in range(K):
        prod32 = np.float32(a_pos[i]) * np.float32(b_pos[i])
        fp32_pos = float(np.float32(fp32_pos) + prod32)
        bf16_pos = round_bf16_rtne(bf16_pos + round_bf16_rtne(float(prod32)))

    # 2. Well-conditioned Gaussian inner product with positive bias (typical attention/MLP)
    a_g = (rng.standard_normal(K) + 0.5).astype(np.float32)
    b_g = (rng.standard_normal(K) + 0.5).astype(np.float32)
    a_g_bf16 = round_bf16_rtne_vec(a_g)
    b_g_bf16 = round_bf16_rtne_vec(b_g)
    exact_g = float(np.dot(a_g_bf16, b_g_bf16))
    abs_sum_g = float(np.sum(np.abs(a_g_bf16 * b_g_bf16)))

    fp32_g = np.float32(0.0)
    bf16_g = 0.0
    for i in range(K):
        p32 = np.float32(a_g_bf16[i]) * np.float32(b_g_bf16[i])
        fp32_g = np.float32(fp32_g + p32)
        bf16_g = round_bf16_rtne(bf16_g + round_bf16_rtne(float(p32)))

    u_fp32 = 2.0 ** (-24)
    gamma_fp32 = (K * u_fp32) / (1.0 - K * u_fp32)
    return {
        "K": K,
        "pos_exact": exact_pos,
        "pos_fp32": fp32_pos,
        "pos_bf16": bf16_pos,
        "pos_bf16_rel_err": abs(bf16_pos - exact_pos) / exact_pos,
        "pos_fp32_rel_err": abs(fp32_pos - exact_pos) / exact_pos,
        "gauss_exact": exact_g,
        "gauss_abs_sum": abs_sum_g,
        "gauss_fp32_err": abs(float(fp32_g) - exact_g),
        "gauss_bf16_err": abs(bf16_g - exact_g),
        "gauss_fp32_cond_rel": abs(float(fp32_g) - exact_g) / abs_sum_g,
        "gauss_bf16_cond_rel": abs(bf16_g - exact_g) / abs_sum_g,
        "higham_gamma_fp32": gamma_fp32,
    }


def falsify_rtne_stagnation(
    w0: float = 1.0, step: float = 0.001, n_steps: int = 1000, seed: int = 42
) -> Dict[str, float]:
    """Dead End 2: Deterministic BF16 RTNE stagnation when |eta * g| < Delta / 2.
    At w0 = 1.0, BF16 ULP Delta = 2^-7 = 0.0078125, so Delta/2 = 0.00390625.
    A gradient step of 0.001 (< Delta/2) is 100% annihilated by RTNE over 1000 steps,
    while Stochastic Rounding converges cleanly to w0 + 1000 * 0.001 = 2.0.
    """
    rng = np.random.default_rng(seed)
    w_rtne = round_bf16_rtne(w0)
    w_sr = round_bf16_rtne(w0)
    for _ in range(n_steps):
        w_rtne = round_bf16_rtne(w_rtne + step)
        w_sr = round_bf16_sr_scalar(w_sr + step, rng)
    target = w0 + n_steps * step
    return {
        "w0": w0,
        "step": step,
        "n_steps": n_steps,
        "bf16_half_ulp": 2.0 ** (-8),
        "target": target,
        "w_rtne_final": w_rtne,
        "rtne_total_movement": abs(w_rtne - w0),
        "w_sr_final": w_sr,
        "sr_abs_err": abs(w_sr - target),
    }


def falsify_naive_fixed_point_int8(seed: int = 42) -> Dict[str, float]:
    """Dead End 3: Naive global fixed-point INT8 (dynamic range 127x) vs
    FP8-E4M3FN (229,376x) and FP8-E5M2 (3.758e9x) on a 5-decade gradient tensor
    (10^-3 .. 10^2).
    """
    rng = np.random.default_rng(seed)
    # 5-decade log-uniform magnitudes across 10^-3 .. 10^2 (ratio = 10^5 >> 127)
    log_mags = rng.uniform(-3.0, 2.0, size=10_000)
    signs = rng.choice([-1.0, 1.0], size=10_000)
    x = signs * (10.0 ** log_mags)

    # Optimal-amax global INT8 scaling: s = max(|x|) / 127
    s_int8 = np.max(np.abs(x)) / 127.0
    q_int8 = np.clip(np.round(x / s_int8), -127, 127) * s_int8
    int8_underflow_pct = float(np.mean(q_int8 == 0.0) * 100.0)
    int8_sqnr_db = float(
        10.0 * np.log10(np.sum(x * x) / max(np.sum((x - q_int8) ** 2), 1e-30))
    )
    # Small-tail (< 1e-1) SQNR for INT8
    small_mask = np.abs(x) < 1e-1
    int8_small_zero_pct = float(np.mean(q_int8[small_mask] == 0.0) * 100.0)

    # FP8-E4M3FN & FP8-E5M2 (no scaling needed at all for 10^-3..10^2!)
    grid_e4m3 = FMT_E4M3.all_finite_sorted()
    grid_e5m2 = FMT_E5M2.all_finite_sorted()
    q_e4m3 = quantize_grid_rtne(x, grid_e4m3)
    q_e5m2 = quantize_grid_rtne(x, grid_e5m2)
    e4m3_underflow_pct = float(np.mean(q_e4m3 == 0.0) * 100.0)
    e5m2_underflow_pct = float(np.mean(q_e5m2 == 0.0) * 100.0)
    e4m3_sqnr_db = float(
        10.0 * np.log10(np.sum(x * x) / max(np.sum((x - q_e4m3) ** 2), 1e-30))
    )
    e5m2_sqnr_db = float(
        10.0 * np.log10(np.sum(x * x) / max(np.sum((x - q_e5m2) ** 2), 1e-30))
    )
    return {
        "int8_underflow_pct": int8_underflow_pct,
        "int8_small_tail_zero_pct": int8_small_zero_pct,
        "int8_sqnr_db": int8_sqnr_db,
        "e4m3_underflow_pct": e4m3_underflow_pct,
        "e4m3_sqnr_db": e4m3_sqnr_db,
        "e5m2_underflow_pct": e5m2_underflow_pct,
        "e5m2_sqnr_db": e5m2_sqnr_db,
    }
