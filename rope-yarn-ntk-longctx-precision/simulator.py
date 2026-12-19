"""
YaRN / NTK-Scaled RoPE Numerical Stability & Phase-Aliasing Simulator (1M–10M Context).

Implements:
  1. Exact FP64 modular-reduced RoPE reference (`exact_fp64_rope_angles`).
  2. Exact IEEE-754 BF16 round-to-nearest-even emulator (`to_bf16`) and FP16 cast.
  3. Novel Algorithm 1: `Mod2Pi-Compensated-RoPE` — Cody-Waite two-word / FP64
     modular `2*pi` range reduction BEFORE trigonometric evaluation, eliminating
     position-index mantissa collapse at 1M–10M tokens while outputting standard
     BF16/FP16 `(cos, sin)` with zero KV-cache memory overhead.
  4. Novel Algorithm 2: `YaRN-Ramp-MixedPrec-RoPE` — YaRN smooth wavelength-band
     ramp (`gamma(r)`) + attention temperature compensation (`sqrt(1/t) = 0.1*ln(s) + 1`)
     fused with exact modular phase reduction, preserving high-frequency local
     phase resolution at 128x–256x context scaling (1M–10M tokens).
  5. Falsified Baseline 1: `Naive-BF16-FP16-RoPE` — Direct BF16/FP16 position-angle
     multiplication (`m * omega_i`); FP16 overflows to Inf/NaN at `m >= 65,536`,
     BF16 collapses 8,192 consecutive tokens at 1M (65,536 at 10M) to 1 angle.
  6. Falsified Baseline 2: `Naive-FP32-Unreduced-RoPE` — Direct `float32(m) * float32(omega_i)`
     without modular `2*pi` range reduction; loses ~23.3 bits of mantissa at 10M,
     producing `>0.4` rad phase error on high-frequency dims.
  7. Falsified Baseline 3: `Uniform-PI-NoRamp-RoPE` — Uniform linear position
     interpolation (`omega_i / s`) across all dimensions, collapsing high-frequency
     local angular separation by factor `s` (128x at 1M).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

TWO_PI = 2.0 * math.pi


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 BF16 round-to-nearest-even via uint32 bit manipulation."""
    arr = np.asarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32)
    # Round-to-nearest-even on lower 16 bits
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaNs/Infs
    is_nan_or_inf = (u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    rounded = np.where(is_nan_or_inf, u32, (u32 + rounding_bias) & np.uint32(0xFFFF0000))
    return rounded.view(np.float32)


def rope_inv_freq_base(d_h: int, base: float = 500000.0) -> np.ndarray:
    """Standard RoPE inverse frequencies omega_i = base^(-2i / d_h) in FP64."""
    idx = np.arange(0, d_h, 2, dtype=np.float64)
    return base ** (-idx / d_h)


def yarn_inv_freq_and_temp(
    d_h: int,
    scale: float,
    orig_max_pos: int = 8192,
    base: float = 500000.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Novel Algorithm 2 helper: YaRN frequency-band ramp + temperature factor.

    For each frequency pair i:
      r(i) = orig_max_pos / (2 * pi / omega_i)  (number of rotations in orig_max_pos)
      gamma(r) = clamp((r - beta_slow) / (beta_fast - beta_slow), 0, 1)
      omega_yarn = (1 - gamma) * (omega_i / scale) + gamma * omega_i
    Attention logit temperature scale: sqrt(1/t) = 0.1 * ln(scale) + 1.0
    """
    omega = rope_inv_freq_base(d_h, base=base)
    wavelengths = TWO_PI / omega
    r = orig_max_pos / wavelengths
    gamma = np.clip((r - beta_slow) / (beta_fast - beta_slow), 0.0, 1.0)
    omega_yarn = (1.0 - gamma) * (omega / scale) + gamma * omega
    mscale = 0.1 * math.log(max(scale, 1.0)) + 1.0
    return omega_yarn, mscale


def uniform_pi_inv_freq(d_h: int, scale: float, base: float = 500000.0) -> np.ndarray:
    """Falsified Baseline 3: Uniform linear Position Interpolation (PI)."""
    return rope_inv_freq_base(d_h, base=base) / scale


def exact_fp64_rope_cos_sin(
    positions: np.ndarray, inv_freq: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP64 modular-reduced (cos, sin) reference."""
    pos64 = np.asarray(positions, dtype=np.float64)[:, None]
    freq64 = np.asarray(inv_freq, dtype=np.float64)[None, :]
    # Exact high-precision modular reduction before sin/cos
    theta = np.remainder(pos64 * freq64, TWO_PI)
    return np.cos(theta), np.sin(theta)


def mod2pi_compensated_rope(
    positions: np.ndarray,
    inv_freq: np.ndarray,
    output_dtype: str = "fp32",
) -> Tuple[np.ndarray, np.ndarray]:
    """Novel Algorithm 1: Cody-Waite / FP64 modular 2*pi phase-reduced RoPE.

    Performs exact two-word Cody-Waite modular reduction `theta_red = m*w - k*(C1 + C2)`
    in FP64 (equivalent to double-FP32 on GPU without FP64 throughput penalty),
    evaluates sin/cos on `[0, 2*pi)`, and optionally casts final `(cos, sin)` to
    BF16/FP32 for zero KV-cache memory overhead.
    """
    # Cody-Waite split of 2*pi into exact high word C1 (24-bit representable) + residual C2
    c1 = np.float64(np.float32(TWO_PI))
    c2 = TWO_PI - c1

    pos64 = np.asarray(positions, dtype=np.float64)[:, None]
    freq64 = np.asarray(inv_freq, dtype=np.float64)[None, :]
    raw = pos64 * freq64
    k = np.floor(raw / TWO_PI)
    # Two-step Cody-Waite compensated remainder
    theta_red = (raw - k * c1) - k * c2
    cos_v = np.cos(theta_red)
    sin_v = np.sin(theta_red)

    if output_dtype == "fp64":
        return cos_v, sin_v
    if output_dtype == "fp32":
        return cos_v.astype(np.float32).astype(np.float64), sin_v.astype(np.float32).astype(np.float64)
    if output_dtype == "bf16":
        return to_bf16(cos_v).astype(np.float64), to_bf16(sin_v).astype(np.float64)
    raise ValueError(f"Unsupported output_dtype: {output_dtype}")


def naive_bf16_rope(
    positions: np.ndarray, inv_freq: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Falsified Baseline 1a: Naive BF16 position-angle multiplication."""
    pos_bf = to_bf16(positions)[:, None]
    freq_bf = to_bf16(inv_freq)[None, :]
    theta_bf = to_bf16(pos_bf * freq_bf)
    return to_bf16(np.cos(theta_bf)).astype(np.float64), to_bf16(np.sin(theta_bf)).astype(np.float64)


def naive_fp16_rope(
    positions: np.ndarray, inv_freq: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Falsified Baseline 1b: Naive FP16 position-angle multiplication (overflows >= 65536)."""
    with np.errstate(over="ignore", invalid="ignore"):
        pos_f16 = np.asarray(positions, dtype=np.float16)[:, None]
        freq_f16 = np.asarray(inv_freq, dtype=np.float16)[None, :]
        theta_f16 = pos_f16 * freq_f16
        c = np.cos(theta_f16).astype(np.float64)
        s = np.sin(theta_f16).astype(np.float64)
    return c, s


def naive_fp32_unreduced_rope(
    positions: np.ndarray, inv_freq: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Falsified Baseline 2: Naive FP32 `sin/cos(float32(m) * float32(omega_i))` without mod 2*pi."""
    pos_f32 = np.asarray(positions, dtype=np.float32)[:, None]
    freq_f32 = np.asarray(inv_freq, dtype=np.float32)[None, :]
    theta_f32 = pos_f32 * freq_f32
    return np.cos(theta_f32).astype(np.float64), np.sin(theta_f32).astype(np.float64)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply 2D rotary pairs to x of shape (N, d_h) using cos, sin of shape (N, d_h/2)."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out = np.empty_like(x, dtype=np.float64)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


def measure_phase_aliasing_and_invariance(
    base_pos: int,
    window: int = 128,
    d_h: int = 128,
    scale: float = 128.0,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate phase error, unique-angle collapse, and relative-position dot-product invariance."""
    rng = np.random.default_rng(seed)
    positions = np.arange(base_pos, base_pos + window, dtype=np.int64)
    inv_freq, mscale = yarn_inv_freq_and_temp(d_h=d_h, scale=scale)
    inv_freq_pi = uniform_pi_inv_freq(d_h=d_h, scale=scale)

    cos_ref, sin_ref = exact_fp64_rope_cos_sin(positions, inv_freq)
    cos_cw64, sin_cw64 = mod2pi_compensated_rope(positions, inv_freq, output_dtype="fp64")
    cos_cw32, sin_cw32 = mod2pi_compensated_rope(positions, inv_freq, output_dtype="fp32")
    cos_cwbf, sin_cwbf = mod2pi_compensated_rope(positions, inv_freq, output_dtype="bf16")

    cos_bf, sin_bf = naive_bf16_rope(positions, inv_freq)
    cos_f16, sin_f16 = naive_fp16_rope(positions, inv_freq)
    cos_f32, sin_f32 = naive_fp32_unreduced_rope(positions, inv_freq)

    # Rotation-vector L2 errors on highest-frequency dim (dim 0, omega=1.0)
    def max_rot_err(c: np.ndarray, s: np.ndarray) -> float:
        return float(np.max(np.sqrt((c - cos_ref) ** 2 + (s - sin_ref) ** 2)))

    cw64_err = max_rot_err(cos_cw64, sin_cw64)
    cw32_err = max_rot_err(cos_cw32, sin_cw32)
    cwbf_err = max_rot_err(cos_cwbf, sin_cwbf)
    bf_err = max_rot_err(cos_bf, sin_bf)
    f32_err = max_rot_err(cos_f32, sin_f32)
    fp16_nan_frac = float(np.mean(~np.isfinite(cos_f16)))

    # Phase aliasing count: how many distinct (cos, sin) values exist on dim 0 across `window` adjacent tokens?
    unique_cwbf = len(set(zip(cos_cwbf[:, 0].tolist(), sin_cwbf[:, 0].tolist())))
    unique_naive_bf = len(set(zip(cos_bf[:, 0].tolist(), sin_bf[:, 0].tolist())))

    # Relative-position inner-product invariance test:
    # <R(m)q, R(n)k> should equal <q, R(n-m)k> for offset d = n - m = 17
    q = rng.standard_normal((1, d_h))
    k = rng.standard_normal((1, d_h))
    d_off = 17
    c_off, s_off = exact_fp64_rope_cos_sin(np.array([d_off]), inv_freq)
    exact_rel_dot = float(np.sum(q * apply_rope(k, c_off, s_off)))

    def rel_dot_err(c: np.ndarray, s: np.ndarray) -> float:
        qm = apply_rope(q, c[0:1], s[0:1])
        kn = apply_rope(k, c[d_off:d_off + 1], s[d_off:d_off + 1])
        return abs(float(np.sum(qm * kn)) - exact_rel_dot)

    # High-frequency local angular separation: YaRN vs Uniform-PI
    yarn_local_step = float(inv_freq[0])
    pi_local_step = float(inv_freq_pi[0])

    return {
        "cw64_max_rot_err": cw64_err,
        "cw32_max_rot_err": cw32_err,
        "cwbf_max_rot_err": cwbf_err,
        "naive_bf16_max_rot_err": bf_err,
        "naive_fp32_max_rot_err": f32_err,
        "naive_fp16_nan_frac": fp16_nan_frac,
        "unique_angles_cwbf": float(unique_cwbf),
        "unique_angles_naive_bf16": float(unique_naive_bf),
        "rel_dot_err_cw64": rel_dot_err(cos_cw64, sin_cw64),
        "rel_dot_err_cw32": rel_dot_err(cos_cw32, sin_cw32),
        "rel_dot_err_naive_f32": rel_dot_err(cos_f32, sin_f32),
        "rel_dot_err_naive_bf16": rel_dot_err(cos_bf, sin_bf),
        "yarn_local_step_rad": yarn_local_step,
        "pi_local_step_rad": pi_local_step,
        "yarn_vs_pi_local_sep_ratio": yarn_local_step / pi_local_step,
        "yarn_mscale": mscale,
    }
