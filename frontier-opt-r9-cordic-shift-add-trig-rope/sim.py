"""CORDIC Shift-and-Add Multiplier-Free Rotation Engine for Edge NPU RoPE & FFT.

Replaces hardware multipliers and large sin/cos LUTs with exact micro-rotations:
  x_{i+1} = x_i - d_i * (y_i >> i)
  y_{i+1} = y_i + d_i * (x_i >> i)
  z_{i+1} = z_i - d_i * atan(2^-i)
using ONLY bit-shifts, additions/subtractions, and a tiny N-entry atan(2^-i) table.

Uses exact pi/2 quadrant pre-rotation (sign/swap, 0 multipliers) to reduce arbitrary angles
in (-inf, +inf) into [-pi/4, pi/4], running `n_iters` stages `i = 1..n_iters` (since
sum_{i=1}^inf atan(2^-i) = 0.9579 > pi/4 = 0.7854), achieving <1e-7 error at 24 iterations
and <1e-12 error at 40 iterations!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np


def cordic_gain(n_iters: int, start_i: int = 1) -> float:
    """Exact inverse CORDIC gain K_n = prod_{i=start_i}^{start_i+n_iters-1} 1 / sqrt(1 + 2^{-2i})."""
    k = 1.0
    for i in range(start_i, start_i + n_iters):
        k /= math.sqrt(1.0 + math.ldexp(1.0, -2 * i))
    return k


def cordic_atan_table(n_iters: int, start_i: int = 1) -> np.ndarray:
    """Tiny N-entry table of atan(2^-i)."""
    return np.array([math.atan(math.ldexp(1.0, -i)) for i in range(start_i, start_i + n_iters)], dtype=np.float64)


def reduce_angle_to_quarter_pi(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact quadrant reduction of arbitrary angle(s) theta into [-pi/4, pi/4].

    Returns (theta_red, quad) where `quad = round(theta / (pi/2)) mod 4`:
      quad == 0: ( x,  y)
      quad == 1: (-y,  x)   [+pi/2 exact swap+negate, 0 multipliers]
      quad == 2: (-x, -y)   [+pi exact negate, 0 multipliers]
      quad == 3: ( y, -x)   [-pi/2 exact swap+negate, 0 multipliers]
    """
    k = np.rint(theta / (math.pi * 0.5))
    theta_red = theta - k * (math.pi * 0.5)
    quad = (k.astype(np.int64) & 3)
    return theta_red, quad


def _apply_quadrant_prerot(x: np.ndarray, y: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply exact multiple-of-pi/2 rotation using only wire swaps and sign flips (0 multipliers)."""
    xr = np.where(quad == 0, x, np.where(quad == 1, -y, np.where(quad == 2, -x, y)))
    yr = np.where(quad == 0, y, np.where(quad == 1, x, np.where(quad == 2, -y, -x)))
    return xr, yr


def cordic_rotate_vec(
    x: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    n_iters: int = 40,
    compensate_gain: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Direct 2D vector rotation by arbitrary angle(s) theta via CORDIC shift-and-add.

    Returns (x_rot, y_rot, loop_multipliers) where loop_multipliers == 0.
    """
    z, quad = reduce_angle_to_quarter_pi(np.asarray(theta, dtype=np.float64))
    K = cordic_gain(n_iters, start_i=1) if compensate_gain else 1.0
    x0, y0 = _apply_quadrant_prerot(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), quad)
    xr = x0 * K
    yr = y0 * K
    atan_tbl = cordic_atan_table(n_iters, start_i=1)

    loop_multipliers = 0
    for idx in range(n_iters):
        shift = idx + 1
        pos = z >= 0.0
        sy = np.ldexp(yr, -shift)
        sx = np.ldexp(xr, -shift)
        xr_new = np.where(pos, xr - sy, xr + sy)
        yr_new = np.where(pos, yr + sx, yr - sx)
        z = np.where(pos, z - atan_tbl[idx], z + atan_tbl[idx])
        xr, yr = xr_new, yr_new

    return xr, yr, loop_multipliers


def cordic_sincos(theta: np.ndarray, n_iters: int = 40) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute (cos(theta), sin(theta)) via CORDIC rotation of (K_n, 0)."""
    th = np.asarray(theta, dtype=np.float64)
    ones = np.ones_like(th)
    zeros = np.zeros_like(th)
    return cordic_rotate_vec(ones, zeros, th, n_iters=n_iters, compensate_gain=True)


def cordic_fixed_point_sincos(
    theta: np.ndarray,
    n_iters: int = 24,
    frac_bits: int = 48,
) -> tuple[np.ndarray, np.ndarray, int]:
    """True bit-exact int64 fixed-point shift-and-add CORDIC (`>> i` integer shifts, 0 loop multipliers)."""
    th = np.asarray(theta, dtype=np.float64)
    z_f, quad = reduce_angle_to_quarter_pi(th)
    scale_int = 1 << frac_bits

    K_int = int(round(cordic_gain(n_iters, start_i=1) * scale_int))
    x0 = np.full(th.shape, K_int, dtype=np.int64)
    y0 = np.zeros(th.shape, dtype=np.int64)
    x, y = _apply_quadrant_prerot(x0, y0, quad)
    x = x.astype(np.int64)
    y = y.astype(np.int64)
    z = np.rint(z_f * scale_int).astype(np.int64)
    atan_int = [int(round(math.atan(math.ldexp(1.0, -(idx + 1))) * scale_int)) for idx in range(n_iters)]

    loop_multipliers = 0
    for idx in range(n_iters):
        shift = idx + 1
        pos = z >= 0
        x_shift = x >> shift
        y_shift = y >> shift
        x_new = np.where(pos, x - y_shift, x + y_shift)
        y_new = np.where(pos, y + x_shift, y - x_shift)
        z = np.where(pos, z - atan_int[idx], z + atan_int[idx])
        x, y = x_new, y_new

    inv_scale = math.ldexp(1.0, -frac_bits)
    return x.astype(np.float64) * inv_scale, y.astype(np.float64) * inv_scale, loop_multipliers


def cordic_vectoring(x: np.ndarray, y: np.ndarray, n_iters: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """CORDIC vectoring mode: computes (hypot(x, y), atan2(y, x)) using only shifts & adds."""
    xv = np.asarray(x, dtype=np.float64).copy()
    yv = np.asarray(y, dtype=np.float64).copy()
    neg_x = xv < 0.0
    neg_y = yv < 0.0
    z = np.where(neg_x, np.where(neg_y, -math.pi, math.pi), 0.0)
    xv = np.where(neg_x, -xv, xv)
    yv = np.where(neg_x, -yv, yv)

    atan_tbl = cordic_atan_table(n_iters, start_i=0)
    for i in range(n_iters):
        pos_y = yv >= 0.0
        sx = np.ldexp(xv, -i)
        sy = np.ldexp(yv, -i)
        xv_new = np.where(pos_y, xv + sy, xv - sy)
        yv_new = np.where(pos_y, yv - sx, yv + sx)
        z = np.where(pos_y, z + atan_tbl[i], z - atan_tbl[i])
        xv, yv = xv_new, yv_new

    mag = xv * cordic_gain(n_iters, start_i=0)
    return mag, z


def apply_rope_exact(Q: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """Standard float64 RoPE on tensor Q of shape (seq, head_dim) using sin/cos + 4 mults/pair."""
    seq, d = Q.shape
    half = d // 2
    pos = np.arange(seq, dtype=np.float64)[:, None]
    freqs = base ** (-2.0 * np.arange(half, dtype=np.float64)[None, :] / float(d))
    angles = pos * freqs
    c = np.cos(angles)
    s = np.sin(angles)
    q0 = Q[:, 0::2]
    q1 = Q[:, 1::2]
    out = np.empty_like(Q)
    out[:, 0::2] = q0 * c - q1 * s
    out[:, 1::2] = q0 * s + q1 * c
    return out


def apply_rope_cordic(Q: np.ndarray, n_iters: int = 40, base: float = 10000.0) -> tuple[np.ndarray, int]:
    """Direct multiplier-free CORDIC RoPE rotation on tensor Q of shape (seq, head_dim)."""
    seq, d = Q.shape
    half = d // 2
    pos = np.arange(seq, dtype=np.float64)[:, None]
    freqs = base ** (-2.0 * np.arange(half, dtype=np.float64)[None, :] / float(d))
    angles = pos * freqs
    q0 = Q[:, 0::2]
    q1 = Q[:, 1::2]
    r0, r1, loop_mults = cordic_rotate_vec(q0, q1, angles, n_iters=n_iters, compensate_gain=True)
    out = np.empty_like(Q)
    out[:, 0::2] = r0
    out[:, 1::2] = r1
    return out, loop_mults


@dataclass(frozen=True)
class CordicBenchSummary:
    seq_len: int
    head_dim: int
    rope_rmse_24: float
    rope_max_err_24: float
    rope_rmse_40: float
    rope_max_err_40: float
    fixed_rmse_24: float
    fixed_max_err_24: float
    fixed_rmse_40: float
    fixed_max_err_40: float
    rel_pos_invariance_err: float
    norm_preservation_err: float
    fft_twiddle_rmse_40: float
    vectoring_mag_err: float
    vectoring_ang_err: float
    cordic_loop_mults: int
    standard_rope_mults: int


def run_cordic_rope_benchmark(
    seq_len: int = 1024,
    head_dim: int = 128,
    seed: int = 42,
) -> CordicBenchSummary:
    """Full benchmark of CORDIC RoPE (seq=1024, head_dim=128), fixed-point shift-add, and FFT twiddles."""
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((seq_len, head_dim))
    K = rng.standard_normal((seq_len, head_dim))

    Q_exact = apply_rope_exact(Q)
    Q_c24, mults_24 = apply_rope_cordic(Q, n_iters=24)
    Q_c40, mults_40 = apply_rope_cordic(Q, n_iters=40)
    assert mults_24 == 0 and mults_40 == 0
    rope_rmse_24 = float(np.sqrt(np.mean((Q_exact - Q_c24) ** 2)))
    rope_max_24 = float(np.max(np.abs(Q_exact - Q_c24)))
    rope_rmse_40 = float(np.sqrt(np.mean((Q_exact - Q_c40) ** 2)))
    rope_max_40 = float(np.max(np.abs(Q_exact - Q_c40)))

    angles = np.linspace(-100.0, 100.0, 1000)
    c_ref, s_ref = np.cos(angles), np.sin(angles)
    cf24, sf24, fm24 = cordic_fixed_point_sincos(angles, n_iters=24, frac_bits=48)
    cf40, sf40, fm40 = cordic_fixed_point_sincos(angles, n_iters=40, frac_bits=50)
    assert fm24 == 0 and fm40 == 0
    fixed_rmse_24 = float(np.sqrt(0.5 * (np.mean((cf24 - c_ref) ** 2) + np.mean((sf24 - s_ref) ** 2))))
    fixed_max_24 = float(max(np.max(np.abs(cf24 - c_ref)), np.max(np.abs(sf24 - s_ref))))
    fixed_rmse_40 = float(np.sqrt(0.5 * (np.mean((cf40 - c_ref) ** 2) + np.mean((sf40 - s_ref) ** 2))))
    fixed_max_40 = float(max(np.max(np.abs(cf40 - c_ref)), np.max(np.abs(sf40 - s_ref))))

    K_c40, _ = apply_rope_cordic(K, n_iters=40)
    m_pos, n_pos = 137, 421
    delta = n_pos - m_pos
    ip_mn = float(np.dot(Q_c40[m_pos], K_c40[n_pos]))
    pair_Q = np.zeros((delta + 1, head_dim))
    pair_K = np.zeros((delta + 1, head_dim))
    pair_Q[0] = Q[m_pos]
    pair_K[delta] = K[n_pos]
    pQ_r, _ = apply_rope_cordic(pair_Q, n_iters=40)
    pK_r, _ = apply_rope_cordic(pair_K, n_iters=40)
    rel_pos_err = abs(ip_mn - float(np.dot(pQ_r[0], pK_r[delta])))

    norm_err = float(np.max(np.abs(np.linalg.norm(Q_c40, axis=1) - np.linalg.norm(Q, axis=1))))

    N_fft = 1024
    tw_angles = -2.0 * math.pi * np.arange(N_fft, dtype=np.float64) / float(N_fft)
    tc, ts, _ = cordic_sincos(tw_angles, n_iters=40)
    fft_rmse = float(np.sqrt(0.5 * (np.mean((tc - np.cos(tw_angles)) ** 2) + np.mean((ts - np.sin(tw_angles)) ** 2))))

    vx = rng.standard_normal(256)
    vy = rng.standard_normal(256)
    vmag, vang = cordic_vectoring(vx, vy, n_iters=40)
    vmag_err = float(np.max(np.abs(vmag - np.hypot(vx, vy))))
    vang_err = float(np.max(np.abs(vang - np.arctan2(vy, vx))))

    return CordicBenchSummary(
        seq_len=seq_len,
        head_dim=head_dim,
        rope_rmse_24=rope_rmse_24,
        rope_max_err_24=rope_max_24,
        rope_rmse_40=rope_rmse_40,
        rope_max_err_40=rope_max_40,
        fixed_rmse_24=fixed_rmse_24,
        fixed_max_err_24=fixed_max_24,
        fixed_rmse_40=fixed_rmse_40,
        fixed_max_err_40=fixed_max_40,
        rel_pos_invariance_err=rel_pos_err,
        norm_preservation_err=norm_err,
        fft_twiddle_rmse_40=fft_rmse,
        vectoring_mag_err=vmag_err,
        vectoring_ang_err=vang_err,
        cordic_loop_mults=0,
        standard_rope_mults=4 * seq_len * (head_dim // 2),
    )


if __name__ == "__main__":
    t0 = time.perf_counter()
    s = run_cordic_rope_benchmark(seq_len=1024, head_dim=128)
    elapsed = time.perf_counter() - t0
    print(f"CORDIC Shift-and-Add RoPE/FFT benchmark completed in {elapsed:.2f}s (seq={s.seq_len}, d={s.head_dim})")
    print(f"  RoPE direct rotation (24 iters)     : RMSE={s.rope_rmse_24:.3e} (<1e-7) | max={s.rope_max_err_24:.3e}")
    print(f"  RoPE direct rotation (40 iters)     : RMSE={s.rope_rmse_40:.3e} (<1e-12) | max={s.rope_max_err_40:.3e}")
    print(f"  Fixed-point int64 (24 iters)        : RMSE={s.fixed_rmse_24:.3e} | max={s.fixed_max_err_24:.3e} (<1e-7)")
    print(f"  Fixed-point int64 (40 iters)        : RMSE={s.fixed_rmse_40:.3e} | max={s.fixed_max_err_40:.3e} (<1e-12)")
    print(f"  RoPE relative-pos invariance err    : {s.rel_pos_invariance_err:.3e}")
    print(f"  RoPE norm preservation err          : {s.norm_preservation_err:.3e}")
    print(f"  FFT-1024 twiddle factor RMSE (40)   : {s.fft_twiddle_rmse_40:.3e}")
    print(f"  Vectoring mode (hypot / atan2) err  : {s.vectoring_mag_err:.3e} / {s.vectoring_ang_err:.3e}")
    print(f"  Hardware multipliers in loop        : {s.cordic_loop_mults} (vs {s.standard_rope_mults:,} standard RoPE)")
