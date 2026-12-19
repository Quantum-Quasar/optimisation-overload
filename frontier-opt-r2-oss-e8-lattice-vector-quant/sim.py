#!/usr/bin/env python3
"""Incoherence-Processed E8 Lattice Vector Quantization (QuIP# / llama.cpp IQ2_XXS).

Implements:
  1. Exact Conway-Sloane O(1) nearest-point E8 lattice decoder (`E8 = D8 U (D8 + 1/2)`).
  2. Exact E8 lattice membership verifier via scaled integer lattice `2*E8 subset Z^8`.
  3. Rate-constrained 2-bit/dim E8 lattice vector quantizer (spherical ball `||v||^2 <= 10`,
     containing 56,881 < 2^16 codewords => <= 1.975 bits/weight).
  4. Fast Walsh-Hadamard Transform (FWHT) + random +/-1 sign-flip incoherence preprocessing
     (`W' = H_L D_L W D_R H_R`, as in Cornell-RelaxML/quip-sharp).
  5. Controlled 2-bit/weight comparison against Scalar Uniform (min-max & optimal clip) and
     2-bit Scalar Lloyd-Max on both isotropic Gaussian and outlier-heavy weight matrices.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Conway-Sloane O(1) Nearest-Point E8 Lattice Decoder
# ---------------------------------------------------------------------------

def decode_d8(x: np.ndarray) -> np.ndarray:
    """Exact O(1)-per-vector Conway-Sloane nearest-point decoder for D_8.

    D_8 = {z in Z^8 : sum(z) is even}.
    Accepts array of shape (..., 8) and returns nearest points in D_8.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] != 8:
        raise ValueError(f"Expected last dimension 8, got {x.shape}")

    f = np.rint(x)
    # Parity of sum of integer coordinates
    parity = np.mod(np.sum(f, axis=-1).astype(np.int64), 2)
    odd_mask = parity != 0

    if not np.any(odd_mask):
        return f

    # For odd-sum vectors, flip the coordinate with maximum |x_i - f_i|
    # toward the second-nearest integer.
    diff = x - f
    worst_idx = np.argmax(np.abs(diff), axis=-1)

    g = f.copy()
    odd_indices = np.nonzero(odd_mask)
    w_idx = worst_idx[odd_indices]
    delta = diff[odd_indices + (w_idx,)]
    step = np.where(delta >= 0.0, 1.0, -1.0)
    g[odd_indices + (w_idx,)] += step
    return g


def decode_e8(x: np.ndarray) -> np.ndarray:
    """Exact O(1)-per-vector Conway-Sloane nearest-point decoder for E_8.

    E_8 = D_8 U (D_8 + 1/2).
    """
    x = np.asarray(x, dtype=np.float64)
    c0 = decode_d8(x)
    c1 = decode_d8(x - 0.5) + 0.5

    d0 = np.sum((x - c0) ** 2, axis=-1, keepdims=True)
    d1 = np.sum((x - c1) ** 2, axis=-1, keepdims=True)
    return np.where(d0 <= d1, c0, c1)


def is_e8_member(v: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Verify exact E_8 membership via scaled integer lattice 2*E_8 subset Z^8.

    A vector v in R^8 lies in E_8 iff u = 2*v satisfies:
      (1) u in Z^8,
      (2) all coordinates of u have identical parity (all even or all odd),
      (3) sum(u) === 0 (mod 4).
    """
    v = np.asarray(v, dtype=np.float64)
    if v.shape[-1] != 8:
        raise ValueError(f"Expected last dimension 8, got {v.shape}")

    u_float = 2.0 * v
    u_int = np.rint(u_float).astype(np.int64)
    is_int = np.all(np.abs(u_float - u_int) <= tol, axis=-1)

    parities = np.mod(u_int, 2)
    same_parity = np.all(parities == parities[..., :1], axis=-1)
    sum_mod4 = np.mod(np.sum(u_int, axis=-1), 4) == 0

    return is_int & same_parity & sum_mod4


# ---------------------------------------------------------------------------
# 2. Fast Walsh-Hadamard Transform (FWHT) & Random-Sign Incoherence (QuIP#)
# ---------------------------------------------------------------------------

def fwht_last_axis(x: np.ndarray) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform along the last axis.

    Requires last dimension n to be a power of 2. Orthogonal and symmetric:
    H^T = H and H^2 = I.
    """
    y = np.asarray(x, dtype=np.float64).copy()
    n = y.shape[-1]
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 dimension, got {n}")

    h = 1
    while h < n:
        y = y.reshape(*y.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :].copy()
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(*x.shape[:-1], n)
        h *= 2

    y /= math.sqrt(n)
    return y


def hadamard_incoherence_forward(
    W: np.ndarray, d_left: np.ndarray, d_right: np.ndarray
) -> np.ndarray:
    """Two-sided Randomized Hadamard Transform: W' = H_L D_L W D_R H_R."""
    scaled = (d_left[:, None] * W) * d_right[None, :]
    # Apply H_R along columns (last axis) and H_L along rows (axis 0)
    tmp = fwht_last_axis(scaled)
    out = fwht_last_axis(tmp.T).T
    return out


def hadamard_incoherence_inverse(
    W_prime: np.ndarray, d_left: np.ndarray, d_right: np.ndarray
) -> np.ndarray:
    """Exact inverse of two-sided RHT: W = D_L H_L W' H_R D_R (since H^T = H, D^2 = I)."""
    tmp = fwht_last_axis(W_prime)
    unrotated = fwht_last_axis(tmp.T).T
    return (d_left[:, None] * unrotated) * d_right[None, :]


def incoherence_mu(W: np.ndarray) -> float:
    """Matrix incoherence parameter mu(W) = sqrt(m*n) * ||W||_inf / ||W||_F."""
    frob = float(np.linalg.norm(W, ord="fro"))
    if frob == 0.0:
        return 0.0
    m, n = W.shape
    return math.sqrt(m * n) * float(np.max(np.abs(W))) / frob


# ---------------------------------------------------------------------------
# 3. 2-Bit Quantizers: Scalar Uniform, Scalar Lloyd-Max, and 2-Bit E8 Lattice
# ---------------------------------------------------------------------------

def sqnr_db(orig: np.ndarray, recon: np.ndarray) -> float:
    """Signal-to-Quantization-Noise Ratio in dB."""
    sig = float(np.mean(orig ** 2))
    err = float(np.mean((orig - recon) ** 2))
    if err == 0.0:
        return float("inf")
    return 10.0 * math.log10(sig / err)


def quantize_scalar_uniform_minmax(W: np.ndarray, bits: int = 2) -> np.ndarray:
    """Naive per-tensor min-max uniform scalar quantization (2 bits = 4 levels)."""
    levels = (1 << bits) - 1
    w_min = float(np.min(W))
    w_max = float(np.max(W))
    if w_max <= w_min:
        return W.copy()
    step = (w_max - w_min) / levels
    q = np.clip(np.rint((W - w_min) / step), 0, levels)
    return w_min + q * step


def quantize_scalar_uniform_optclip(W: np.ndarray, bits: int = 2) -> np.ndarray:
    """Optimal-clipped symmetric uniform scalar quantization (4 levels for 2-bit)."""
    sigma = float(np.std(W))
    if sigma == 0.0:
        return W.copy()
    # For 2-bit N(0,1), optimal symmetric uniform step Delta* ~ 0.9957 (levels +-0.5, +-1.5 * Delta)
    delta = 0.9957 * sigma
    levels = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64) * delta
    idx = np.argmin(np.abs(W[..., None] - levels), axis=-1)
    return levels[idx]


def quantize_scalar_lloyd_max_2bit(W: np.ndarray) -> np.ndarray:
    """Optimal 2-bit Gaussian Lloyd-Max scalar quantizer (4 centroids, MSE=0.1175 on N(0,1))."""
    sigma = float(np.std(W))
    if sigma == 0.0:
        return W.copy()
    # Exact 4-level Lloyd-Max centroids for N(0, 1)
    centroids = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float64) * sigma
    idx = np.argmin(np.abs(W[..., None] - centroids), axis=-1)
    return centroids[idx]


def quantize_e8_2bit(
    W: np.ndarray,
    alpha: float = 0.96,
    max_norm_sq: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rate-constrained 2-bit/dim E8 lattice vector quantizer.

    Uses Conway-Sloane O(1) E8 decoding with spherical ball constraint ||q||_2^2 <= 10.
    The E8 theta series gives:
        N(0) + N(2) + N(4) + N(6) + N(8) + N(10)
        = 1 + 240 + 2160 + 6720 + 17520 + 30240 = 56,881 < 65,536 = 2^16,
    so every quantized 8-vector fits in <= 15.80 bits (<= 1.975 bits/weight < 2.0 bpw).

    Returns:
      (W_hat, q_e8_points) where W_hat has shape W.shape and q_e8_points has shape (-1, 8).
    """
    orig_shape = W.shape
    flat = W.reshape(-1)
    if flat.size % 8 != 0:
        raise ValueError(f"Total elements ({flat.size}) must be divisible by 8 for E8 VQ")

    sigma = float(np.std(flat))
    if sigma == 0.0:
        zeros = np.zeros((flat.size // 8, 8), dtype=np.float64)
        return W.copy(), zeros

    vecs = flat.reshape(-1, 8) / sigma
    scaled = vecs * alpha
    q = decode_e8(scaled)

    # Project any out-of-ball vectors radially onto the exact E8 shell ||q||^2 <= max_norm_sq
    norms_sq = np.sum(q ** 2, axis=-1)
    over = norms_sq > (max_norm_sq + 1e-9)
    if np.any(over):
        over_vecs = scaled[over]
        # Start with radial scale factor and refine via binary search to stay in E8 ball
        r = np.sqrt(np.sum(over_vecs ** 2, axis=-1, keepdims=True))
        hi = np.minimum(1.0, math.sqrt(max_norm_sq) / np.maximum(r, 1e-12))
        lo = hi * 0.5
        best_q = decode_e8(over_vecs * lo)
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            cand = decode_e8(over_vecs * mid)
            ok = np.sum(cand ** 2, axis=-1, keepdims=True) <= (max_norm_sq + 1e-9)
            best_q = np.where(ok, cand, best_q)
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        q[over] = best_q

    # Optimal scalar reconstruction gain beta = <vecs, q> / <q, q> (1 FP16/FP32 tensor scale)
    denom = float(np.sum(q ** 2))
    beta = float(np.sum(vecs * q)) / denom if denom > 0.0 else (1.0 / alpha)
    recon = (q * beta * sigma).reshape(orig_shape)
    return recon, q


# ---------------------------------------------------------------------------
# 4. End-to-End Benchmarks
# ---------------------------------------------------------------------------

def run_benchmarks(seed: int = 42, shape: Tuple[int, int] = (256, 256)) -> Dict[str, object]:
    """Run deterministic benchmarks comparing scalar 2-bit vs RHT + E8 lattice VQ."""
    rng = np.random.default_rng(seed)
    m, n = shape
    d_left = rng.choice([-1.0, 1.0], size=m)
    d_right = rng.choice([-1.0, 1.0], size=n)

    # --- Benchmark A: Pure i.i.d. Gaussian N(0, 1) ---
    W_gauss = rng.standard_normal(shape)
    g_unif_mm = quantize_scalar_uniform_minmax(W_gauss)
    g_unif_opt = quantize_scalar_uniform_optclip(W_gauss)
    g_lloyd = quantize_scalar_lloyd_max_2bit(W_gauss)
    g_e8, q_gauss = quantize_e8_2bit(W_gauss, alpha=0.96, max_norm_sq=10.0)
    gauss_e8_valid = bool(np.all(is_e8_member(q_gauss)))
    gauss_max_norm_sq = float(np.max(np.sum(q_gauss ** 2, axis=-1)))

    # --- Benchmark B: Outlier-Heavy LLM-Style Weight Matrix ---
    # Gaussian bulk + 0.5% heavy-tailed channel/entry outliers (15x sigma)
    W_out = rng.standard_normal(shape)
    outlier_mask = rng.random(shape) < 0.005
    W_out[outlier_mask] *= 15.0

    # Two-sided Hadamard incoherence preprocessing
    W_out_rht = hadamard_incoherence_forward(W_out, d_left, d_right)
    W_out_inv = hadamard_incoherence_inverse(W_out_rht, d_left, d_right)
    rht_recon_err = float(np.linalg.norm(W_out - W_out_inv, ord="fro"))
    frob_before = float(np.linalg.norm(W_out, ord="fro"))
    frob_after = float(np.linalg.norm(W_out_rht, ord="fro"))
    frob_rel_err = abs(frob_before - frob_after) / frob_before
    mu_before = incoherence_mu(W_out)
    mu_after = incoherence_mu(W_out_rht)

    o_unif_mm = quantize_scalar_uniform_minmax(W_out)
    o_lloyd = quantize_scalar_lloyd_max_2bit(W_out)
    o_e8_raw, _ = quantize_e8_2bit(W_out, alpha=0.96, max_norm_sq=10.0)

    o_lloyd_rht_q = quantize_scalar_lloyd_max_2bit(W_out_rht)
    o_lloyd_rht = hadamard_incoherence_inverse(o_lloyd_rht_q, d_left, d_right)

    o_e8_rht_q, q_out = quantize_e8_2bit(W_out_rht, alpha=0.96, max_norm_sq=10.0)
    o_e8_rht = hadamard_incoherence_inverse(o_e8_rht_q, d_left, d_right)
    out_e8_valid = bool(np.all(is_e8_member(q_out)))
    out_max_norm_sq = float(np.max(np.sum(q_out ** 2, axis=-1)))

    def _metrics(orig: np.ndarray, recon: np.ndarray) -> Dict[str, float]:
        mse = float(np.mean((orig - recon) ** 2))
        return {"mse": round(mse, 6), "sqnr_db": round(sqnr_db(orig, recon), 3)}

    return {
        "shape": list(shape),
        "e8_ball_codebook_size": 56881,
        "e8_effective_bpw": round(math.log2(56881) / 8.0, 4),
        "gaussian": {
            "scalar_uniform_minmax": _metrics(W_gauss, g_unif_mm),
            "scalar_uniform_optclip": _metrics(W_gauss, g_unif_opt),
            "scalar_lloyd_max": _metrics(W_gauss, g_lloyd),
            "e8_lattice_2bit": _metrics(W_gauss, g_e8),
            "all_e8_members": gauss_e8_valid,
            "max_codeword_norm_sq": round(gauss_max_norm_sq, 6),
        },
        "outlier_heavy": {
            "rht_recon_frob_err": rht_recon_err,
            "frob_rel_err": frob_rel_err,
            "incoherence_mu_before": round(mu_before, 3),
            "incoherence_mu_after": round(mu_after, 3),
            "scalar_uniform_minmax": _metrics(W_out, o_unif_mm),
            "scalar_lloyd_max_raw": _metrics(W_out, o_lloyd),
            "e8_lattice_raw": _metrics(W_out, o_e8_raw),
            "rht_scalar_lloyd_max": _metrics(W_out, o_lloyd_rht),
            "rht_e8_lattice_2bit": _metrics(W_out, o_e8_rht),
            "all_e8_members": out_e8_valid,
            "max_codeword_norm_sq": round(out_max_norm_sq, 6),
        },
    }


def main() -> int:
    res = run_benchmarks()
    g = res["gaussian"]
    o = res["outlier_heavy"]
    print(
        f"E8 Spherical Codebook: {res['e8_ball_codebook_size']} points "
        f"({res['e8_effective_bpw']} bpw <= 2.0 bpw)"
    )
    print("\n=== Benchmark A: Isotropic Gaussian N(0,1) (256x256) ===")
    for k in ("scalar_uniform_minmax", "scalar_uniform_optclip", "scalar_lloyd_max", "e8_lattice_2bit"):
        print(f"  {k:24s}: MSE={g[k]['mse']:.6f} | SQNR={g[k]['sqnr_db']:6.3f} dB")
    print(f"  Exact E8 membership: {g['all_e8_members']} | max ||q||^2 = {g['max_codeword_norm_sq']}")

    print("\n=== Benchmark B: Outlier-Heavy Weight Matrix (256x256, 0.5% 15x outliers) ===")
    print(
        f"  RHT invertibility err = {o['rht_recon_frob_err']:.2e} | "
        f"Frobenius rel err = {o['frob_rel_err']:.2e}"
    )
    print(
        f"  Incoherence mu(W): {o['incoherence_mu_before']:.3f} -> "
        f"{o['incoherence_mu_after']:.3f} ({o['incoherence_mu_before']/o['incoherence_mu_after']:.2f}x reduction)"
    )
    for k in (
        "scalar_uniform_minmax",
        "scalar_lloyd_max_raw",
        "e8_lattice_raw",
        "rht_scalar_lloyd_max",
        "rht_e8_lattice_2bit",
    ):
        print(f"  {k:24s}: MSE={o[k]['mse']:.6f} | SQNR={o[k]['sqnr_db']:6.3f} dB")
    print(f"  Exact E8 membership: {o['all_e8_members']} | max ||q||^2 = {o['max_codeword_norm_sq']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
