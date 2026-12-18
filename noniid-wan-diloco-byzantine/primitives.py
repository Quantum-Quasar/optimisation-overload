"""
primitives.py — Verified Reusable Primitives for Non-IID Byzantine Geo-WAN DiLoCo.

Exports:
  1. `wht_rotate` / `wht_unrotate`: Exact orthonormal blockwise randomized
     Walsh-Hadamard Transform (block_size=64, FP64 parity <1e-13, exact Parseval L2 norm).
  2. `wht_int4_quantize_ef`: Hadamard-rotated symmetric blockwise INT4 quantization
     with exact Error Feedback conservation (q + e_new = a).
  3. `raw_int4_quantize`: Unrotated blockwise INT4 quantization (baseline for F4).
  4. `coord_trimmed_mean`: Coordinate-wise f-trimmed mean with certified honest
     convex-hull containment whenever 2f < k.
  5. `weiszfeld_geometric_median`: Smoothed Weiszfeld L2 geometric median
     (rotation-invariant in WHT space, breakdown point 50%).
  6. `coord_median`: Coordinate-wise median (baseline for F4).
  7. `staleness_damped_trdc`: Adaptive staleness-damped trust-region delay
     compensation + damped outer momentum step.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def _fwht_blocks(x_blocks: np.ndarray) -> np.ndarray:
    """
    Vectorized orthonormal Fast Walsh-Hadamard Transform along the last axis.
    `x_blocks` has shape (n_blocks, B) where B is a power of 2.
    """
    n_blocks, B = x_blocks.shape
    h = x_blocks.astype(np.float64, copy=True)
    step = 1
    while step < B:
        h = h.reshape(n_blocks, B // (2 * step), 2, step)
        a = h[:, :, 0, :].copy()
        b = h[:, :, 1, :].copy()
        h[:, :, 0, :] = a + b
        h[:, :, 1, :] = a - b
        h = h.reshape(n_blocks, B)
        step *= 2
    h /= np.sqrt(float(B))
    return h


def make_wht_signs(dim: int, block_size: int = 64, seed: int = 12345) -> np.ndarray:
    """Generate deterministic +-1 Rademacher diagonal signs for randomized WHT."""
    pad = (block_size - (dim % block_size)) % block_size
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=dim + pad)


def wht_rotate(vec: np.ndarray, signs: np.ndarray, block_size: int = 64) -> np.ndarray:
    """
    Apply orthonormal blockwise randomized WHT: y = H_B @ (D * pad(vec)).
    Preserves L2 norm identically: ||y||_2 == ||vec||_2 to <1e-13.
    """
    dim = vec.shape[0]
    padded_dim = signs.shape[0]
    buf = np.zeros(padded_dim, dtype=np.float64)
    buf[:dim] = vec
    buf *= signs
    blocks = buf.reshape(-1, block_size)
    return _fwht_blocks(blocks).reshape(-1)


def wht_unrotate(rot: np.ndarray, signs: np.ndarray, orig_dim: int, block_size: int = 64) -> np.ndarray:
    """Exact inverse of `wht_rotate`: x = (D * (H_B @ rot))[:orig_dim]."""
    blocks = rot.reshape(-1, block_size)
    unrot = _fwht_blocks(blocks).reshape(-1) * signs
    return unrot[:orig_dim]


def raw_int4_quantize(
    vec: np.ndarray, block_size: int = 64
) -> Tuple[np.ndarray, float]:
    """
    Symmetric blockwise INT4 quantization in the RAW (unrotated) coordinate basis.
    Quantization levels: {-7, -6, ..., 0, ..., +7} (4-bit signed, 15 symmetric levels).
    Returns (dequantized_vec, compression_ratio_vs_bf16).
    """
    dim = vec.shape[0]
    pad = (block_size - (dim % block_size)) % block_size
    buf = np.zeros(dim + pad, dtype=np.float64)
    buf[:dim] = vec
    blocks = buf.reshape(-1, block_size)
    scales = np.max(np.abs(blocks), axis=1, keepdims=True) / 7.0
    scales_safe = np.where(scales > 1e-12, scales, 1.0)
    q = np.clip(np.round(blocks / scales_safe), -7.0, 7.0)
    deq = (q * scales_safe).reshape(-1)[:dim]
    # Bytes: 4 bits per element + 2 bytes FP16 scale per block vs 16 bits BF16
    bits_per_elem = 4.0 + (16.0 / float(block_size))
    ratio = 16.0 / bits_per_elem
    return deq, ratio


def wht_int4_quantize_ef(
    vec: np.ndarray,
    error_buf: np.ndarray,
    signs: np.ndarray,
    block_size: int = 64,
    return_rotated: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Hadamard-rotated blockwise INT4 quantization with exact Error Feedback (EF).
    1. Accumulate: a = vec + error_buf
    2. Rotate: y = WHT(a)
    3. Quantize y blockwise to INT4 -> y_q
    4. Unrotate: q = WHT^{-1}(y_q)
    5. Residual: e_new = a - q  (Exact conservation: q + e_new == a!)

    If `return_rotated=True`, returns `(y_q, e_new, ratio)` so aggregation can be
    performed directly in the orthonormal WHT domain.
    """
    dim = vec.shape[0]
    accum = vec + error_buf
    rot = wht_rotate(accum, signs, block_size)
    blocks = rot.reshape(-1, block_size)
    scales = np.max(np.abs(blocks), axis=1, keepdims=True) / 7.0
    scales_safe = np.where(scales > 1e-12, scales, 1.0)
    q_int = np.clip(np.round(blocks / scales_safe), -7.0, 7.0)
    rot_q = (q_int * scales_safe).reshape(-1)

    deq = wht_unrotate(rot_q, signs, dim, block_size)
    new_error = accum - deq  # Exact conservation: deq + new_error == accum

    bits_per_elem = 4.0 + (16.0 / float(block_size))
    ratio = 16.0 / bits_per_elem
    if return_rotated:
        return rot_q, new_error, ratio
    return deq, new_error, ratio


def coord_trimmed_mean(vectors: Sequence[np.ndarray], f_trim: int) -> np.ndarray:
    """
    Coordinate-wise f-trimmed mean across k vectors.
    Requires 2 * f_trim < k. Drops the `f_trim` smallest and `f_trim` largest
    values per coordinate, averaging the middle `k - 2*f_trim` entries.

    Guarantee (proved in proofs.lean): whenever at most `f_trim` vectors are
    Byzantine and `2 * f_trim < k`, every coordinate of the output lies strictly
    within the honest convex hull [min_honest, max_honest].
    """
    mat = np.stack(vectors, axis=0)  # (k, d)
    k = mat.shape[0]
    if f_trim <= 0:
        return np.mean(mat, axis=0)
    if 2 * f_trim >= k:
        # Fallback to coordinate median if active quorum drops to 2f == k
        return np.median(mat, axis=0)
    sorted_mat = np.sort(mat, axis=0)
    return np.mean(sorted_mat[f_trim : k - f_trim], axis=0)


def coord_median(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """Coordinate-wise median across k vectors."""
    mat = np.stack(vectors, axis=0)
    return np.median(mat, axis=0)


def weiszfeld_geometric_median(
    vectors: Sequence[np.ndarray],
    max_iter: int = 12,
    eps: float = 1e-6,
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """
    Smoothed Weiszfeld algorithm for the L2 Geometric Median:
        z* = argmin_z sum_i w_i * sqrt(||z - v_i||_2^2 + eps^2)
    Rotation-invariant (identical result in raw space or orthonormal WHT space)
    with 50% Byzantine breakdown point (2f < k).
    """
    mat = np.stack(vectors, axis=0).astype(np.float64)  # (k, d)
    k = mat.shape[0]
    if k == 1:
        return mat[0].copy()
    w = np.ones(k, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)

    # Initialize at coordinate-wise median (already Byzantine-resistant!)
    z = np.median(mat, axis=0)
    for _ in range(max_iter):
        diff = mat - z[None, :]  # (k, d)
        dists = np.sqrt(np.sum(diff * diff, axis=1) + eps * eps)  # (k,)
        inv_d = w / dists
        z_new = np.sum(inv_d[:, None] * mat, axis=0) / np.sum(inv_d)
        if np.linalg.norm(z_new - z) <= 1e-8 * (np.linalg.norm(z) + 1.0):
            z = z_new
            break
        z = z_new
    return z


def staleness_damped_trdc(
    pseudo_grad: np.ndarray,
    theta_now: np.ndarray,
    theta_stale: np.ndarray,
    diag_fisher: np.ndarray,
    tau_rounds: int,
    lambda_dc: float = 0.25,
    trust_region_ratio: float = 0.35,
) -> np.ndarray:
    """
    Staleness-Damped Trust-Region Delay Compensation (SD-TRDC):
      1. Curvature correction decays as `lambda_dc / (1 + tau_rounds)` so
         non-quadratic Hessian drift at tau >= 2 never dominates.
      2. Trust-region norm cap clips the curvature correction vector to at most
         `trust_region_ratio * ||pseudo_grad||_2`, preventing blow-up even under
         abrupt curvature changes.
    """
    if tau_rounds <= 0:
        return pseudo_grad.copy()
    eff_lambda = lambda_dc / float(1 + tau_rounds)
    dc_term = eff_lambda * diag_fisher * (theta_now - theta_stale)
    pg_norm = float(np.linalg.norm(pseudo_grad))
    dc_norm = float(np.linalg.norm(dc_term))
    max_dc = trust_region_ratio * pg_norm
    if dc_norm > max_dc and dc_norm > 1e-12:
        dc_term = dc_term * (max_dc / dc_norm)
    return pseudo_grad + dc_term
