"""Exact RoPE operators, SVD Eckart-Young primitives, KIVI INT2, and SpecRank-KVComp projections.

Provides:
  - Exact Rotary Position Embeddings (`apply_rope`) with machine-precision orthogonality
  - Exact FP64 truncated SVD (`svd_lowrank_project`) and Eckart-Young-Mirsky parity verifier
  - KIVI INT2 asymmetric quantization baseline (per-channel Keys, per-token Values, group size G)
  - Decoupled RoPE + outlier-pinned low-rank projection (`specrank_compress_layer`)
  - Post-RoPE naive low-rank projection (`post_rope_naive_svd_layer`) for falsification testing
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def build_rope_cos_sin(
    seq_len: int,
    dim: int,
    base: float = 10000.0,
    positions: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact FP64 RoPE cos/sin tables of shape (seq_len, dim // 2)."""
    if dim % 2 != 0:
        raise ValueError(f"RoPE dim must be even, got {dim}")
    half = dim // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(dim)))
    if positions is None:
        pos = np.arange(seq_len, dtype=np.float64)
    else:
        pos = np.asarray(positions, dtype=np.float64)
    angles = np.outer(pos, inv_freq)  # (seq_len, half)
    return np.cos(angles), np.sin(angles)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply exact 2D rotary position embeddings to x of shape (..., seq_len, dim)."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out = np.empty_like(x, dtype=np.float64)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


def verify_rope_orthogonality(seq_len: int = 128, dim: int = 64, seed: int = 42) -> tuple[float, float]:
    """Verify RoPE norm preservation and relative-position inner product invariance in FP64."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((seq_len, dim))
    k = rng.standard_normal((seq_len, dim))
    cos, sin = build_rope_cos_sin(seq_len, dim)
    q_rot = apply_rope(q, cos, sin)
    k_rot = apply_rope(k, cos, sin)

    # 1. Exact norm preservation ||R_m x||_2 == ||x||_2
    norm_err = float(np.max(np.abs(np.linalg.norm(q_rot, axis=-1) - np.linalg.norm(q, axis=-1))))

    # 2. Exact relative-position inner product: <R_m q_m, R_n k_n> == <q_m, R_{n-m} k_n>
    max_ip_err = 0.0
    for m, n in [(5, 17), (40, 12), (100, 100), (127, 3)]:
        lhs = float(np.dot(q_rot[m], k_rot[n]))
        rel_cos, rel_sin = build_rope_cos_sin(1, dim, positions=np.array([n - m], dtype=np.float64))
        k_rel = apply_rope(k[n : n + 1], rel_cos, rel_sin)[0]
        rhs = float(np.dot(q[m], k_rel))
        max_ip_err = max(max_ip_err, abs(lhs - rhs))
    return norm_err, max_ip_err


def svd_basis_and_spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute right singular vectors Vt (min(T,d), d) and singular values S (descending)."""
    _, s, vt = np.linalg.svd(np.asarray(x, dtype=np.float64), full_matrices=False)
    return vt, s


def svd_truncate(x: np.ndarray, rank: int, vt: np.ndarray | None = None) -> np.ndarray:
    """Project x (T, d) onto top-`rank` right singular subspace and reconstruct."""
    d = x.shape[-1]
    r = max(0, min(rank, d))
    if r == 0:
        return np.zeros_like(x, dtype=np.float64)
    if r == d:
        return np.asarray(x, dtype=np.float64).copy()
    if vt is None:
        vt, _ = svd_basis_and_spectrum(x)
    v_r = vt[:r, :]  # (r, d)
    latent = x @ v_r.T  # (T, r)
    return latent @ v_r  # (T, d)


def verify_eckart_young_parity(
    t: int = 256,
    d: int = 128,
    ranks: tuple[int, ...] = (8, 16, 32, 64),
    seed: int = 42,
) -> tuple[float, bool]:
    """Verify exact Eckart-Young-Mirsky identity ||X - X_r||_F^2 == sum_{i>r} sigma_i^2 in FP64
    and optimality against random rank-r subspaces.
    """
    rng = np.random.default_rng(seed)
    # Construct matrix with realistic decaying singular spectrum
    u_raw, _ = np.linalg.qr(rng.standard_normal((t, d)))
    v_raw, _ = np.linalg.qr(rng.standard_normal((d, d)))
    spectrum = 10.0 * np.exp(-0.04 * np.arange(d)) + 0.1
    x = (u_raw * spectrum[None, :]) @ v_raw.T

    vt, s = svd_basis_and_spectrum(x)
    max_ey_err = 0.0
    all_optimal = True

    for r in ranks:
        x_r = svd_truncate(x, r, vt=vt)
        frob_sq = float(np.sum((x - x_r) ** 2))
        tail_sq = float(np.sum(s[r:] ** 2))
        rel_err = abs(frob_sq - tail_sq) / max(1.0, tail_sq)
        max_ey_err = max(max_ey_err, rel_err)

        # Compare against a random orthonormal rank-r subspace
        q_rand, _ = np.linalg.qr(rng.standard_normal((d, r)))
        x_rand = (x @ q_rand) @ q_rand.T
        frob_sq_rand = float(np.sum((x - x_rand) ** 2))
        if frob_sq > frob_sq_rand + 1e-12:
            all_optimal = False

    return max_ey_err, all_optimal


def kivi_int2_quantize_groupwise(
    x: np.ndarray,
    group_size: int = 32,
    axis: int = 0,
    residual_len: int = 16,
) -> np.ndarray:
    """KIVI 2-bit asymmetric groupwise quantization (axis=0 per-channel for Keys, axis=1 per-token for Values).

    Keeps the most recent `residual_len` tokens in FP16 (exact) as in KIVI.
    """
    x_f64 = np.asarray(x, dtype=np.float64)
    seq_len, dim = x_f64.shape
    out = x_f64.copy()
    quant_len = max(0, seq_len - residual_len)
    if quant_len == 0:
        return out

    q_part = x_f64[:quant_len, :]
    n_levels = 3.0  # 2-bit unsigned integer levels {0, 1, 2, 3}

    if axis == 0:
        # Per-channel Key quantization in groups of `group_size` tokens along sequence axis
        res = np.empty_like(q_part)
        for start in range(0, quant_len, group_size):
            end = min(quant_len, start + group_size)
            blk = q_part[start:end, :]
            mn = np.min(blk, axis=0, keepdims=True)
            mx = np.max(blk, axis=0, keepdims=True)
            scale = np.where((mx - mn) > 1e-12, (mx - mn) / n_levels, 1.0)
            q_int = np.clip(np.round((blk - mn) / scale), 0.0, n_levels)
            res[start:end, :] = q_int * scale + mn
        out[:quant_len, :] = res
    else:
        # Per-token Value quantization in groups of `group_size` channels along head dim
        res = np.empty_like(q_part)
        for start in range(0, dim, group_size):
            end = min(dim, start + group_size)
            blk = q_part[:, start:end]
            mn = np.min(blk, axis=1, keepdims=True)
            mx = np.max(blk, axis=1, keepdims=True)
            scale = np.where((mx - mn) > 1e-12, (mx - mn) / n_levels, 1.0)
            q_int = np.clip(np.round((blk - mn) / scale), 0.0, n_levels)
            res[:, start:end] = q_int * scale + mn
        out[:quant_len, :] = res

    return out


def kivi_effective_compression_ratio(seq_len: int, dim: int, group_size: int = 32, residual_len: int = 16) -> float:
    """Exact KV-cache memory compression ratio of KIVI INT2 (FP16 baseline / KIVI bytes).

    FP16 baseline: 16 bits/elem.
    KIVI INT2 quantized portion: 2 bits/elem + (2 * 16 bits scale/zero per `group_size` elems) = 2 + 32/G bits/elem.
    Residual window (`residual_len` tokens): 16 bits/elem.
    """
    quant_len = max(0, seq_len - residual_len)
    bits_full = float(seq_len * dim * 16)
    bits_per_q_elem = 2.0 + 32.0 / float(group_size)
    bits_kivi = float(quant_len * dim) * bits_per_q_elem + float(min(seq_len, residual_len) * dim * 16)
    return bits_full / bits_kivi


@dataclass(frozen=True)
class LayerCompressionResult:
    """Reconstructed K (post-RoPE ready) and V for a single layer + exact element budget."""

    k_rope_recon: np.ndarray
    v_recon: np.ndarray
    stored_elems_per_token: int  # Effective FP16 elements stored per token across K + V
    k_mse: float
    v_mse: float


def compress_layer_specrank(
    k_nope: np.ndarray,
    v: np.ndarray,
    k_rope_sub: np.ndarray,
    cos_rope: np.ndarray,
    sin_rope: np.ndarray,
    rank_k: int,
    rank_v: int,
    outlier_pin_k: int = 4,
    calib_vt_k: np.ndarray | None = None,
    calib_vt_v: np.ndarray | None = None,
) -> LayerCompressionResult:
    """Novel SpecRank-KVComp per-layer compression:
      1. Keeps decoupled RoPE key subspace `k_rope_sub` (dim `d_rope`) exact (unmixed by SVD).
      2. Pins top-`outlier_pin_k` high-magnitude outlier channels of `k_nope` in FP16 so
         +/-12 sigma needle-carrying channels never suffer low-rank truncation.
      3. Projects the remaining `k_nope` channels onto rank `rank_k` and `v` onto rank `rank_v`.
    """
    d_nope = k_nope.shape[-1]
    d_rope = k_rope_sub.shape[-1]

    # Outlier channel selection on K_nope (by L2 energy / peak magnitude)
    p = max(0, min(outlier_pin_k, d_nope))
    if p > 0:
        chan_energy = np.max(np.abs(k_nope), axis=0)
        pin_idx = np.argsort(chan_energy)[-p:]
        mask = np.ones(d_nope, dtype=bool)
        mask[pin_idx] = False
        k_rest = k_nope[:, mask]
        vt_rest = calib_vt_k if (calib_vt_k is not None and calib_vt_k.shape[-1] == k_rest.shape[-1]) else None
        k_rest_recon = svd_truncate(k_rest, rank_k, vt=vt_rest)
        k_nope_recon = k_nope.copy()
        k_nope_recon[:, mask] = k_rest_recon
    else:
        k_nope_recon = svd_truncate(k_nope, rank_k, vt=calib_vt_k)

    v_recon = svd_truncate(v, rank_v, vt=calib_vt_v)

    # Apply exact RoPE only to the decoupled RoPE subspace and concatenate [k_nope_recon, R(k_rope)]
    k_rope_rot = apply_rope(k_rope_sub, cos_rope, sin_rope)
    k_full_orig = np.concatenate([k_nope, k_rope_rot], axis=-1)
    k_full_recon = np.concatenate([k_nope_recon, k_rope_rot], axis=-1)

    stored_per_token = rank_k + p + d_rope + rank_v
    k_mse = float(np.mean((k_full_orig - k_full_recon) ** 2))
    v_mse = float(np.mean((v - v_recon) ** 2))

    return LayerCompressionResult(
        k_rope_recon=k_full_recon,
        v_recon=v_recon,
        stored_elems_per_token=stored_per_token,
        k_mse=k_mse,
        v_mse=v_mse,
    )


def compress_layer_post_rope_naive(
    k_full_post_rope: np.ndarray,
    v: np.ndarray,
    rank_k: int,
    rank_v: int,
    calib_len: int = 256,
) -> LayerCompressionResult:
    """Graveyard baseline: Naive Post-RoPE SVD (fits SVD basis on calibration prefix AFTER RoPE).

    Because RoPE rotates key coordinates at position-dependent frequencies (cos m*theta, sin m*theta),
    a low-rank basis fitted on prefix positions [0, calib_len) fails to commute with RoPE at long
    positions m >> calib_len and destroys positional inner products.
    """
    vt_k, _ = svd_basis_and_spectrum(k_full_post_rope[:calib_len])
    vt_v, _ = svd_basis_and_spectrum(v[:calib_len])
    k_recon = svd_truncate(k_full_post_rope, rank_k, vt=vt_k)
    v_recon = svd_truncate(v, rank_v, vt=vt_v)

    stored_per_token = rank_k + rank_v
    k_mse = float(np.mean((k_full_post_rope - k_recon) ** 2))
    v_mse = float(np.mean((v - v_recon) ** 2))

    return LayerCompressionResult(
        k_rope_recon=k_recon,
        v_recon=v_recon,
        stored_elems_per_token=stored_per_token,
        k_mse=k_mse,
        v_mse=v_mse,
    )
