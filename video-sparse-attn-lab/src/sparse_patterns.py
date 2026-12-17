"""Pathway B: Exact FA-3 Dense vs. Token-Level 3D Window vs. STA vs. Radial Attention.

Implements:
  - Exact tiled online-softmax FlashAttention-3 baseline.
  - Naive token-level 3D sliding window mapped onto B x B GPU tiles (measuring wasted
    masked compute inside partial tiles in both raster and 3D-tiled layouts).
  - Sliding Tile Attention (STA, arXiv:2502.04507): 100% dense or 100% skipped tiles.
  - Radial Attention (arXiv:2506.19852): O(T log T * S^2) exponentially decaying
    spatiotemporal block-sparse mask.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .metrics import AttentionMetrics, compute_accuracy_metrics, estimate_hopper_speedup
from .video_sim import VideoAttentionBatch, make_3d_tile_permutation, permute_batch


def flash_attention_3_dense(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    tile_size: int = 64,
    return_probs: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Exact tiled online-softmax FlashAttention-3 simulation in FP32."""
    N, D = Q.shape
    scale = 1.0 / np.sqrt(float(D))
    O = np.zeros((N, D), dtype=np.float32)
    P_full = np.zeros((N, N), dtype=np.float32) if return_probs else None

    n_tiles = (N + tile_size - 1) // tile_size
    for i in range(n_tiles):
        r0, r1 = i * tile_size, min((i + 1) * tile_size, N)
        qi = Q[r0:r1]
        m_i = np.full((r1 - r0, 1), -np.inf, dtype=np.float32)
        l_i = np.zeros((r1 - r0, 1), dtype=np.float32)
        acc = np.zeros((r1 - r0, D), dtype=np.float32)

        for j in range(n_tiles):
            c0, c1 = j * tile_size, min((j + 1) * tile_size, N)
            kj = K[c0:c1]
            vj = V[c0:c1]
            s_ij = (qi @ kj.T) * scale
            m_ij = np.max(s_ij, axis=1, keepdims=True)
            m_new = np.maximum(m_i, m_ij)
            alpha = np.exp(m_i - m_new)
            p_ij = np.exp(s_ij - m_new)
            l_new = alpha * l_i + np.sum(p_ij, axis=1, keepdims=True)
            acc = acc * alpha + (p_ij @ vj)
            m_i = m_new
            l_i = l_new

        O[r0:r1] = acc / np.maximum(l_i, 1e-12)
        if return_probs:
            scores = (qi @ K.T) * scale
            scores -= np.max(scores, axis=1, keepdims=True)
            exps = np.exp(scores)
            P_full[r0:r1] = exps / np.sum(exps, axis=1, keepdims=True)

    return O, P_full


def _execute_masked_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    token_mask: np.ndarray,
) -> np.ndarray:
    """Compute exact masked softmax attention for a boolean (N, N) token_mask."""
    N, D = Q.shape
    scale = 1.0 / np.sqrt(float(D))
    scores = (Q @ K.T) * scale
    scores = np.where(token_mask, scores, -1e9)
    scores -= np.max(scores, axis=1, keepdims=True)
    exps = np.where(token_mask, np.exp(scores), 0.0)
    denom = np.sum(exps, axis=1, keepdims=True)
    probs = exps / np.maximum(denom, 1e-12)
    return (probs @ V).astype(np.float32)


def _execute_block_sparse_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    tile_mask: np.ndarray,
    tile_size: int,
) -> np.ndarray:
    """Compute exact online-softmax block-sparse attention for a boolean (M, M) tile_mask."""
    N, D = Q.shape
    M = tile_mask.shape[0]
    scale = 1.0 / np.sqrt(float(D))
    O = np.zeros((N, D), dtype=np.float32)

    for i in range(M):
        r0, r1 = i * tile_size, min((i + 1) * tile_size, N)
        qi = Q[r0:r1]
        m_i = np.full((r1 - r0, 1), -np.inf, dtype=np.float32)
        l_i = np.zeros((r1 - r0, 1), dtype=np.float32)
        acc = np.zeros((r1 - r0, D), dtype=np.float32)
        active_js = np.flatnonzero(tile_mask[i])
        for j in active_js:
            c0, c1 = int(j) * tile_size, min((int(j) + 1) * tile_size, N)
            s_ij = (qi @ K[c0:c1].T) * scale
            m_ij = np.max(s_ij, axis=1, keepdims=True)
            m_new = np.maximum(m_i, m_ij)
            alpha = np.exp(m_i - m_new)
            p_ij = np.exp(s_ij - m_new)
            l_i = alpha * l_i + np.sum(p_ij, axis=1, keepdims=True)
            acc = acc * alpha + (p_ij @ V[c0:c1])
            m_i = m_new
        O[r0:r1] = acc / np.maximum(l_i, 1e-12)
    return O


def build_token_3d_window_mask(
    coords: np.ndarray, window_radius: Tuple[int, int, int]
) -> np.ndarray:
    """Boolean (N, N) token-level 3D sliding window mask."""
    rt, rh, rw = window_radius
    dt = np.abs(coords[:, 0:1] - coords[None, :, 0]) <= rt
    dh = np.abs(coords[:, 1:2] - coords[None, :, 1]) <= rh
    dw = np.abs(coords[:, 2:3] - coords[None, :, 2]) <= rw
    return dt & dh & dw


def evaluate_token_3d_window(
    batch: VideoAttentionBatch,
    O_exact: np.ndarray,
    P_exact: np.ndarray,
    window_radius: Tuple[int, int, int],
    tile_size: int = 64,
    tile_shape_for_reorder: Tuple[int, int, int] | None = None,
    label: str = "Token-3D-Window",
) -> Tuple[np.ndarray, AttentionMetrics]:
    """Evaluate token-level 3D sliding window and measure wasted masked tile compute."""
    if tile_shape_for_reorder is not None:
        perm, inv_perm, _ = make_3d_tile_permutation(
            batch.T, batch.H, batch.W, tile_shape_for_reorder
        )
        work = permute_batch(batch, perm)
    else:
        perm, inv_perm = None, None
        work = batch

    N = work.N
    assert N % tile_size == 0
    M = N // tile_size

    tok_mask = build_token_3d_window_mask(work.coords, window_radius)
    O_work = _execute_masked_attention(work.Q, work.K, work.V, tok_mask)

    # Map token mask to B x B GPU tiles: a tile must execute if ANY entry is True
    tile_view = tok_mask.reshape(M, tile_size, M, tile_size).transpose(0, 2, 1, 3)
    tile_active = np.any(tile_view, axis=(2, 3))
    active_tiles = int(np.sum(tile_active))
    total_tiles = M * M
    tile_density = active_tiles / float(total_tiles)
    active_tokens = int(np.sum(tok_mask))
    token_density = active_tokens / float(N * N)

    # Wasted masked compute inside active GPU tiles
    total_active_tile_macs = active_tiles * tile_size * tile_size
    wasted_pct = (
        100.0 * (1.0 - active_tokens / float(total_active_tile_macs))
        if total_active_tile_macs > 0
        else 0.0
    )

    if inv_perm is not None:
        O_out = O_work[inv_perm]
        # Unpermute mask for exact recall comparison against raster P_exact
        tok_mask_raster = tok_mask[np.ix_(inv_perm, inv_perm)]
    else:
        O_out = O_work
        tok_mask_raster = tok_mask

    acc = compute_accuracy_metrics(
        O_out, O_exact, batch.stress_token_mask, P_exact, tok_mask_raster
    )
    eff_flop_red = 1.0 / max(tile_density, 1e-9)
    speedup = estimate_hopper_speedup(tile_density, tile_density, 0.0, "fp16", "fp16")

    return O_out, AttentionMetrics(
        method=label,
        regime=batch.regime,
        tile_size=tile_size,
        N=batch.N,
        D=batch.D,
        token_density=token_density,
        tile_density_qk=tile_density,
        tile_density_pv=tile_density,
        wasted_masked_compute_pct=wasted_pct,
        overhead_flops_ratio=0.0,
        effective_flop_reduction=eff_flop_red,
        est_hopper_speedup=speedup,
        **acc,
    )


def build_sta_tile_mask(
    tile_grid: Tuple[int, int, int], tile_window_radius: Tuple[int, int, int]
) -> np.ndarray:
    """Build 100% tile-aligned Sliding Tile Attention (STA) mask over (nt, nh, nw) tiles."""
    nt, nh, nw = tile_grid
    rt, rh, rw = tile_window_radius
    gt, gh, gw = np.meshgrid(
        np.arange(nt, dtype=np.int32),
        np.arange(nh, dtype=np.int32),
        np.arange(nw, dtype=np.int32),
        indexing="ij",
    )
    tc = np.stack([gt.ravel(), gh.ravel(), gw.ravel()], axis=1)
    dt = np.abs(tc[:, 0:1] - tc[None, :, 0]) <= rt
    dh = np.abs(tc[:, 1:2] - tc[None, :, 1]) <= rh
    dw = np.abs(tc[:, 2:3] - tc[None, :, 2]) <= rw
    return dt & dh & dw


def evaluate_sta(
    batch: VideoAttentionBatch,
    O_exact: np.ndarray,
    P_exact: np.ndarray,
    tile_shape: Tuple[int, int, int],
    tile_window_radius: Tuple[int, int, int],
    label: str = "STA",
) -> Tuple[np.ndarray, AttentionMetrics]:
    """Evaluate Sliding Tile Attention (arXiv:2502.04507): 0% wasted masked compute."""
    tile_size = tile_shape[0] * tile_shape[1] * tile_shape[2]
    perm, inv_perm, tile_grid = make_3d_tile_permutation(
        batch.T, batch.H, batch.W, tile_shape
    )
    work = permute_batch(batch, perm)
    tile_mask = build_sta_tile_mask(tile_grid, tile_window_radius)
    O_work = _execute_block_sparse_attention(
        work.Q, work.K, work.V, tile_mask, tile_size
    )
    O_out = O_work[inv_perm]

    tile_density = float(np.mean(tile_mask))
    # Expand tile_mask to token mask to compute exact attention mass recall
    tok_mask_tiled = np.repeat(np.repeat(tile_mask, tile_size, axis=0), tile_size, axis=1)
    tok_mask_raster = tok_mask_tiled[np.ix_(inv_perm, inv_perm)]

    acc = compute_accuracy_metrics(
        O_out, O_exact, batch.stress_token_mask, P_exact, tok_mask_raster
    )
    eff_flop_red = 1.0 / max(tile_density, 1e-9)
    speedup = estimate_hopper_speedup(tile_density, tile_density, 0.0, "fp16", "fp16")

    return O_out, AttentionMetrics(
        method=label,
        regime=batch.regime,
        tile_size=tile_size,
        N=batch.N,
        D=batch.D,
        token_density=tile_density,
        tile_density_qk=tile_density,
        tile_density_pv=tile_density,
        wasted_masked_compute_pct=0.0,
        overhead_flops_ratio=0.0,
        effective_flop_reduction=eff_flop_red,
        est_hopper_speedup=speedup,
        **acc,
    )


def build_radial_tile_mask(
    T: int,
    H: int,
    W: int,
    tile_size: int,
    decay_factor: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build Radial Attention (arXiv:2506.19852) static O(T log T * S^2) tile mask.

    Each frame (S = H * W tokens) is partitioned into n_s = S // tile_size spatial tiles
    using 2D spatial tiling (1, hb, wb) with hb * wb == tile_size.
    For temporal distance dt = |t_i - t_j|:
      - dt == 0: all spatial tiles in the same frame interact (full spatial band).
      - dt > 0: spatial band width shrinks exponentially with temporal octave
        k = floor(log2(dt)):
          allowed_spatial_tiles = max(1, round(decay_factor * n_s / 2^(k + 1)))
        Keeping the `allowed_spatial_tiles` spatially closest tiles (by 2D Euclidean
        distance between tile centers, with tie-breaking by index).

    Returns (tile_mask, perm, inv_perm).
    """
    S = H * W
    if S % tile_size != 0:
        raise ValueError(f"Frame spatial size S={S} must be divisible by tile_size={tile_size}")
    # Choose balanced 2D spatial tile shape (1, hb, wb) with hb * wb == tile_size
    hb = int(np.sqrt(tile_size))
    while hb > 1 and (tile_size % hb != 0 or H % hb != 0 or W % (tile_size // hb) != 0):
        hb -= 1
    wb = tile_size // hb
    if H % hb != 0 or W % wb != 0:
        # Fallback to 1D frame-raster tiles
        perm = np.arange(T * H * W, dtype=np.int32)
        inv_perm = perm.copy()
        n_s = S // tile_size
        # Approximate tile centers in 1D spatial order
        t_idx = np.repeat(np.arange(T, dtype=np.int32), n_s)
        s_idx = np.tile(np.arange(n_s, dtype=np.int32), T)
        s_dist = np.abs(s_idx[:, None] - s_idx[None, :]).astype(np.float32)
    else:
        perm, inv_perm, (nt, nh, nw) = make_3d_tile_permutation(T, H, W, (1, hb, wb))
        n_s = nh * nw
        gt, gh, gw = np.meshgrid(
            np.arange(nt, dtype=np.int32),
            np.arange(nh, dtype=np.int32),
            np.arange(nw, dtype=np.int32),
            indexing="ij",
        )
        t_idx = gt.ravel()
        h_idx = gh.ravel().astype(np.float32)
        w_idx = gw.ravel().astype(np.float32)
        s_dist = np.sqrt(
            (h_idx[:, None] - h_idx[None, :]) ** 2
            + (w_idx[:, None] - w_idx[None, :]) ** 2
        )

    M = T * n_s
    tile_mask = np.zeros((M, M), dtype=bool)

    for i in range(M):
        ti = t_idx[i]
        for tj in range(T):
            dt = abs(int(ti) - tj)
            j_start = tj * n_s
            j_end = j_start + n_s
            if dt == 0:
                tile_mask[i, j_start:j_end] = True
            else:
                octave = int(np.floor(np.log2(dt)))
                k_keep = max(1, int(np.round(decay_factor * n_s / (2 ** (octave + 1)))))
                if k_keep >= n_s:
                    tile_mask[i, j_start:j_end] = True
                else:
                    dists = s_dist[i, j_start:j_end]
                    nearest = np.argsort(dists, kind="stable")[:k_keep]
                    tile_mask[i, j_start + nearest] = True

    return tile_mask, perm, inv_perm


def evaluate_radial_attention(
    batch: VideoAttentionBatch,
    O_exact: np.ndarray,
    P_exact: np.ndarray,
    tile_size: int = 64,
    decay_factor: float = 1.0,
    label: str = "Radial-Attn",
) -> Tuple[np.ndarray, AttentionMetrics]:
    """Evaluate Radial Attention (arXiv:2506.19852) on a VideoAttentionBatch."""
    tile_mask, perm, inv_perm = build_radial_tile_mask(
        batch.T, batch.H, batch.W, tile_size, decay_factor=decay_factor
    )
    work = permute_batch(batch, perm)
    O_work = _execute_block_sparse_attention(
        work.Q, work.K, work.V, tile_mask, tile_size
    )
    O_out = O_work[inv_perm]

    tile_density = float(np.mean(tile_mask))
    tok_mask_tiled = np.repeat(np.repeat(tile_mask, tile_size, axis=0), tile_size, axis=1)
    tok_mask_raster = tok_mask_tiled[np.ix_(inv_perm, inv_perm)]

    acc = compute_accuracy_metrics(
        O_out, O_exact, batch.stress_token_mask, P_exact, tok_mask_raster
    )
    eff_flop_red = 1.0 / max(tile_density, 1e-9)
    speedup = estimate_hopper_speedup(tile_density, tile_density, 0.0, "fp16", "fp16")

    return O_out, AttentionMetrics(
        method=label,
        regime=batch.regime,
        tile_size=tile_size,
        N=batch.N,
        D=batch.D,
        token_density=tile_density,
        tile_density_qk=tile_density,
        tile_density_pv=tile_density,
        wasted_masked_compute_pct=0.0,
        overhead_flops_ratio=0.0,
        effective_flop_reduction=eff_flop_red,
        est_hopper_speedup=speedup,
        **acc,
    )


def analyze_asymptotic_scaling(
    tile_size: int = 128,
) -> List[Dict[str, object]]:
    """Analytically compute tile density & FLOPs scaling up to 65K+ tokens (HunyuanVideo scale).

    Demonstrates:
      1. Radial Attention scales O(T log T) in temporal length T, but stays O(S^2)
         quadratic in spatial resolution S = H * W.
      2. STA scales O(N) linearly in both T and S for fixed 3D tile window radius.
    """
    configs = [
        # Vary T at fixed spatial resolution (H=16, W=16 -> S=256)
        ("temporal_sweep", 16, 16, 16),
        ("temporal_sweep", 32, 16, 16),
        ("temporal_sweep", 64, 16, 16),
        ("temporal_sweep", 128, 16, 16),
        # Vary spatial resolution S at fixed T=16
        ("spatial_sweep", 16, 16, 16),   # S = 256
        ("spatial_sweep", 16, 16, 32),   # S = 512
        ("spatial_sweep", 16, 32, 32),   # S = 1024
        ("spatial_sweep", 16, 32, 64),   # S = 2048
        # Full HunyuanVideo-like 65K scale
        ("hunyuan_65k", 32, 32, 64),     # N = 65,536
    ]
    rows: List[Dict[str, object]] = []
    for sweep, T, H, W in configs:
        N = T * H * W
        S = H * W
        n_s = S // tile_size
        M = N // tile_size

        # Exact Radial tile count per query tile (analytical, avoids huge M x M matrix)
        radial_active = 0
        for ti in range(T):
            for tj in range(T):
                dt = abs(ti - tj)
                if dt == 0:
                    k_keep = n_s
                else:
                    octave = int(np.floor(np.log2(dt)))
                    k_keep = max(1, int(np.round(n_s / (2 ** (octave + 1)))))
                radial_active += n_s * k_keep  # n_s query tiles in frame ti each keep k_keep
        radial_density = radial_active / float(M * M)

        # Exact STA tile count with tile_shape=(2, 8, 8) for B=128, radius=(1, 1, 1)
        tb, hb, wb = (2, 8, 8) if tile_size == 128 else (2, 4, 8)
        nt, nh, nw = T // tb, H // hb, W // wb
        rt, rh, rw = (1, 1, 1)
        # Sum over 1D axes (independent by separability of 3D box!)
        def _axis_pairs(n: int, r: int) -> int:
            return sum(min(n - 1, i + r) - max(0, i - r) + 1 for i in range(n))
        sta_active = _axis_pairs(nt, rt) * _axis_pairs(nh, rh) * _axis_pairs(nw, rw)
        sta_density = sta_active / float(M * M)

        rows.append(
            {
                "sweep": sweep,
                "T": T,
                "H": H,
                "W": W,
                "S": S,
                "N": N,
                "tile_size": tile_size,
                "sta_tile_density": round(sta_density, 5),
                "sta_flop_reduction": round(1.0 / sta_density, 2),
                "radial_tile_density": round(radial_density, 5),
                "radial_flop_reduction": round(1.0 / radial_density, 2),
            }
        )
    return rows
