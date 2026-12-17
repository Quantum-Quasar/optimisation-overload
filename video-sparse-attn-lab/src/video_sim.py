"""Pathway A: 3D Spatiotemporal Video Attention Stress Harness.

Generates realistic Video DiT (T x H x W latent tokens, head dim D) Q, K, V
tensors across three spatiotemporal regimes:
  1. smooth_local: Smooth optical flow & local spatiotemporal continuity.
  2. hard_scene_cuts: Abrupt A -> B -> A' shot/reverse-shot cuts with scene anchors.
  3. long_range_reentry: Character appears early (top-left), exits, and re-enters
     late (bottom-right), inducing sharp long-range cross-frame attention spikes.

Also models DiT channel-wise activation outliers (persistent per-channel bias in K
and elevated channel variance in Q) to stress INT4/FP8 quantization (SageAttention2)
and provides exact permutation maps between raster (T, H, W) and 3D-tile-contiguous
(STA) token layouts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class VideoAttentionBatch:
    """Container for a single video DiT attention head test instance."""

    regime: str
    T: int
    H: int
    W: int
    D: int
    Q: np.ndarray  # (N, D) float32 in raster order (t, h, w)
    K: np.ndarray  # (N, D) float32 in raster order (t, h, w)
    V: np.ndarray  # (N, D) float32 in raster order (t, h, w)
    coords: np.ndarray  # (N, 3) int32 -> (t, h, w)
    stress_token_mask: np.ndarray  # (N,) bool: tokens specifically stressed by regime
    metadata: Dict[str, object]

    @property
    def N(self) -> int:
        return self.T * self.H * self.W


def make_3d_tile_permutation(
    T: int, H: int, W: int, tile_shape: Tuple[int, int, int]
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]:
    """Return (perm, inv_perm, tile_grid) mapping raster (T,H,W) -> 3D-tile-contiguous order.

    In Sliding Tile Attention (STA), tokens inside each 3D tile (tb, hb, wb) with
    tb * hb * wb == B (GPU tile size, e.g. 64 or 128) are laid out contiguously so
    each 3D tile corresponds 1-to-1 with a FlashAttention hardware tile block.
    """
    tb, hb, wb = tile_shape
    if T % tb != 0 or H % hb != 0 or W % wb != 0:
        raise ValueError(
            f"Grid {(T, H, W)} must be divisible by tile_shape {tile_shape}"
        )
    nt, nh, nw = T // tb, H // hb, W // wb
    idx = np.arange(T * H * W, dtype=np.int32).reshape(T, H, W)
    # Reshape into (nt, tb, nh, hb, nw, wb) -> transpose to (nt, nh, nw, tb, hb, wb)
    tiled = idx.reshape(nt, tb, nh, hb, nw, wb).transpose(0, 2, 4, 1, 3, 5)
    perm = tiled.reshape(-1)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(perm.size, dtype=np.int32)
    return perm, inv_perm, (nt, nh, nw)


def permute_batch(
    batch: VideoAttentionBatch, perm: np.ndarray
) -> VideoAttentionBatch:
    """Return a view/copy of VideoAttentionBatch reordered by `perm`."""
    return VideoAttentionBatch(
        regime=batch.regime,
        T=batch.T,
        H=batch.H,
        W=batch.W,
        D=batch.D,
        Q=batch.Q[perm],
        K=batch.K[perm],
        V=batch.V[perm],
        coords=batch.coords[perm],
        stress_token_mask=batch.stress_token_mask[perm],
        metadata=dict(batch.metadata),
    )


def _build_3d_positional_features(
    T: int, H: int, W: int, d_pos: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct smooth 3D spatiotemporal positional features (Q_pos, K_pos) in R^{N x d_pos}.

    Uses multi-scale sinusoidal encodings across (t, h, w) so dot products decay
    smoothly with 3D spatiotemporal distance.
    """
    t_grid, h_grid, w_grid = np.meshgrid(
        np.arange(T, dtype=np.float32),
        np.arange(H, dtype=np.float32),
        np.arange(W, dtype=np.float32),
        indexing="ij",
    )
    tn = (t_grid / max(T - 1, 1)).reshape(-1, 1)
    hn = (h_grid / max(H - 1, 1)).reshape(-1, 1)
    wn = (w_grid / max(W - 1, 1)).reshape(-1, 1)

    # Split d_pos across time, height, width (each gets cos/sin pairs)
    d_t = (d_pos // 6) * 2
    d_h = (d_pos // 6) * 2
    d_w = d_pos - d_t - d_h
    if d_w % 2 == 1:
        d_w -= 1
        d_t += 1

    def _sin_cos(coord: np.ndarray, dim: int, freq_scale: float) -> np.ndarray:
        n_freq = dim // 2
        freqs = np.linspace(0.5, freq_scale, n_freq, dtype=np.float32)[None, :]
        angles = coord * freqs * np.pi
        return np.concatenate([np.cos(angles), np.sin(angles)], axis=1)

    ft = _sin_cos(tn, d_t, freq_scale=2.5) * 1.6
    fh = _sin_cos(hn, d_h, freq_scale=2.0) * 1.3
    fw = _sin_cos(wn, d_w, freq_scale=2.0) * 1.3
    pos = np.concatenate([ft, fh, fw], axis=1).astype(np.float32)

    # Small learned-like projection noise
    noise_q = rng.normal(0.0, 0.12, size=pos.shape).astype(np.float32)
    noise_k = rng.normal(0.0, 0.12, size=pos.shape).astype(np.float32)
    return pos + noise_q, pos + noise_k


def generate_video_attention_batch(
    regime: str,
    T: int = 16,
    H: int = 16,
    W: int = 16,
    D: int = 64,
    seed: int = 42,
    add_dit_outliers: bool = True,
) -> VideoAttentionBatch:
    """Generate a realistic 3D Video DiT attention head input for the chosen regime.

    Parameters
    ----------
    regime : {'smooth_local', 'hard_scene_cuts', 'long_range_reentry'}
    T, H, W : Latent video dimensions (N = T * H * W).
    D : Head dimension (must be even and >= 32).
    seed : RNG seed for determinism.
    add_dit_outliers : If True, inject DiT-style persistent channel-wise DC outliers
        into K (and mild channel scale outliers into Q) to stress INT4 quantization.
    """
    if D < 32 or D % 2 != 0:
        raise ValueError("D must be an even integer >= 32")
    if regime not in ("smooth_local", "hard_scene_cuts", "long_range_reentry"):
        raise ValueError(f"Unknown regime: {regime}")

    rng = np.random.default_rng(seed)
    N = T * H * W
    t_grid, h_grid, w_grid = np.meshgrid(
        np.arange(T, dtype=np.int32),
        np.arange(H, dtype=np.int32),
        np.arange(W, dtype=np.int32),
        indexing="ij",
    )
    coords = np.stack([t_grid.ravel(), h_grid.ravel(), w_grid.ravel()], axis=1)

    d_pos = D // 2
    d_sem = D - d_pos

    Q = np.zeros((N, D), dtype=np.float32)
    K = np.zeros((N, D), dtype=np.float32)
    V = rng.normal(0.0, 1.0, size=(N, D)).astype(np.float32)

    q_pos, k_pos = _build_3d_positional_features(T, H, W, d_pos, rng)

    # Smooth spatiotemporal background semantic field
    bg_basis = rng.normal(0.0, 1.0, size=(4, d_sem)).astype(np.float32)
    bg_basis /= np.linalg.norm(bg_basis, axis=1, keepdims=True) + 1e-8

    t_f = coords[:, 0].astype(np.float32) / max(T - 1, 1)
    h_f = coords[:, 1].astype(np.float32) / max(H - 1, 1)
    w_f = coords[:, 2].astype(np.float32) / max(W - 1, 1)

    bg_weights = np.stack(
        [
            np.cos(np.pi * h_f) * np.cos(0.5 * np.pi * t_f),
            np.sin(np.pi * w_f),
            np.cos(np.pi * (h_f - w_f)),
            np.sin(0.5 * np.pi * t_f),
        ],
        axis=1,
    ).astype(np.float32)
    sem_bg = bg_weights @ bg_basis  # (N, d_sem)

    stress_mask = np.zeros(N, dtype=bool)
    meta: Dict[str, object] = {"regime": regime, "seed": seed}

    if regime == "smooth_local":
        # Strong 3D locality + two smoothly drifting foreground objects
        Q[:, :d_pos] = q_pos * 1.45
        K[:, :d_pos] = k_pos * 1.45

        q_sem = sem_bg * 1.2 + rng.normal(0.0, 0.25, size=(N, d_sem)).astype(np.float32)
        k_sem = sem_bg * 1.2 + rng.normal(0.0, 0.25, size=(N, d_sem)).astype(np.float32)

        # Two objects drifting ~0.5 patch/frame
        obj_vecs = rng.normal(0.0, 1.0, size=(2, d_sem)).astype(np.float32)
        obj_vecs /= np.linalg.norm(obj_vecs, axis=1, keepdims=True) + 1e-8
        obj_val_vecs = rng.normal(0.0, 2.5, size=(2, D)).astype(np.float32)

        for t in range(T):
            # Object 1 drifts diagonally
            c1_h = 3.0 + 0.45 * t
            c1_w = 3.0 + 0.55 * t
            # Object 2 drifts horizontally
            c2_h = H - 4.0 - 0.2 * t
            c2_w = 2.0 + 0.6 * t
            m_t = coords[:, 0] == t
            d1 = np.abs(coords[:, 1] - c1_h) + np.abs(coords[:, 2] - c1_w)
            d2 = np.abs(coords[:, 1] - c2_h) + np.abs(coords[:, 2] - c2_w)
            o1 = m_t & (d1 <= 2.2)
            o2 = m_t & (d2 <= 2.2)
            q_sem[o1] += obj_vecs[0] * 3.0
            k_sem[o1] += obj_vecs[0] * 3.0
            V[o1] += obj_val_vecs[0]
            q_sem[o2] += obj_vecs[1] * 3.0
            k_sem[o2] += obj_vecs[1] * 3.0
            V[o2] += obj_val_vecs[1]
            stress_mask |= o1 | o2

        Q[:, d_pos:] = q_sem
        K[:, d_pos:] = k_sem
        meta["description"] = "Smooth local motion with two drifting foreground objects"

    elif regime == "hard_scene_cuts":
        # A -> B -> A' shot/reverse-shot cuts.
        # Shot A: [0, c1), Shot B: [c1, c2), Shot A': [c2, T)
        c1 = max(2, T // 3)
        c2 = max(c1 + 2, (2 * T) // 3)
        meta["cut_frames"] = (c1, c2)

        # Milder temporal positional decay so cross-shot semantic match dominates
        Q[:, :d_pos] = q_pos * 0.75
        K[:, :d_pos] = k_pos * 0.75

        # Orthogonal scene subspaces for Shot A and Shot B
        raw_sub = rng.normal(0.0, 1.0, size=(6, d_sem)).astype(np.float32)
        q_orth, _ = np.linalg.qr(raw_sub.T)
        scene_a_vec = q_orth[:, 0]
        scene_b_vec = q_orth[:, 1]
        scene_a_anchor = q_orth[:, 2]
        scene_b_anchor = q_orth[:, 3]

        val_a_anchor = rng.normal(0.0, 4.0, size=(D,)).astype(np.float32)
        val_b_anchor = rng.normal(0.0, 4.0, size=(D,)).astype(np.float32)

        q_sem = sem_bg * 0.6 + rng.normal(0.0, 0.25, size=(N, d_sem)).astype(np.float32)
        k_sem = sem_bg * 0.6 + rng.normal(0.0, 0.25, size=(N, d_sem)).astype(np.float32)

        t_col = coords[:, 0]
        shot_a1 = t_col < c1
        shot_b = (t_col >= c1) & (t_col < c2)
        shot_a2 = t_col >= c2

        # Shot A and Shot A' share Scene A identity; Shot A' strongly queries Shot A's
        # anchor frame (t=0) for shot/reverse-shot consistency across Shot B!
        q_sem[shot_a1] += scene_a_vec * 4.2 + scene_a_anchor * 1.5
        k_sem[shot_a1] += scene_a_vec * 4.2
        q_sem[shot_b] += scene_b_vec * 4.5 + scene_b_anchor * 2.5
        k_sem[shot_b] += scene_b_vec * 4.5
        q_sem[shot_a2] += scene_a_vec * 4.2 + scene_a_anchor * 6.5
        k_sem[shot_a2] += scene_a_vec * 4.2

        # Anchor/sink frames at start of Shot A (t=0) and Shot B (t=c1)
        anchor_a = t_col == 0
        anchor_b = t_col == c1
        k_sem[anchor_a] += scene_a_anchor * 7.5
        V[anchor_a] += val_a_anchor
        k_sem[anchor_b] += scene_b_anchor * 7.0
        V[anchor_b] += val_b_anchor

        # Stress tokens: Shot A' tokens (must attend back to Shot A across Shot B)
        # plus cut boundary frames
        stress_mask = shot_a2 | (t_col == c1 - 1) | (t_col == c1)
        Q[:, d_pos:] = q_sem
        K[:, d_pos:] = k_sem
        meta["description"] = (
            f"Hard scene cuts at t={c1} (A->B) and t={c2} (B->A' reverse shot)"
        )

    elif regime == "long_range_reentry":
        # Smooth local video EXCEPT a distinctive character appears in early frames
        # t in [0, 2] at top-left, exits completely, and re-enters in late frames
        # t in [T-3, T-1] at bottom-right.
        Q[:, :d_pos] = q_pos * 1.25
        K[:, :d_pos] = k_pos * 1.25

        q_sem = sem_bg * 1.1 + rng.normal(0.0, 0.25, size=(N, d_sem)).astype(np.float32)
        k_sem = sem_bg * 1.1 + rng.normal(0.0, 0.25, size=(N, d_sem)).astype(np.float32)

        char_vec = rng.normal(0.0, 1.0, size=(d_sem,)).astype(np.float32)
        char_vec /= np.linalg.norm(char_vec) + 1e-8
        char_val = rng.normal(0.0, 5.5, size=(D,)).astype(np.float32)

        t_col, h_col, w_col = coords[:, 0], coords[:, 1], coords[:, 2]
        # Early appearance: t in [0, 1], top-left 4x4 patch (fits cleanly inside tile (0,0,0))
        early_char = (
            (t_col <= 1)
            & (h_col >= 0)
            & (h_col < min(4, H))
            & (w_col >= 0)
            & (w_col < min(4, W))
        )
        # Late re-entry: t in [T-2, T-1], bottom-right 4x4 patch (far in time & space!)
        late_char = (
            (t_col >= T - 2)
            & (h_col >= max(0, H - 4))
            & (h_col < H)
            & (w_col >= max(0, W - 4))
            & (w_col < W)
        )

        # Late re-entry character strongly queries early character identity to
        # preserve appearance/wardrobe/face consistency across the absence gap.
        k_sem[early_char] += char_vec * 8.5
        q_sem[early_char] += char_vec * 3.0
        V[early_char] += char_val

        q_sem[late_char] += char_vec * 9.0
        k_sem[late_char] += char_vec * 2.0
        V[late_char] += char_val * 0.2

        stress_mask = late_char
        Q[:, d_pos:] = q_sem
        K[:, d_pos:] = k_sem
        meta["early_char_tokens"] = int(early_char.sum())
        meta["late_char_tokens"] = int(late_char.sum())
        meta["description"] = (
            "Long-range character re-entry from early top-left (t<=1) to late bottom-right (t>=T-2)"
        )

    # Inject DiT-style persistent channel-wise outliers in K (and mild V mean offset).
    # In video DiTs (SageAttention2 arXiv:2411.10958), specific channels of K have a
    # huge constant mean across tokens, which ruins naive INT4 quantization unless
    # channel-wise mean smoothing (K - mean(K)) is applied.
    if add_dit_outliers:
        outlier_channels = [2, 11, D // 2 + 3, D - 2]
        outlier_biases = [14.0, -12.5, 11.0, -15.0]
        for ch, bias in zip(outlier_channels, outlier_biases):
            K[:, ch] += bias
        # Also add a non-zero per-channel mean offset to V (tamed by SageAttention2 V-smoothing)
        v_bias = rng.normal(0.0, 2.5, size=(1, D)).astype(np.float32)
        V += v_bias
        meta["dit_outlier_channels"] = outlier_channels

    return VideoAttentionBatch(
        regime=regime,
        T=T,
        H=H,
        W=W,
        D=D,
        Q=Q,
        K=K,
        V=V,
        coords=coords,
        stress_token_mask=stress_mask,
        metadata=meta,
    )
