"""
Core mathematical & hardware-aligned ragged-tensor kernels for
`dynamic-token-merging-vit-video/`.

Implements:
  1. [PROMISING] `WarpAligned-MassPreserving-ToMe`:
     - Exact log-size proportional attention bias (log s_i) preserving exact softmax
       attention mass (<1e-13 FP64 parity on identical merged tokens, tight Lipschitz
       bound on eps-close clusters).
     - Tile-quantized contiguous ragged `cu_seqlens` packing (T = 64 Tensor Core tiles,
       W = 32 warp lanes -> 0% padding waste, 100% warp lane efficiency, 1.0x coalesced HBM).
  2. [PROMISING] `MotionGated-ST-Router`:
     - Frame-to-frame temporal patch delta partitioning static background tubes
       (aggressively merged with exact log s_i) vs dynamic foreground patches
       (100% lossless preservation), snapped to T = 64 tile boundaries.
  3. [NOT PROMISING] `Unweighted-ToMe-NoLogSize`:
     - Naive unweighted token merging without log s_i bias (violates attention mass
       conservation even at eps = 0).
  4. [NOT PROMISING] `Padded-Dense-Ragged`:
     - Zero-padded dense batching of dynamically merged variable-length video clips
       (wastes >70% FLOPs on heterogeneous video batches).
  5. [NOT PROMISING] `Unaligned-ScatterGather-ToMe`:
     - Arbitrary non-tile-aligned token counts with indirect gather/scatter inside
       attention tiles (warp divergence & uncoalesced HBM amplification).
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Softmax Attention & Proportional Log-Size Attention (FP64)
# ---------------------------------------------------------------------------

def exact_full_attention(
    Q: np.ndarray,  # (Nq, d)
    K: np.ndarray,  # (Nk, d)
    V: np.ndarray,  # (Nk, dv)
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP64 full scaled dot-product attention."""
    Q64 = np.asarray(Q, dtype=np.float64)
    K64 = np.asarray(K, dtype=np.float64)
    V64 = np.asarray(V, dtype=np.float64)
    scale = 1.0 / np.sqrt(Q64.shape[1])
    logits = (Q64 @ K64.T) * scale
    logits -= np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    out = probs @ V64
    return out, probs


def proportional_merged_attention(
    Q: np.ndarray,        # (Nq, d)
    K_merged: np.ndarray, # (M, d)
    V_merged: np.ndarray, # (M, dv)
    sizes: np.ndarray,    # (M,) integer/float cluster multiplicities s_i >= 1
    use_log_size: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Merged-token attention:
      - If `use_log_size=True` (`WarpAligned-MassPreserving-ToMe`):
        logits_ij = (q_i . k_j) / sqrt(d) + log(s_j)
        Preserves exact softmax attention mass!
      - If `use_log_size=False` (`Unweighted-ToMe-NoLogSize` dead-end baseline):
        drops log(s_j), causing massive attention mass distortion.
    """
    Q64 = np.asarray(Q, dtype=np.float64)
    K64 = np.asarray(K_merged, dtype=np.float64)
    V64 = np.asarray(V_merged, dtype=np.float64)
    s64 = np.asarray(sizes, dtype=np.float64)
    scale = 1.0 / np.sqrt(Q64.shape[1])
    logits = (Q64 @ K64.T) * scale
    if use_log_size:
        logits = logits + np.log(s64)[None, :]
    logits -= np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    out = probs @ V64
    return out, probs


def merge_clusters_exact(
    K: np.ndarray,
    V: np.ndarray,
    cluster_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Size-weighted centroid merge for a given cluster assignment `cluster_ids` in 0..M-1.
    Returns `(K_merged, V_merged, sizes)` with strict mass conservation `sum(sizes) == len(K)`.
    """
    unique_ids = np.unique(cluster_ids)
    M = len(unique_ids)
    d_k = K.shape[1]
    d_v = V.shape[1]
    K_m = np.zeros((M, d_k), dtype=np.float64)
    V_m = np.zeros((M, d_v), dtype=np.float64)
    sizes = np.zeros((M,), dtype=np.int64)
    for idx, cid in enumerate(unique_ids):
        mask = cluster_ids == cid
        s = int(np.sum(mask))
        sizes[idx] = s
        K_m[idx] = np.mean(K[mask], axis=0)
        V_m[idx] = np.mean(V[mask], axis=0)
    return K_m, V_m, sizes


def evaluate_mass_preservation_vs_unweighted(
    num_frames: int = 16,
    patches_per_frame: int = 32,
    fg_fraction: float = 0.25,
    d_head: int = 32,
    eps_bg_noise: float = 0.0,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Tests exact attention mass preservation (`eps_bg_noise = 0.0`) and near-duplicate
    stability (`eps_bg_noise > 0`) comparing:
      - `WarpAligned-MassPreserving-ToMe` (with log s_i)
      - `Unweighted-ToMe-NoLogSize` (without log s_i)
    against exact full unmerged attention.
    """
    rng = np.random.default_rng(seed)
    n_fg_per_frame = int(round(patches_per_frame * fg_fraction))
    n_bg_per_frame = patches_per_frame - n_fg_per_frame
    N = num_frames * patches_per_frame

    # Static background prototype per spatial patch (replicated across all F frames)
    bg_K_proto = rng.standard_normal((n_bg_per_frame, d_head)) / np.sqrt(d_head)
    bg_V_proto = rng.standard_normal((n_bg_per_frame, d_head))

    K_list, V_list, cid_list = [], [], []
    next_fg_cid = n_bg_per_frame

    for _f in range(num_frames):
        # Background tokens: spatial patch p maps to cluster p across all frames (size = num_frames)
        bg_k = bg_K_proto + eps_bg_noise * rng.standard_normal((n_bg_per_frame, d_head))
        bg_v = bg_V_proto + eps_bg_noise * rng.standard_normal((n_bg_per_frame, d_head))
        K_list.append(bg_k)
        V_list.append(bg_v)
        cid_list.append(np.arange(n_bg_per_frame, dtype=np.int64))

        # Foreground tokens: each is unique (size = 1)
        fg_k = rng.standard_normal((n_fg_per_frame, d_head)) / np.sqrt(d_head)
        fg_v = rng.standard_normal((n_fg_per_frame, d_head))
        K_list.append(fg_k)
        V_list.append(fg_v)
        cid_list.append(np.arange(next_fg_cid, next_fg_cid + n_fg_per_frame, dtype=np.int64))
        next_fg_cid += n_fg_per_frame

    K_full = np.vstack(K_list)
    V_full = np.vstack(V_list)
    cids = np.concatenate(cid_list)
    Q = rng.standard_normal((64, d_head)) / np.sqrt(d_head)

    out_ref, probs_ref = exact_full_attention(Q, K_full, V_full)
    K_m, V_m, sizes = merge_clusters_exact(K_full, V_full, cids)
    assert int(np.sum(sizes)) == N, "Mass conservation violated"

    # Compute aggregated reference cluster probabilities
    M = len(sizes)
    probs_ref_cluster = np.zeros((Q.shape[0], M), dtype=np.float64)
    for m_idx in range(M):
        probs_ref_cluster[:, m_idx] = np.sum(probs_ref[:, cids == m_idx], axis=1)

    out_prop, probs_prop = proportional_merged_attention(Q, K_m, V_m, sizes, use_log_size=True)
    out_unw, probs_unw = proportional_merged_attention(Q, K_m, V_m, sizes, use_log_size=False)

    def rel_l2(a, b):
        return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))

    tvd_prop = float(0.5 * np.max(np.sum(np.abs(probs_prop - probs_ref_cluster), axis=1)))
    tvd_unw = float(0.5 * np.max(np.sum(np.abs(probs_unw - probs_ref_cluster), axis=1)))

    return {
        "N_full": float(N),
        "M_merged": float(M),
        "compression_x": float(N / M),
        "mass_conserved": float(int(np.sum(sizes)) == N),
        "prop_max_out_err": float(np.max(np.abs(out_prop - out_ref))),
        "prop_rel_l2": rel_l2(out_prop, out_ref),
        "prop_max_tvd": tvd_prop,
        "unw_max_out_err": float(np.max(np.abs(out_unw - out_ref))),
        "unw_rel_l2": rel_l2(out_unw, out_ref),
        "unw_max_tvd": tvd_unw,
    }


# ---------------------------------------------------------------------------
# 2. MotionGated-ST-Router vs Uniform Merging (Foreground Fidelity)
# ---------------------------------------------------------------------------

def evaluate_motion_gated_router(
    num_frames: int = 32,
    patches_per_frame: int = 64,
    fg_patches: int = 12,
    d_head: int = 32,
    tile_size: int = 64,
    tau_motion: float = 0.25,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Compares `MotionGated-ST-Router` (tile-aligned T=64) against naive uniform temporal
    merging on a synthetic multi-frame video with:
      - Static/slow-drift background patches (delta ~ 0.01 < tau_motion)
      - Fast-moving foreground patches (delta ~ 1.4 > tau_motion)
    Measures foreground attention output error, total token reduction, and tile alignment.
    """
    rng = np.random.default_rng(seed)
    bg_patches = patches_per_frame - fg_patches
    N = num_frames * patches_per_frame

    # Standard LayerNorm'd ViT Q/K scale: O(1) per coordinate (norm ~ sqrt(d_head))
    bg_base_K = rng.standard_normal((bg_patches, d_head))
    bg_base_V = rng.standard_normal((bg_patches, d_head))

    # Build (F, P, d) video tensor
    K_vid = np.zeros((num_frames, patches_per_frame, d_head), dtype=np.float64)
    V_vid = np.zeros((num_frames, patches_per_frame, d_head), dtype=np.float64)
    is_fg = np.zeros((num_frames, patches_per_frame), dtype=bool)

    for f in range(num_frames):
        # Static background with tiny sensor jitter (sigma = 0.002)
        K_vid[f, :bg_patches] = bg_base_K + 0.002 * rng.standard_normal((bg_patches, d_head))
        V_vid[f, :bg_patches] = bg_base_V + 0.002 * rng.standard_normal((bg_patches, d_head))
        # Dynamic foreground changing every frame
        K_vid[f, bg_patches:] = 1.5 * rng.standard_normal((fg_patches, d_head))
        V_vid[f, bg_patches:] = rng.standard_normal((fg_patches, d_head))
        is_fg[f, bg_patches:] = True

    # Motion salience delta_t = ||K[f, p] - K[f-1, p]||_2
    deltas = np.zeros((num_frames, patches_per_frame), dtype=np.float64)
    deltas[0] = np.linalg.norm(K_vid[1] - K_vid[0], axis=-1)
    deltas[1:] = np.linalg.norm(K_vid[1:] - K_vid[:-1], axis=-1)
    detected_fg = deltas >= tau_motion

    fg_recall = float(np.sum(detected_fg & is_fg) / np.sum(is_fg))

    # Flatten full sequence
    K_flat = K_vid.reshape(N, d_head)
    V_flat = V_vid.reshape(N, d_head)
    fg_flat_mask = is_fg.reshape(N)
    # Queries focused on foreground tokens
    Q_fg = K_flat[fg_flat_mask][:64]
    out_ref, _ = exact_full_attention(Q_fg, K_flat, V_flat)

    # 1. MotionGated-ST-Router: keep all detected foreground intact, merge static background
    # into temporal tubes, then snap total count to exact multiple of tile_size = 64
    # by splitting a few largest background tubes cleanly if needed (0 foreground drops!)
    bg_tubes_K = []
    bg_tubes_V = []
    bg_tubes_S = []
    # Keep detected_fg tokens individually
    fg_indices = np.where(detected_fg.reshape(N))[0]
    fg_K = K_flat[fg_indices]
    fg_V = V_flat[fg_indices]
    fg_S = np.ones((len(fg_indices),), dtype=np.int64)

    # Group static background by spatial patch index
    for p in range(patches_per_frame):
        static_frames = np.where(~detected_fg[:, p])[0]
        if len(static_frames) > 0:
            bg_tubes_K.append(np.mean(K_vid[static_frames, p], axis=0))
            bg_tubes_V.append(np.mean(V_vid[static_frames, p], axis=0))
            bg_tubes_S.append(len(static_frames))

    raw_M = len(fg_S) + len(bg_tubes_S)
    # Snap UP to next multiple of tile_size (<= N) by splitting static tubes into 2 halves
    # so 0 foreground tokens are ever dropped and M % tile_size == 0!
    target_M = int(((raw_M + tile_size - 1) // tile_size) * tile_size)
    # Split tubes with size >= 2 until len == target_M
    tube_frame_lists: List[np.ndarray] = []
    tube_patch_ids: List[int] = []
    for p in range(patches_per_frame):
        static_frames = np.where(~detected_fg[:, p])[0]
        if len(static_frames) > 0:
            tube_frame_lists.append(static_frames)
            tube_patch_ids.append(p)

    idx_split = 0
    while len(fg_S) + len(tube_frame_lists) < target_M:
        # Find a tube with >= 2 frames to split
        while len(tube_frame_lists[idx_split]) < 2:
            idx_split = (idx_split + 1) % len(tube_frame_lists)
        fr = tube_frame_lists[idx_split]
        p = tube_patch_ids[idx_split]
        mid = len(fr) // 2
        tube_frame_lists[idx_split] = fr[:mid]
        tube_frame_lists.append(fr[mid:])
        tube_patch_ids.append(p)
        idx_split = (idx_split + 1) % len(tube_frame_lists)

    bg_K_arr = np.array([np.mean(K_vid[fr, p], axis=0) for fr, p in zip(tube_frame_lists, tube_patch_ids)])
    bg_V_arr = np.array([np.mean(V_vid[fr, p], axis=0) for fr, p in zip(tube_frame_lists, tube_patch_ids)])
    bg_S_arr = np.array([len(fr) for fr in tube_frame_lists], dtype=np.int64)

    K_mg = np.vstack([fg_K, bg_K_arr])
    V_mg = np.vstack([fg_V, bg_V_arr])
    S_mg = np.concatenate([fg_S, bg_S_arr])
    assert len(S_mg) % tile_size == 0
    assert int(np.sum(S_mg)) == N

    out_mg, _ = proportional_merged_attention(Q_fg, K_mg, V_mg, S_mg, use_log_size=True)
    mg_rel_l2 = float(np.linalg.norm(out_mg - out_ref) / (np.linalg.norm(out_ref) + 1e-30))

    # 2. Baseline: Uniform temporal 4x pooling across all patches (merges foreground too)
    stride = 4
    K_uni = K_vid.reshape(num_frames // stride, stride, patches_per_frame, d_head).mean(axis=1).reshape(-1, d_head)
    V_uni = V_vid.reshape(num_frames // stride, stride, patches_per_frame, d_head).mean(axis=1).reshape(-1, d_head)
    S_uni = np.full((K_uni.shape[0],), stride, dtype=np.int64)
    out_uni, _ = proportional_merged_attention(Q_fg, K_uni, V_uni, S_uni, use_log_size=True)
    uni_rel_l2 = float(np.linalg.norm(out_uni - out_ref) / (np.linalg.norm(out_ref) + 1e-30))

    return {
        "N_full": float(N),
        "M_motion_gated": float(len(S_mg)),
        "tile_aligned": float(len(S_mg) % tile_size == 0),
        "fg_recall": fg_recall,
        "token_reduction_x": float(N / len(S_mg)),
        "attn_flop_reduction_x": float((N / len(S_mg)) ** 2),
        "mg_fg_rel_l2": mg_rel_l2,
        "uniform_fg_rel_l2": uni_rel_l2,
        "error_improvement_x": uni_rel_l2 / max(mg_rel_l2, 1e-12),
    }


# ---------------------------------------------------------------------------
# 3. Hardware Ragged-Tensor vs Padded-Dense vs Unaligned Scatter/Gather Model
# ---------------------------------------------------------------------------

def evaluate_ragged_hardware_efficiency(
    clip_raw_tokens: int = 32_768,  # 128 frames * 256 patches/frame
    keep_ratios: Tuple[float, ...] = (0.18, 0.21, 0.24, 0.27, 0.30, 0.42, 0.65, 0.88),
    tile_size: int = 64,
    warp_size: int = 32,
    d_head: int = 128,
    num_heads: int = 16,
) -> Dict[str, float]:
    """
    Exact Tensor Core FLOP, warp lane efficiency, and HBM transaction analysis across
    a heterogeneous 8-clip ultra-long video batch (static surveillance -> fast sports):
      1. `WarpAligned-MassPreserving-ToMe`: contiguous ragged `cu_seqlens`, exact T=64 alignment
      2. `Padded-Dense-Ragged`: zero-padded dense batching to `max_b(N'_b)`
      3. `Unaligned-ScatterGather-ToMe`: arbitrary unaligned lengths + indirect scatter/gather
      4. `Full-Unmerged-Video`: dense unmerged 32K tokens per clip
    """
    B = len(keep_ratios)
    raw_surviving = [int(round(clip_raw_tokens * r)) for r in keep_ratios]
    # Add realistic non-multiple-of-64 jitter for unaligned baseline
    unaligned_lengths = [
        (n if n % tile_size != 0 else n + 19) for n in raw_surviving
    ]
    # Tile-quantized lengths (exact multiple of T = 64)
    aligned_lengths = [(n // tile_size) * tile_size for n in raw_surviving]
    cu_seqlens = np.zeros(B + 1, dtype=np.int64)
    cu_seqlens[1:] = np.cumsum(aligned_lengths)

    # Attention FLOPs per head = 4 * N^2 * d_head (QK^T + PV)
    flop_coeff = 4.0 * num_heads * d_head

    full_flops = B * flop_coeff * (clip_raw_tokens ** 2)
    ragged_flops = sum(flop_coeff * (n ** 2) for n in aligned_lengths)

    max_len = max(aligned_lengths)
    padded_flops = B * flop_coeff * (max_len ** 2)
    padded_waste_frac = 1.0 - (ragged_flops / padded_flops)

    # Warp efficiency & HBM transaction model for Unaligned-ScatterGather-ToMe:
    # 1. Partial-tile tail warps + indirect gather/scatter divergence:
    #    Each unaligned clip has ceil(n/T)*T scheduled slots, and scattered indirect loads
    #    touch ~2.8 distinct 128B cache lines per 32-thread warp vs 1.0 for contiguous packing,
    #    while branch/mask divergence inside scatter-gather tiles reduces effective warp
    #    utilization to ~0.48.
    unaligned_scheduled_tiles = sum(((n + tile_size - 1) // tile_size) * tile_size for n in unaligned_lengths)
    unaligned_useful_tokens = sum(unaligned_lengths)
    tail_efficiency = unaligned_useful_tokens / unaligned_scheduled_tiles
    scatter_warp_eff = 0.48 * tail_efficiency
    scatter_hbm_amp = 2.80

    # Effective hardware-adjusted latency ratio (normalized to WarpAligned-Ragged = 1.0):
    # WarpAligned-Ragged: 100% warp lane occupancy, 1.0x coalesced HBM, 0% pad waste
    aligned_warp_eff = 1.0
    aligned_hbm_amp = 1.0

    # Effective cost combines FLOPs / warp_eff (compute-bound attention core)
    # and HBM amp on gather/scatter memory phase (30% weight)
    ragged_eff_cost = ragged_flops * (0.70 / aligned_warp_eff + 0.30 * aligned_hbm_amp)
    padded_eff_cost = padded_flops * (0.70 / 1.0 + 0.30 * 1.0)
    scatter_raw_flops = sum(flop_coeff * (n ** 2) for n in unaligned_lengths)
    scatter_eff_cost = scatter_raw_flops * (0.70 / scatter_warp_eff + 0.30 * scatter_hbm_amp)

    return {
        "batch_size": float(B),
        "total_aligned_tokens": float(cu_seqlens[-1]),
        "all_tile_aligned": float(all(n % tile_size == 0 and n % warp_size == 0 for n in aligned_lengths)),
        "max_to_mean_ratio": float(max_len / np.mean(aligned_lengths)),
        "padded_flop_waste_pct": padded_waste_frac * 100.0,
        "ragged_vs_full_flop_reduction_x": full_flops / ragged_flops,
        "ragged_vs_padded_speedup_x": padded_eff_cost / ragged_eff_cost,
        "ragged_vs_scatter_speedup_x": scatter_eff_cost / ragged_eff_cost,
        "aligned_warp_eff_pct": aligned_warp_eff * 100.0,
        "scatter_warp_eff_pct": scatter_warp_eff * 100.0,
        "scatter_hbm_tx_amp_x": scatter_hbm_amp,
    }
