"""
Deterministic FP64 implementations of:
  - Exact Dense Softmax Attention (FlashAttention-3 parity reference)
  - TC-RoPE-BlockFMM (Novel: 64x64 / 128x64 WGMMA-aligned block-sparse +
    2-level phase-invariant RoPE upper-bound envelope + single-tile far-field
    FMM summary + fused online-softmax tile scheduling)
  - SA-FMM-Attn (Wave 12 baseline)
  - Fixed-Stride Block-Sparse Attention (baseline)
  - Naive Unaligned Token-Level Sparse Attention (baseline)
  - Adversarial test generators (1-token NIAH, multi-needle NIAH, flat-spectrum
    high-entropy isotropic noise, slack-pruned envelope falsification)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# RoPE Utilities
# ---------------------------------------------------------------------------

def apply_rope(x: np.ndarray, positions: Optional[np.ndarray] = None, base: float = 10000.0) -> np.ndarray:
    """Apply standard rotary position embeddings (RoPE) to the last dimension (must be even)."""
    L, d_rope = x.shape
    if d_rope == 0:
        return x.copy()
    assert d_rope % 2 == 0, "d_rope must be even"
    if positions is None:
        positions = np.arange(L, dtype=np.float64)
    else:
        positions = np.asarray(positions, dtype=np.float64)

    inv_freq = 1.0 / (base ** (np.arange(0, d_rope, 2, dtype=np.float64) / d_rope))
    angles = np.outer(positions, inv_freq)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    x_even = x[:, 0::2]
    x_odd = x[:, 1::2]
    out = np.empty_like(x, dtype=np.float64)
    out[:, 0::2] = x_even * cos_a - x_odd * sin_a
    out[:, 1::2] = x_even * sin_a + x_odd * cos_a
    return out


# ---------------------------------------------------------------------------
# Exact Dense Reference & Online-Softmax Tiled Parity
# ---------------------------------------------------------------------------

def exact_dense_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    causal: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP64 dense softmax attention (FlashAttention-3 numerical reference)."""
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    scale = 1.0 / math.sqrt(d)

    logits = (Q @ K.T) * scale
    if causal:
        mask = np.triu(np.ones((L, L), dtype=bool), k=1)
        logits = np.where(mask, -np.inf, logits)

    row_max = np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(logits - row_max)
    denom = np.sum(exp_logits, axis=-1, keepdims=True)
    weights = exp_logits / denom
    out = weights @ V
    return out, weights


def tiled_online_softmax_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    block_m: int = 64,
    block_n: int = 64,
    causal: bool = True,
) -> np.ndarray:
    """Exact tiled online-softmax FlashAttention-3 reference in FP64."""
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    d_v = V.shape[1]
    scale = 1.0 / math.sqrt(d)

    out = np.zeros((L, d_v), dtype=np.float64)
    for m_start in range(0, L, block_m):
        m_end = min(m_start + block_m, L)
        q_tile = Q[m_start:m_end]
        bm = m_end - m_start

        m_i = np.full((bm, 1), -np.inf, dtype=np.float64)
        l_i = np.zeros((bm, 1), dtype=np.float64)
        acc = np.zeros((bm, d_v), dtype=np.float64)

        q_pos = np.arange(m_start, m_end)[:, None]
        n_limit = m_end if causal else L

        for n_start in range(0, n_limit, block_n):
            n_end = min(n_start + block_n, L)
            k_tile = K[n_start:n_end]
            v_tile = V[n_start:n_end]

            scores = (q_tile @ k_tile.T) * scale
            if causal and n_end > m_start:
                k_pos = np.arange(n_start, n_end)[None, :]
                scores = np.where(k_pos > q_pos, -np.inf, scores)

            tile_max = np.max(scores, axis=-1, keepdims=True)
            m_new = np.maximum(m_i, tile_max)
            alpha = np.where(np.isfinite(m_i), np.exp(m_i - m_new), 0.0)
            p_tile = np.where(np.isfinite(scores), np.exp(scores - m_new), 0.0)

            l_i = l_i * alpha + np.sum(p_tile, axis=-1, keepdims=True)
            acc = acc * alpha + p_tile @ v_tile
            m_i = m_new

        out[m_start:m_end] = acc / l_i
    return out


# ---------------------------------------------------------------------------
# 2-Level Phase-Invariant RoPE Upper-Bound Envelope Structure
# ---------------------------------------------------------------------------

@dataclass
class RoPEBlockEnvelope:
    """2-level WGMMA-aligned phase-invariant RoPE + NoPE block envelope."""
    block_size: int
    super_factor: int
    d_nope: int
    d_rope: int
    num_bands: int
    # Level-2 (per 64-token WGMMA block):
    num_blocks: int
    mu_nope: np.ndarray        # (num_blocks, d_nope)
    radius_nope: np.ndarray    # (num_blocks,)
    rope_band_max: np.ndarray  # (num_blocks, num_bands)
    # Far-field summary per block:
    mu_full_k: np.ndarray      # (num_blocks, d)
    mu_v: np.ndarray           # (num_blocks, d_v)
    block_counts: np.ndarray   # (num_blocks,)
    block_var: np.ndarray      # (num_blocks,)
    # Level-1 (per super-block of super_factor blocks):
    num_super: int
    super_mu_nope: np.ndarray       # (num_super, d_nope)
    super_radius_nope: np.ndarray   # (num_super,)
    super_rope_band_max: np.ndarray # (num_super, num_bands)


def _compute_rope_band_norms(x_rope: np.ndarray, num_bands: int) -> np.ndarray:
    """Compute per-token L2 norm within each RoPE frequency band (phase-invariant)."""
    L, d_rope = x_rope.shape
    if d_rope == 0:
        return np.zeros((L, num_bands), dtype=np.float64)
    assert d_rope % (2 * num_bands) == 0, "d_rope must be divisible by 2 * num_bands"
    band_dim = d_rope // num_bands
    reshaped = x_rope.reshape(L, num_bands, band_dim)
    return np.linalg.norm(reshaped, axis=-1)


def build_rope_block_envelope(
    K: np.ndarray,
    V: np.ndarray,
    d_nope: int,
    block_size: int = 64,
    super_factor: int = 4,
    num_bands: int = 8,
) -> RoPEBlockEnvelope:
    """Build the 2-level phase-invariant RoPE + NoPE upper-bound envelope.

    For every key j in block b:
      q_i^T k_j <= q_i_nope^T mu_b_nope + ||q_i_nope||_2 * R_b_nope
                   + sum_f ||q_{i,f}_rope||_2 * r_{b,f}
    with ZERO violations regardless of relative rotary position (j - i).
    """
    L, d = K.shape
    d_v = V.shape[1]
    d_rope = d - d_nope
    num_blocks = math.ceil(L / block_size)

    mu_nope = np.zeros((num_blocks, d_nope), dtype=np.float64)
    radius_nope = np.zeros((num_blocks,), dtype=np.float64)
    rope_band_max = np.zeros((num_blocks, num_bands), dtype=np.float64)
    mu_full_k = np.zeros((num_blocks, d), dtype=np.float64)
    mu_v = np.zeros((num_blocks, d_v), dtype=np.float64)
    block_counts = np.zeros((num_blocks,), dtype=np.float64)
    block_var = np.zeros((num_blocks,), dtype=np.float64)

    k_rope_norms = _compute_rope_band_norms(K[:, d_nope:], num_bands)

    for b in range(num_blocks):
        s = b * block_size
        e = min(s + block_size, L)
        kb = K[s:e]
        vb = V[s:e]
        kb_nope = kb[:, :d_nope]

        m_nope = np.mean(kb_nope, axis=0)
        mu_nope[b] = m_nope
        radius_nope[b] = float(np.max(np.linalg.norm(kb_nope - m_nope, axis=-1)))
        rope_band_max[b] = np.max(k_rope_norms[s:e], axis=0)

        m_k = np.mean(kb, axis=0)
        mu_full_k[b] = m_k
        mu_v[b] = np.mean(vb, axis=0)
        block_counts[b] = float(e - s)
        diff = kb - m_k
        block_var[b] = float(np.mean(np.sum(diff * diff, axis=-1)) / d)

    num_super = math.ceil(num_blocks / super_factor)
    super_mu_nope = np.zeros((num_super, d_nope), dtype=np.float64)
    super_radius_nope = np.zeros((num_super,), dtype=np.float64)
    super_rope_band_max = np.zeros((num_super, num_bands), dtype=np.float64)

    for sb in range(num_super):
        bs = sb * super_factor
        be = min(bs + super_factor, num_blocks)
        s_mu = np.mean(mu_nope[bs:be], axis=0)
        super_mu_nope[sb] = s_mu
        dists = np.linalg.norm(mu_nope[bs:be] - s_mu, axis=-1) + radius_nope[bs:be]
        super_radius_nope[sb] = float(np.max(dists))
        super_rope_band_max[sb] = np.max(rope_band_max[bs:be], axis=0)

    return RoPEBlockEnvelope(
        block_size=block_size,
        super_factor=super_factor,
        d_nope=d_nope,
        d_rope=d_rope,
        num_bands=num_bands,
        num_blocks=num_blocks,
        mu_nope=mu_nope,
        radius_nope=radius_nope,
        rope_band_max=rope_band_max,
        mu_full_k=mu_full_k,
        mu_v=mu_v,
        block_counts=block_counts,
        block_var=block_var,
        num_super=num_super,
        super_mu_nope=super_mu_nope,
        super_radius_nope=super_radius_nope,
        super_rope_band_max=super_rope_band_max,
    )


def compute_block_upper_bounds(
    Q: np.ndarray,
    env: RoPEBlockEnvelope,
    envelope_slack: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact Level-1 (super-block) and Level-2 (block) logit upper bounds."""
    L, d = Q.shape
    scale = 1.0 / math.sqrt(d)
    q_nope = Q[:, :env.d_nope]
    q_nope_norm = np.linalg.norm(q_nope, axis=-1, keepdims=True)
    q_rope_bands = _compute_rope_band_norms(Q[:, env.d_nope:], env.num_bands)

    super_center = q_nope @ env.super_mu_nope.T
    super_margin = q_nope_norm * env.super_radius_nope[None, :] + q_rope_bands @ env.super_rope_band_max.T
    U_super = (super_center + envelope_slack * super_margin) * scale

    blk_center = q_nope @ env.mu_nope.T
    blk_margin = q_nope_norm * env.radius_nope[None, :] + q_rope_bands @ env.rope_band_max.T
    U_block = (blk_center + envelope_slack * blk_margin) * scale

    return U_super, U_block


# ---------------------------------------------------------------------------
# Novel Algorithm: TC-RoPE-BlockFMM
# ---------------------------------------------------------------------------

def tc_rope_block_fmm_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    d_nope: Optional[int] = None,
    block_m: int = 64,
    block_n: int = 64,
    super_factor: int = 4,
    num_bands: int = 8,
    tau: float = 5.5,
    max_far_slots: int = 64,
    causal: bool = True,
    envelope_slack: float = 1.0,
    use_far_field_fmm: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """TC-RoPE-BlockFMM: Native 64x64 / 128x64 WGMMA-aligned block-sparse attention
    with 2-level phase-invariant RoPE envelope pruning and single-tile far-field
    FMM summary fused into online-softmax tile scheduling.
    """
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    d_v = V.shape[1]
    if d_nope is None:
        d_nope = d // 2
    scale = 1.0 / math.sqrt(d)

    env = build_rope_block_envelope(
        K, V, d_nope=d_nope, block_size=block_n,
        super_factor=super_factor, num_bands=num_bands,
    )
    U_super, U_block = compute_block_upper_bounds(Q, env, envelope_slack=envelope_slack)

    out = np.zeros((L, d_v), dtype=np.float64)
    q_norms_sq = np.sum(Q * Q, axis=-1, keepdims=True)

    total_causal_block_pairs = 0
    active_block_pairs = 0
    l1_pruned_blocks = 0
    far_field_blocks_compressed = 0
    num_q_tiles = math.ceil(L / block_m)

    for qt in range(num_q_tiles):
        m_start = qt * block_m
        m_end = min(m_start + block_m, L)
        bm = m_end - m_start
        q_tile = Q[m_start:m_end]
        q_pos = np.arange(m_start, m_end)[:, None]

        max_blk = math.ceil(m_end / block_n) if causal else env.num_blocks
        total_causal_block_pairs += max_blk

        local_blk_start = m_start // block_n
        local_blocks = set(range(local_blk_start, max_blk))

        # Step 1: Establish exact reference max logit m_ref per query from local blocks
        m_ref = np.full((bm,), -np.inf, dtype=np.float64)
        for b in local_blocks:
            ns = b * block_n
            ne = min(ns + block_n, L)
            s_loc = (q_tile @ K[ns:ne].T) * scale
            if causal and ne > m_start:
                k_pos = np.arange(ns, ne)[None, :]
                s_loc = np.where(k_pos > q_pos, -np.inf, s_loc)
            m_ref = np.maximum(m_ref, np.max(s_loc, axis=-1))

        u_blk_tile = U_block[m_start:m_end, :max_blk]
        thresh = m_ref[:, None] - tau

        # Step 2: 2-Level Hierarchical RoPE-Envelope Pruning
        active_set = set(local_blocks)
        far_blocks: List[int] = []

        num_causal_super = math.ceil(max_blk / super_factor)
        for sb in range(num_causal_super):
            bs = sb * super_factor
            be = min(bs + super_factor, max_blk)
            sb_blocks = [b for b in range(bs, be) if b not in active_set]
            if not sb_blocks:
                continue
            if np.all(U_super[m_start:m_end, sb:sb + 1] < thresh):
                l1_pruned_blocks += len(sb_blocks)
                far_blocks.extend(sb_blocks)
                continue
            for b in sb_blocks:
                if np.all(u_blk_tile[:, b:b + 1] < thresh):
                    far_blocks.append(b)
                else:
                    active_set.add(b)

        active_list = sorted(active_set)
        active_block_pairs += len(active_list)
        far_field_blocks_compressed += len(far_blocks)

        # Step 3: Fused Online-Softmax WGMMA Tile Schedule
        m_i = np.full((bm, 1), -np.inf, dtype=np.float64)
        l_i = np.zeros((bm, 1), dtype=np.float64)
        acc = np.zeros((bm, d_v), dtype=np.float64)

        for b in active_list:
            ns = b * block_n
            ne = min(ns + block_n, L)
            scores = (q_tile @ K[ns:ne].T) * scale
            if causal and ne > m_start:
                k_pos = np.arange(ns, ne)[None, :]
                scores = np.where(k_pos > q_pos, -np.inf, scores)

            tile_max = np.max(scores, axis=-1, keepdims=True)
            m_new = np.maximum(m_i, tile_max)
            alpha = np.where(np.isfinite(m_i), np.exp(m_i - m_new), 0.0)
            p_tile = np.where(np.isfinite(scores), np.exp(scores - m_new), 0.0)

            l_i = l_i * alpha + np.sum(p_tile, axis=-1, keepdims=True)
            acc = acc * alpha + p_tile @ V[ns:ne]
            m_i = m_new

        # 3b. Single-Tile Far-Field FMM Summary (compressed into <= max_far_slots = 64)
        if use_far_field_fmm and far_blocks:
            far_idx = np.array(far_blocks, dtype=np.int64)
            n_far = len(far_idx)
            if n_far <= max_far_slots:
                k_far = env.mu_full_k[far_idx]
                v_far = env.mu_v[far_idx]
                c_far = env.block_counts[far_idx]
                var_far = env.block_var[far_idx]
            else:
                groups = np.array_split(far_idx, max_far_slots)
                k_far = np.zeros((max_far_slots, d), dtype=np.float64)
                v_far = np.zeros((max_far_slots, d_v), dtype=np.float64)
                c_far = np.zeros((max_far_slots,), dtype=np.float64)
                var_far = np.zeros((max_far_slots,), dtype=np.float64)
                for g_i, grp in enumerate(groups):
                    w_g = env.block_counts[grp]
                    c_sum = np.sum(w_g)
                    c_far[g_i] = c_sum
                    k_far[g_i] = (w_g[:, None] * env.mu_full_k[grp]).sum(axis=0) / c_sum
                    v_far[g_i] = (w_g[:, None] * env.mu_v[grp]).sum(axis=0) / c_sum
                    var_far[g_i] = np.sum(w_g * env.block_var[grp]) / c_sum

            q_sq = q_norms_sq[m_start:m_end]
            cumulant = np.minimum(0.5 * (q_sq * var_far[None, :]) / d, 2.0)
            s_far = (q_tile @ k_far.T) * scale + np.log(c_far[None, :]) + cumulant

            tile_max = np.max(s_far, axis=-1, keepdims=True)
            m_new = np.maximum(m_i, tile_max)
            alpha = np.where(np.isfinite(m_i), np.exp(m_i - m_new), 0.0)
            p_far = np.exp(s_far - m_new)

            l_i = l_i * alpha + np.sum(p_far, axis=-1, keepdims=True)
            acc = acc * alpha + p_far @ v_far
            m_i = m_new

        out[m_start:m_end] = acc / l_i

    stats = {
        "active_block_frac": active_block_pairs / max(total_causal_block_pairs, 1),
        "avg_active_blocks_per_qtile": active_block_pairs / max(num_q_tiles, 1),
        "l1_pruned_frac": l1_pruned_blocks / max(total_causal_block_pairs, 1),
        "far_field_block_frac": far_field_blocks_compressed / max(total_causal_block_pairs, 1),
        "num_blocks": float(env.num_blocks),
    }
    return out, stats


# ---------------------------------------------------------------------------
# Baselines: Fixed-Stride Block-Sparse, Naive Unaligned Top-k, SA-FMM-Attn
# ---------------------------------------------------------------------------

def fixed_stride_block_sparse_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    block_size: int = 64,
    stride_blocks: int = 4,
    causal: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Fixed-stride 64x64 WGMMA block-sparse baseline (local block + every stride_blocks)."""
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    d_v = V.shape[1]
    scale = 1.0 / math.sqrt(d)
    num_blocks = math.ceil(L / block_size)

    out = np.zeros((L, d_v), dtype=np.float64)
    total_pairs = 0
    active_pairs = 0

    for qt in range(num_blocks):
        ms = qt * block_size
        me = min(ms + block_size, L)
        q_tile = Q[ms:me]
        bm = me - ms
        q_pos = np.arange(ms, me)[:, None]

        max_blk = qt + 1 if causal else num_blocks
        total_pairs += max_blk
        active = sorted({b for b in range(max_blk) if (b == qt or b % stride_blocks == 0)})
        active_pairs += len(active)

        m_i = np.full((bm, 1), -np.inf, dtype=np.float64)
        l_i = np.zeros((bm, 1), dtype=np.float64)
        acc = np.zeros((bm, d_v), dtype=np.float64)

        for b in active:
            ns = b * block_size
            ne = min(ns + block_size, L)
            scores = (q_tile @ K[ns:ne].T) * scale
            if causal and ne > ms:
                k_pos = np.arange(ns, ne)[None, :]
                scores = np.where(k_pos > q_pos, -np.inf, scores)
            tile_max = np.max(scores, axis=-1, keepdims=True)
            m_new = np.maximum(m_i, tile_max)
            alpha = np.where(np.isfinite(m_i), np.exp(m_i - m_new), 0.0)
            p_tile = np.where(np.isfinite(scores), np.exp(scores - m_new), 0.0)
            l_i = l_i * alpha + np.sum(p_tile, axis=-1, keepdims=True)
            acc = acc * alpha + p_tile @ V[ns:ne]
            m_i = m_new

        out[ms:me] = acc / l_i

    return out, {"active_block_frac": active_pairs / max(total_pairs, 1)}


def naive_unaligned_topk_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    top_k: int = 64,
    causal: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Naive unaligned token-level top-k sparse attention baseline."""
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    scale = 1.0 / math.sqrt(d)

    logits = (Q @ K.T) * scale
    if causal:
        mask = np.triu(np.ones((L, L), dtype=bool), k=1)
        logits = np.where(mask, -np.inf, logits)

    out = np.zeros_like(V, dtype=np.float64)
    for i in range(L):
        avail = i + 1 if causal else L
        k_eff = min(top_k, avail)
        row = logits[i, :avail]
        if k_eff < avail:
            idx = np.argpartition(row, -k_eff)[-k_eff:]
        else:
            idx = np.arange(avail)
        sel = row[idx]
        sel_max = np.max(sel)
        w = np.exp(sel - sel_max)
        w /= np.sum(w)
        out[i] = w @ V[idx]

    return out, {"top_k": float(top_k), "active_token_frac": min(top_k / max(L / 2.0, 1.0), 1.0)}


def sa_fmm_wave12_baseline(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    block_size: int = 256,
    tau: float = 5.5,
    causal: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Wave 12 SA-FMM-Attn baseline (256-token coarse clusters + Cauchy-Schwarz envelope)."""
    return tc_rope_block_fmm_attention(
        Q, K, V,
        d_nope=Q.shape[1],
        block_m=block_size,
        block_n=block_size,
        super_factor=2,
        num_bands=1,
        tau=tau,
        max_far_slots=64,
        causal=causal,
        envelope_slack=1.0,
        use_far_field_fmm=True,
    )


# ---------------------------------------------------------------------------
# Stress-Test & Adversarial Workload Generators
# ---------------------------------------------------------------------------

def generate_niah_workload(
    L: int = 1024,
    d: int = 128,
    d_nope: int = 64,
    num_needles: int = 1,
    beta: float = 8.0,
    cluster_std: float = 0.025,
    seed: int = 42,
) -> Dict[str, object]:
    """Generate a realistic paragraph-coherent clustered KV cache with RoPE
    and distant exact-recall needles at off-stride blocks (b % 4 != 0).

    Super-blocks (256 tokens = 4 WGMMA blocks) share coherent semantic topic centers
    in NoPE space scaled to logit scale `beta`, while needle queries combine a
    local-context component (producing m_ref ~ beta) with an orthogonal needle
    retrieval signature (producing needle logit ~ 1.8 * beta).
    """
    rng = np.random.default_rng(seed)
    d_rope = d - d_nope
    block_size = 64
    super_factor = 4
    num_blocks = math.ceil(L / block_size)
    num_super = math.ceil(num_blocks / super_factor)

    # Orthonormal topic centers for super-blocks + reserved orthogonal needle directions
    raw_basis = rng.standard_normal((d_nope, d_nope))
    q_mat, _ = np.linalg.qr(raw_basis)
    basis = q_mat.T  # (d_nope, d_nope) orthonormal

    bg_scale = math.sqrt(beta * math.sqrt(d))
    K_nope = np.zeros((L, d_nope), dtype=np.float64)
    Q_nope = np.zeros((L, d_nope), dtype=np.float64)

    for b in range(num_blocks):
        s = b * block_size
        e = min(s + block_size, L)
        sb = b // super_factor
        c = basis[sb % (d_nope // 2)]
        K_nope[s:e] = bg_scale * (c[None, :] + cluster_std * rng.standard_normal((e - s, d_nope)))
        Q_nope[s:e] = bg_scale * (c[None, :] + cluster_std * rng.standard_normal((e - s, d_nope)))

    # Background RoPE keys/queries (moderate norm, rotated by position)
    K_rope_raw = 0.10 * bg_scale * rng.standard_normal((L, d_rope)) / math.sqrt(max(d_rope, 1))
    Q_rope_raw = 0.10 * bg_scale * rng.standard_normal((L, d_rope)) / math.sqrt(max(d_rope, 1))
    K_rope = apply_rope(K_rope_raw)
    Q_rope = apply_rope(Q_rope_raw)

    V = rng.standard_normal((L, d)) * 0.25

    # Place needles at off-stride blocks in the first half (never b % 4 == 0)
    candidate_blocks = [b for b in range(1, max(2, num_blocks // 2)) if b % 4 != 0]
    if len(candidate_blocks) < num_needles:
        candidate_blocks = list(range(1, max(num_needles + 1, num_blocks // 2)))

    needle_positions: List[int] = []
    query_positions: List[int] = []
    needle_values: List[np.ndarray] = []

    needle_scale = math.sqrt(1.8 * beta * math.sqrt(d))

    for idx in range(num_needles):
        nb = candidate_blocks[idx % len(candidate_blocks)]
        npos = nb * block_size + 17 + (idx * 7) % 32
        npos = min(npos, L // 2 - 1)
        qpos = L - 1 - idx * 13
        qpos = max(qpos, L // 2)

        # Orthogonal needle signature from upper half of orthonormal basis
        sig_nope = basis[(d_nope // 2) + (idx % (d_nope // 2))]
        sig_rope = rng.standard_normal(d_rope)
        sig_rope /= np.linalg.norm(sig_rope)

        # Needle key: orthogonal to its block's background centroid!
        K_nope[npos] = sig_nope * (0.90 * needle_scale)
        K_rope[npos] = sig_rope * (0.45 * needle_scale)

        # Needle query: retains local-context component (m_ref ~ beta) + needle signature
        local_sb = (qpos // block_size) // super_factor
        local_c = basis[local_sb % (d_nope // 2)]
        Q_nope[qpos] = bg_scale * local_c + sig_nope * (0.90 * needle_scale)
        Q_rope[qpos] = sig_rope * (0.45 * needle_scale)

        v_needle = rng.standard_normal(d)
        v_needle = (v_needle / np.linalg.norm(v_needle)) * 5.0
        V[npos] = v_needle

        needle_positions.append(npos)
        query_positions.append(qpos)
        needle_values.append(v_needle)

    Q = np.concatenate([Q_nope, Q_rope], axis=-1)
    K = np.concatenate([K_nope, K_rope], axis=-1)

    return {
        "Q": Q,
        "K": K,
        "V": V,
        "d_nope": d_nope,
        "needle_positions": needle_positions,
        "query_positions": query_positions,
        "needle_values": needle_values,
        "beta": beta,
    }


def generate_flat_spectrum_workload(
    L: int = 1024,
    d: int = 128,
    d_nope: int = 64,
    seed: int = 123,
) -> Dict[str, object]:
    """Adversarial flat-spectrum high-entropy isotropic white-noise KV workload."""
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((L, d)) * 0.5
    K = rng.standard_normal((L, d)) * 0.5
    V = rng.standard_normal((L, d)) * 0.5
    return {"Q": Q, "K": K, "V": V, "d_nope": d_nope}


# ---------------------------------------------------------------------------
# Metrics: Relative L2, NIAH Recall, Attention Entropy
# ---------------------------------------------------------------------------

def relative_l2_error(approx: np.ndarray, exact: np.ndarray) -> float:
    """Global relative Frobenius / L2 error."""
    num = float(np.linalg.norm(approx - exact))
    den = float(np.linalg.norm(exact)) + 1e-15
    return num / den


def compute_niah_recall(
    approx: np.ndarray,
    exact: np.ndarray,
    query_positions: List[int],
    needle_values: List[np.ndarray],
    cos_threshold: float = 0.95,
) -> Tuple[float, float]:
    """Compute NIAH recall (fraction of needle queries with cosine >= threshold)
    and mean needle-query relative L2 error.
    """
    hits = 0
    needle_errs = []
    for qpos, v_needle in zip(query_positions, needle_values):
        o_app = approx[qpos]
        o_ex = exact[qpos]
        cos_sim = float(np.dot(o_app, o_ex) / (np.linalg.norm(o_app) * np.linalg.norm(o_ex) + 1e-15))
        if cos_sim >= cos_threshold:
            hits += 1
        err = float(np.linalg.norm(o_app - o_ex) / (np.linalg.norm(o_ex) + 1e-15))
        needle_errs.append(err)
    recall = hits / max(len(query_positions), 1)
    mean_err = float(np.mean(needle_errs)) if needle_errs else 0.0
    return recall, mean_err


def normalized_attention_entropy(weights: np.ndarray) -> float:
    """Mean normalized causal attention entropy H(p_i) / ln(i+1) over second half."""
    L = weights.shape[0]
    start = L // 2
    entropies = []
    for i in range(start, L):
        p = weights[i, :i + 1]
        p = p[p > 1e-15]
        h = -float(np.sum(p * np.log(p)))
        entropies.append(h / math.log(i + 1))
    return float(np.mean(entropies))
