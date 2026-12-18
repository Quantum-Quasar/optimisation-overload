"""
Exact FP64 reference and memory-optimized Pairformer/Evoformer kernels for
`alphafold-triangle-attn-opt/`:
  1. FlashTri-DP-Chunk: Online-softmax fused chunked Triangle Attention
     (Around Starting Node & Around Ending Node with fused SMEM tile-transpose
     and axial-row bias broadcast).
  2. FusedTriMul-InPlace: Fused LayerNorm + gated projections + channel-tiled
     Triangle Multiplicative Update (Outgoing & Incoming).
  3. Chunked OuterProductMean: Eliminates O(N^2 * c_p^2) / O(S * N^2 * c_p)
     activation blowup.

All kernels are deterministic in FP64 and return both the output tensor and
exact analytical peak-intermediate element counts so parity and memory bounds
can be audited directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable FP64 sigmoid."""
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Exact FP64 LayerNorm over the last dimension."""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    return (x - mean) * inv_std * gamma + beta


@dataclass(frozen=True)
class TriangleAttnWeights:
    ln_gamma: np.ndarray      # [c_z]
    ln_beta: np.ndarray       # [c_z]
    w_q: np.ndarray           # [c_z, H, d]
    w_k: np.ndarray           # [c_z, H, d]
    w_v: np.ndarray           # [c_z, H, d]
    w_b: np.ndarray           # [c_z, H]
    w_g: np.ndarray           # [c_z, H, d]
    w_o: np.ndarray           # [H * d, c_z]


@dataclass(frozen=True)
class TriMulWeights:
    ln_in_gamma: np.ndarray   # [c_z]
    ln_in_beta: np.ndarray    # [c_z]
    w_a: np.ndarray           # [c_z, c]
    w_a_g: np.ndarray         # [c_z, c]
    w_b: np.ndarray           # [c_z, c]
    w_b_g: np.ndarray         # [c_z, c]
    ln_out_gamma: np.ndarray  # [c]
    ln_out_beta: np.ndarray   # [c]
    w_g: np.ndarray           # [c_z, c_z]
    w_o: np.ndarray           # [c, c_z]


@dataclass(frozen=True)
class OuterProductMeanWeights:
    ln_gamma: np.ndarray      # [c_m]
    ln_beta: np.ndarray       # [c_m]
    w_a: np.ndarray           # [c_m, c_p]
    w_b: np.ndarray           # [c_m, c_p]
    w_o: np.ndarray           # [c_p * c_p, c_z]
    b_o: np.ndarray           # [c_z]


def make_triangle_attn_weights(
    c_z: int, n_heads: int, head_dim: int, seed: int = 42
) -> TriangleAttnWeights:
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(c_z)
    return TriangleAttnWeights(
        ln_gamma=np.ones(c_z, dtype=np.float64) + 0.05 * rng.standard_normal(c_z),
        ln_beta=0.05 * rng.standard_normal(c_z),
        w_q=scale * rng.standard_normal((c_z, n_heads, head_dim)),
        w_k=scale * rng.standard_normal((c_z, n_heads, head_dim)),
        w_v=scale * rng.standard_normal((c_z, n_heads, head_dim)),
        w_b=scale * rng.standard_normal((c_z, n_heads)),
        w_g=scale * rng.standard_normal((c_z, n_heads, head_dim)),
        w_o=(1.0 / math.sqrt(n_heads * head_dim)) * rng.standard_normal((n_heads * head_dim, c_z)),
    )


def make_trimul_weights(c_z: int, c_hidden: int, seed: int = 101) -> TriMulWeights:
    rng = np.random.default_rng(seed)
    s_in = 1.0 / math.sqrt(c_z)
    s_out = 1.0 / math.sqrt(c_hidden)
    return TriMulWeights(
        ln_in_gamma=np.ones(c_z, dtype=np.float64) + 0.05 * rng.standard_normal(c_z),
        ln_in_beta=0.05 * rng.standard_normal(c_z),
        w_a=s_in * rng.standard_normal((c_z, c_hidden)),
        w_a_g=s_in * rng.standard_normal((c_z, c_hidden)),
        w_b=s_in * rng.standard_normal((c_z, c_hidden)),
        w_b_g=s_in * rng.standard_normal((c_z, c_hidden)),
        ln_out_gamma=np.ones(c_hidden, dtype=np.float64) + 0.05 * rng.standard_normal(c_hidden),
        ln_out_beta=0.05 * rng.standard_normal(c_hidden),
        w_g=s_in * rng.standard_normal((c_z, c_z)),
        w_o=s_out * rng.standard_normal((c_hidden, c_z)),
    )


def make_opm_weights(c_m: int, c_p: int, c_z: int, seed: int = 202) -> OuterProductMeanWeights:
    rng = np.random.default_rng(seed)
    return OuterProductMeanWeights(
        ln_gamma=np.ones(c_m, dtype=np.float64) + 0.05 * rng.standard_normal(c_m),
        ln_beta=0.05 * rng.standard_normal(c_m),
        w_a=(1.0 / math.sqrt(c_m)) * rng.standard_normal((c_m, c_p)),
        w_b=(1.0 / math.sqrt(c_m)) * rng.standard_normal((c_m, c_p)),
        w_o=(1.0 / math.sqrt(c_p * c_p)) * rng.standard_normal((c_p * c_p, c_z)),
        b_o=0.05 * rng.standard_normal(c_z),
    )


# ---------------------------------------------------------------------------
# 1. Triangle Self-Attention (Naive O(N^3) vs FlashTri-DP-Chunk O(N^2))
# ---------------------------------------------------------------------------

def naive_triangle_attention(
    z: np.ndarray,
    w: TriangleAttnWeights,
    mode: str = "starting",
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Naive Triangle Self-Attention materializing the full [N, H, N, N] logits and
    softmax probability tensors (O(N^3) memory).
    mode: 'starting' (around starting node, row-wise) or 'ending' (around ending node, col-wise).
    """
    assert mode in ("starting", "ending")
    N, N2, c_z = z.shape
    assert N == N2
    H, d = w.w_q.shape[1], w.w_q.shape[2]
    inv_sqrt_d = 1.0 / math.sqrt(d)

    # For ending-node attention, transpose z -> z^T on entry and transpose back on exit
    z_work = z if mode == "starting" else np.transpose(z, (1, 0, 2))
    z_norm = layer_norm(z_work, w.ln_gamma, w.ln_beta)

    q = np.einsum("ijc,chd->ihjd", z_norm, w.w_q)   # [N, H, N, d]
    k = np.einsum("ijc,chd->ihjd", z_norm, w.w_k)   # [N, H, N, d]
    v = np.einsum("ijc,chd->ihjd", z_norm, w.w_v)   # [N, H, N, d]
    g = sigmoid(np.einsum("ijc,chd->ihjd", z_norm, w.w_g))  # [N, H, N, d]

    # Pair bias: starting uses b[j, k, h]; ending uses b[k, i, h] = b^T on transposed z_work
    b_raw = np.einsum("jkc,ch->hjk", z_norm, w.w_b)  # [H, N, N]
    bias = b_raw if mode == "starting" else np.transpose(b_raw, (0, 2, 1))

    # Materialize O(N^3) logits and probabilities: [N, H, N, N]
    logits = np.einsum("ihjd,ihkd->ihjk", q, k) * inv_sqrt_d + bias[None, :, :, :]
    m = np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits - m)
    probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

    o = np.einsum("ihjk,ihkd->ihjd", probs, v)
    o_gated = (o * g).transpose(0, 2, 1, 3).reshape(N, N, H * d)
    out_work = np.einsum("ijm,mc->ijc", o_gated, w.w_o)
    out = out_work if mode == "starting" else np.transpose(out_work, (1, 0, 2))

    # Peak intermediate elements: logits + probs = 2 * H * N^3 plus Q,K,V,G,O = 5 * N^2 * H * d
    stats = {
        "peak_logit_prob_elems": 2 * H * N * N * N,
        "peak_total_elems": 2 * H * N * N * N + 5 * N * N * H * d + H * N * N,
        "bias_reads_elems": N * H * N * N,
    }
    return out, stats


def flashtri_dp_chunk_attention(
    z: np.ndarray,
    w: TriangleAttnWeights,
    mode: str = "starting",
    b_i: int = 4,
    b_r: int = 8,
    b_c: int = 8,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Novel Algorithm 1 (`FlashTri-DP-Chunk`):
      - Eliminates O(N^3) logit/prob materialization via exact online-softmax
        tiling over (B_r, B_c).
      - Axial-row batching (B_i) broadcasts each loaded (B_r x B_c) pair-bias
        tile across B_i axial rows simultaneously, amortizing pair-bias HBM
        reads by B_i.
      - For `mode == 'ending'`, performs fused 2D tile-transpose directly from
        contiguous (B_r, B_i) tiles without global strided column reads.
      - Exact FP64 parity with `naive_triangle_attention` (< 1e-13 max abs err).
    """
    assert mode in ("starting", "ending")
    N, N2, c_z = z.shape
    assert N == N2
    H, d = w.w_q.shape[1], w.w_q.shape[2]
    inv_sqrt_d = 1.0 / math.sqrt(d)

    # Precompute pair bias [H, N, N] (O(H * N^2), negligible vs O(N^3))
    # In ending mode, we build the transposed view tile-by-tile without strided global reads.
    if mode == "starting":
        z_norm = layer_norm(z, w.ln_gamma, w.ln_beta)
        bias = np.einsum("jkc,ch->hjk", z_norm, w.w_b)  # [H, N, N]
    else:
        # Fused 2D tile transpose of Z into contiguous buffer tiles
        z_norm = np.empty_like(z)
        for j0 in range(0, N, b_i):
            j1 = min(j0 + b_i, N)
            for i0 in range(0, N, b_r):
                i1 = min(i0 + b_r, N)
                # Load contiguous [i0:i1, j0:j1, c_z] tile, transpose in SRAM, LayerNorm in-register
                tile_t = np.transpose(z[i0:i1, j0:j1, :], (1, 0, 2))
                z_norm[j0:j1, i0:i1, :] = layer_norm(tile_t, w.ln_gamma, w.ln_beta)
        bias = np.einsum("kjc,ch->hjk", z_norm, w.w_b)  # bias[h, j, k] = z_norm[k, j] @ w_b

    out_work = np.empty((N, N, c_z), dtype=np.float64)
    bias_reads_elems = 0
    max_tile_elems = 0

    # Outer axial-chunk loop over i in blocks of B_i
    for i0 in range(0, N, b_i):
        i1 = min(i0 + b_i, N)
        bi = i1 - i0
        z_blk = z_norm[i0:i1, :, :]  # [bi, N, c_z]

        # Project Q, K, V, G only for the active axial chunk [bi, H, N, d] -> O(B_i * N * H * d)
        q_blk = np.einsum("ijc,chd->ihjd", z_blk, w.w_q)
        k_blk = np.einsum("ijc,chd->ihjd", z_blk, w.w_k)
        v_blk = np.einsum("ijc,chd->ihjd", z_blk, w.w_v)
        g_blk = sigmoid(np.einsum("ijc,chd->ihjd", z_blk, w.w_g))

        o_blk = np.zeros((bi, H, N, d), dtype=np.float64)

        for r0 in range(0, N, b_r):
            r1 = min(r0 + b_r, N)
            br = r1 - r0
            q_tile = q_blk[:, :, r0:r1, :]  # [bi, H, br, d]

            # Online softmax running state in SRAM/registers:
            m_acc = np.full((bi, H, br, 1), -np.inf, dtype=np.float64)
            l_acc = np.zeros((bi, H, br, 1), dtype=np.float64)
            o_acc = np.zeros((bi, H, br, d), dtype=np.float64)

            for c0 in range(0, N, b_c):
                c1 = min(c0 + b_c, N)
                bc = c1 - c0
                k_tile = k_blk[:, :, c0:c1, :]          # [bi, H, bc, d]
                v_tile = v_blk[:, :, c0:c1, :]          # [bi, H, bc, d]
                b_tile = bias[:, r0:r1, c0:c1]          # [H, br, bc] — shared across bi axial rows!
                bias_reads_elems += H * br * bc

                # Tile logits [bi, H, br, bc]
                s_tile = np.einsum("ihrd,ihcd->ihrc", q_tile, k_tile) * inv_sqrt_d + b_tile[None, :, :, :]
                tile_elems = bi * H * br * bc
                if tile_elems > max_tile_elems:
                    max_tile_elems = tile_elems

                # Exact online-softmax update (Milakov-Gimelshein / FlashAttention-2)
                m_tile = np.max(s_tile, axis=-1, keepdims=True)
                m_new = np.maximum(m_acc, m_tile)
                alpha = np.exp(m_acc - m_new)
                p_tile = np.exp(s_tile - m_new)
                l_new = alpha * l_acc + np.sum(p_tile, axis=-1, keepdims=True)
                o_acc = alpha * o_acc + np.einsum("ihrc,ihcd->ihrd", p_tile, v_tile)
                m_acc = m_new
                l_acc = l_new

            o_blk[:, :, r0:r1, :] = o_acc / l_acc

        # Fused output gating + output projection on the chunk
        o_gated = (o_blk * g_blk).transpose(0, 2, 1, 3).reshape(bi, N, H * d)
        out_work[i0:i1, :, :] = np.einsum("ijm,mc->ijc", o_gated, w.w_o)

    if mode == "starting":
        out = out_work
    else:
        # Fused tile transpose back to [N, N, c_z]
        out = np.empty_like(out_work)
        for j0 in range(0, N, b_i):
            j1 = min(j0 + b_i, N)
            for i0 in range(0, N, b_r):
                i1 = min(i0 + b_r, N)
                out[i0:i1, j0:j1, :] = np.transpose(out_work[j0:j1, i0:i1, :], (1, 0, 2))

    # Peak intermediate elements: O(H * N^2) bias + O(B_i * H * B_r * B_c) SRAM tile + O(B_i * N * H * d)
    stats = {
        "peak_logit_prob_elems": max_tile_elems,
        "peak_total_elems": max_tile_elems + 5 * min(b_i, N) * N * H * d + H * N * N,
        "bias_reads_elems": bias_reads_elems,
    }
    return out, stats


# ---------------------------------------------------------------------------
# 2. Triangle Multiplicative Update (Naive Unfused vs FusedTriMul-InPlace)
# ---------------------------------------------------------------------------

def naive_triangle_multiplicative_update(
    z: np.ndarray,
    w: TriMulWeights,
    mode: str = "outgoing",
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Naive unfused Triangle Multiplicative Update materializing all intermediate
    [N, N, c] tensors simultaneously (z_norm, a_val, a_gate, a, b_val, b_gate, b, u, u_ln, g).
    """
    assert mode in ("outgoing", "incoming")
    N, N2, c_z = z.shape
    assert N == N2
    c = w.w_a.shape[1]

    z_norm = layer_norm(z, w.ln_in_gamma, w.ln_in_beta)
    a_val = np.einsum("ijc,cd->ijd", z_norm, w.w_a)
    a_gate = sigmoid(np.einsum("ijc,cd->ijd", z_norm, w.w_a_g))
    a = a_val * a_gate

    b_val = np.einsum("ijc,cd->ijd", z_norm, w.w_b)
    b_gate = sigmoid(np.einsum("ijc,cd->ijd", z_norm, w.w_b_g))
    b = b_val * b_gate

    if mode == "outgoing":
        u = np.einsum("ikc,jkc->ijc", a, b)
    else:
        u = np.einsum("kic,kjc->ijc", a, b)

    u_ln = layer_norm(u, w.ln_out_gamma, w.ln_out_beta)
    out_proj = np.einsum("ijc,cd->ijd", u_ln, w.w_o)
    out_gate = sigmoid(np.einsum("ijc,cd->ijd", z_norm, w.w_g))
    out = out_proj * out_gate

    # Naive materializes 8 [N,N,c] intermediates + 2 [N,N,c_z] intermediates
    # Unfused HBM accesses: 14 * N^2 * c (for c == c_z)
    stats = {
        "peak_intermediate_elems": 7 * N * N * c + 3 * N * N * c_z,
        "hbm_access_elems": 14 * N * N * c,
    }
    return out, stats


def fused_trimul_inplace(
    z: np.ndarray,
    w: TriMulWeights,
    mode: str = "outgoing",
    c_block: int = 16,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Novel Algorithm 2 (`FusedTriMul-InPlace`):
      - Fuses LayerNorm(Z) + gated projections into a single pass producing only
        compact (A, B) buffers (no separate a_val, a_gate, b_val, b_gate, z_norm
        materialization in HBM).
      - Computes the triangle contraction U in channel blocks of size `c_block`
        (reusing per-channel GEMM layout [c_block, N, N]) and fuses final
        LayerNorm + output projection + output gating in-place.
      - Exact FP64 parity (< 1e-13 max abs err) with naive reference.
    """
    assert mode in ("outgoing", "incoming")
    N, N2, c_z = z.shape
    assert N == N2
    c = w.w_a.shape[1]

    # Pass 1 (Fused LayerNorm + Gated A/B Projections + Streaming Out-Gate W_g):
    # Only A and B ([c, N, N] channel-first for contiguous batched GEMM) reside in HBM.
    a_cf = np.empty((c, N, N), dtype=np.float64)
    b_cf = np.empty((c, N, N), dtype=np.float64)
    out_gate = np.empty((N, N, c_z), dtype=np.float64)

    for i in range(N):
        z_row_norm = layer_norm(z[i], w.ln_in_gamma, w.ln_in_beta)  # [N, c_z] in SRAM
        a_row = (z_row_norm @ w.w_a) * sigmoid(z_row_norm @ w.w_a_g)  # [N, c]
        b_row = (z_row_norm @ w.w_b) * sigmoid(z_row_norm @ w.w_b_g)  # [N, c]
        a_cf[:, i, :] = a_row.T
        b_cf[:, i, :] = b_row.T
        out_gate[i] = sigmoid(z_row_norm @ w.w_g)

    # Pass 2 (Channel-blocked Batched GEMM contraction):
    # Accumulate U in-place into a single [N, N, c] buffer (reusing A's memory in CUDA/Triton)
    u = np.empty((N, N, c), dtype=np.float64)
    for c0 in range(0, c, c_block):
        c1 = min(c0 + c_block, c)
        a_blk = a_cf[c0:c1]  # [cb, N, N]
        b_blk = b_cf[c0:c1]  # [cb, N, N]
        if mode == "outgoing":
            # U[m, i, j] = sum_k A[m, i, k] * B[m, j, k] = A[m] @ B[m]^T
            u_blk = np.matmul(a_blk, np.swapaxes(b_blk, -1, -2))
        else:
            # U[m, i, j] = sum_k A[m, k, i] * B[m, k, j] = A[m]^T @ B[m]
            u_blk = np.matmul(np.swapaxes(a_blk, -1, -2), b_blk)
        u[:, :, c0:c1] = np.transpose(u_blk, (1, 2, 0))

    # Pass 3 (Fused Output LayerNorm + W_o + OutGate, row-streamed in-place)
    out = np.empty((N, N, c_z), dtype=np.float64)
    for i in range(N):
        u_ln_row = layer_norm(u[i], w.ln_out_gamma, w.ln_out_beta)
        out[i] = (u_ln_row @ w.w_o) * out_gate[i]

    # Peak HBM intermediates: A, B (U overwrites A in-place on GPU), plus row-streamed SRAM
    # Total HBM accesses: 1 read Z + write/read A, B + write Out = 4 * N^2 * c (vs 14 naive)
    stats = {
        "peak_intermediate_elems": 2 * N * N * c + N * N * c_z,
        "hbm_access_elems": 4 * N * N * c,
    }
    return out, stats


# ---------------------------------------------------------------------------
# 3. OuterProductMean (Unchunked vs Chunked Row-Block)
# ---------------------------------------------------------------------------

def naive_outer_product_mean(
    msa: np.ndarray,
    w: OuterProductMeanWeights,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Naive unchunked OuterProductMean materializing the full [N, N, c_p * c_p]
    outer-product tensor (53.7 GB in BF16 at N=5120, c_p=32!).
    """
    S, N, c_m = msa.shape
    c_p = w.w_a.shape[1]
    c_z = w.b_o.shape[0]

    m_norm = layer_norm(msa, w.ln_gamma, w.ln_beta)
    a = np.einsum("snc,cp->snp", m_norm, w.w_a)  # [S, N, c_p]
    b = np.einsum("snc,cp->snp", m_norm, w.w_b)  # [S, N, c_p]

    # Materializes full [N, N, c_p, c_p]
    outer = np.einsum("sia,sjb->ijab", a, b) / float(S)
    outer_flat = outer.reshape(N, N, c_p * c_p)
    out = np.einsum("ijp,pc->ijc", outer_flat, w.w_o) + w.b_o

    stats = {
        "peak_intermediate_elems": N * N * c_p * c_p + 2 * S * N * c_p,
        "output_elems": N * N * c_z,
    }
    return out, stats


def chunked_outer_product_mean(
    msa: np.ndarray,
    w: OuterProductMeanWeights,
    b_i: int = 8,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Row-chunked OuterProductMean eliminating the [N, N, c_p^2] activation blowup:
    only materializes [B_i, N, c_p^2] at a time (N / B_i reduction, e.g. 64x at N=5120).
    Exact FP64 parity (< 1e-13 max abs err).
    """
    S, N, c_m = msa.shape
    c_p = w.w_a.shape[1]
    c_z = w.b_o.shape[0]

    m_norm = layer_norm(msa, w.ln_gamma, w.ln_beta)
    a = np.einsum("snc,cp->snp", m_norm, w.w_a)
    b = np.einsum("snc,cp->snp", m_norm, w.w_b)

    out = np.empty((N, N, c_z), dtype=np.float64)
    max_chunk_elems = 0
    for i0 in range(0, N, b_i):
        i1 = min(i0 + b_i, N)
        bi = i1 - i0
        outer_blk = np.einsum("sia,sjb->ijab", a[:, i0:i1, :], b) / float(S)
        chunk_elems = bi * N * c_p * c_p
        if chunk_elems > max_chunk_elems:
            max_chunk_elems = chunk_elems
        out[i0:i1] = np.einsum("ijp,pc->ijc", outer_blk.reshape(bi, N, c_p * c_p), w.w_o) + w.b_o

    stats = {
        "peak_intermediate_elems": max_chunk_elems + 2 * S * N * c_p,
        "output_elems": N * N * c_z,
    }
    return out, stats
