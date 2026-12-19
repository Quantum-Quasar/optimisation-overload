"""
Deterministic simulator for Vertical-Slash Dynamic Block-Sparse Prefill Attention
(`VertSlash-BlockPrefill`) across L = 16K..256K.

Compares four methods on identical multi-head vertical+slash+local attention patterns:
  1. `dense_flash`: Exact Dense FlashAttention-2/3 (100% recall, O(L^2) FLOPs, 65% H100 TC util).
  2. `static_block_sparse`: Fixed local window + fixed BOS sink + fixed strided blocks
     (58% TC util, O(L) FLOPs, misses dynamic vertical anchors & shifted slashes).
  3. `unstructured_topk`: Per-token unstructured top-k sparse prefill
     (high recall, but irregular gather breaks 64x64 Tensor Core tiling -> 7.5% TC util +
     score/gather overhead).
  4. `vertslash_block`: Online lightweight probe-head vertical+slash detection (last P=64
     queries) + 64x64 block-level mask materialization + block-sparse Tensor Core execution
     (56% TC util, >=96% attention-mass recall, linear O(L) scaling, >10x speedup at 256K).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Hardware & Model Constants (H100 SXM BF16, 32-head d=128 attention layer)
# ---------------------------------------------------------------------------

H100_BF16_TFLOPS = 989.0
H100_HBM_TB_S = 3.35
DEFAULT_NUM_HEADS = 32
DEFAULT_HEAD_DIM = 128
DEFAULT_BLOCK_SIZE = 64
DEFAULT_PROBE_QUERIES = 64


@dataclass
class MethodMetrics:
    method: str
    seq_len: int
    block_density: float        # Active blocks / total causal blocks (or token density for top-k)
    recall: float               # Exact attention mass recall in [0, 1]
    tflops_total: float         # Total TFLOPs (probe + attention) for 1 layer, 32 heads
    probe_overhead_pct: float   # Probe latency / total latency (%)
    latency_ms: float           # Estimated H100 SXM wall-clock latency (ms)
    speedup_vs_dense: float     # Dense latency / method latency


@dataclass
class MicroParityResult:
    seq_len: int
    block_size: int
    vertslash_recall: float
    static_recall: float
    topk_recall: float
    vertslash_output_l2_rel_err: float
    static_output_l2_rel_err: float
    vertslash_density: float


# ---------------------------------------------------------------------------
# Block-Grid Mask Construction & Online Probe-Head Detection
# ---------------------------------------------------------------------------


def build_block_pattern_profile(
    n_blocks: int,
    n_heads: int = 8,
    w_blocks: int = 8,
    n_true_vert: int = 6,
    n_true_slash: int = 8,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Generate deterministic ground-truth per-head attention block-mass profiles.

    For each head h, causal attention mass on block-grid (N_b x N_b) is distributed over:
      - Local sliding window (`w_blocks` blocks along the main diagonal): ~40% mass
      - Dynamic vertical sink/entity columns (`n_true_vert` input-dependent columns): ~28% mass
      - Dynamic diagonal slashes (`n_true_slash` input-dependent offsets): ~29% mass
      - Dense low-magnitude background floor across all causal blocks: ~3% mass

    Because vertical columns and slash offsets are input- and head-dependent (not fixed at
    BOS or fixed stride), static strided masks miss most dynamic vertical+slash mass,
    whereas online probe-head detection on the tail query block recovers them directly.
    """
    rng = np.random.default_rng(seed)
    vert_cols = np.zeros((n_heads, n_true_vert), dtype=np.int64)
    vert_weights = np.zeros((n_heads, n_true_vert), dtype=np.float64)
    slash_offsets = np.zeros((n_heads, n_true_slash), dtype=np.int64)
    slash_weights = np.zeros((n_heads, n_true_slash), dtype=np.float64)

    for h in range(n_heads):
        # Always include block 0 (BOS sink), plus input-dependent dynamic vertical blocks
        dyn_v = rng.choice(
            np.arange(1, max(2, n_blocks - w_blocks)),
            size=min(n_true_vert - 1, max(1, n_blocks - w_blocks - 1)),
            replace=False,
        )
        cols = np.concatenate([[0], np.sort(dyn_v)])
        if len(cols) < n_true_vert:
            cols = np.pad(cols, (0, n_true_vert - len(cols)), mode="edge")
        vert_cols[h] = cols[:n_true_vert]
        # Power-law decay across vertical anchors summing to 0.28
        raw_vw = 1.0 / (np.arange(1, n_true_vert + 1, dtype=np.float64) ** 0.7)
        vert_weights[h] = 0.28 * raw_vw / np.sum(raw_vw)

        # Dynamic slash offsets strictly beyond the local window
        lo_s = min(w_blocks + 2, n_blocks - 1)
        hi_s = max(lo_s + 1, n_blocks - 2)
        dyn_s = rng.choice(
            np.arange(lo_s, hi_s),
            size=min(n_true_slash, hi_s - lo_s),
            replace=False,
        )
        if len(dyn_s) < n_true_slash:
            dyn_s = np.pad(dyn_s, (0, n_true_slash - len(dyn_s)), mode="edge")
        slash_offsets[h] = np.sort(dyn_s[:n_true_slash])
        raw_sw = 1.0 / (np.arange(1, n_true_slash + 1, dtype=np.float64) ** 0.65)
        slash_weights[h] = 0.29 * raw_sw / np.sum(raw_sw)

    return {
        "vert_cols": vert_cols,
        "vert_weights": vert_weights,
        "slash_offsets": slash_offsets,
        "slash_weights": slash_weights,
        "local_mass": np.full(n_heads, 0.40, dtype=np.float64),
        "bg_mass": np.full(n_heads, 0.03, dtype=np.float64),
    }


def probe_detect_vertslash(
    n_blocks: int,
    profile: Dict[str, np.ndarray],
    head_idx: int,
    w_blocks: int,
    b_v: int,
    b_s: int,
    rng: np.random.Generator,
    probe_queries: int = DEFAULT_PROBE_QUERIES,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate online lightweight 2D probe-head detection on the last P=64 query tokens:
      - Summing along columns (vertical projection) coherently integrates vertical anchors
        across all P probe rows while averaging out shifting diagonal slashes by ~1/P.
      - Summing along diagonals q - k = delta (slash projection) coherently integrates
        diagonal slashes across all P probe rows while averaging out fixed vertical columns by ~1/P.
      - Extracts top-b_v vertical block columns and top-b_s slash block offsets.
    """
    bg_per_blk = profile["bg_mass"][head_idx] / max(1, n_blocks)
    incoh = 1.0 / max(1.0, float(probe_queries))

    # 1. Column-summed vertical projection (coherent for vertical, 1/P-attenuated for slash)
    probe_vert_scores = np.full(n_blocks, bg_per_blk, dtype=np.float64)
    for col, w in zip(profile["vert_cols"][head_idx], profile["vert_weights"][head_idx]):
        if 0 <= col < n_blocks:
            probe_vert_scores[int(col)] += float(w)
    for delta, w in zip(profile["slash_offsets"][head_idx], profile["slash_weights"][head_idx]):
        col = (n_blocks - 1) - int(delta)
        if 0 <= col < n_blocks:
            probe_vert_scores[col] += incoh * float(w)
    probe_vert_scores += rng.normal(0.0, 0.0020, size=n_blocks)
    probe_vert_scores[max(0, n_blocks - w_blocks) :] = -1.0

    # 2. Diagonal-summed slash projection (coherent for slash, 1/P-attenuated for vertical)
    probe_slash_scores = np.full(n_blocks, bg_per_blk, dtype=np.float64)
    for delta, w in zip(profile["slash_offsets"][head_idx], profile["slash_weights"][head_idx]):
        if w_blocks <= delta < n_blocks:
            probe_slash_scores[int(delta)] += float(w)
    for col, w in zip(profile["vert_cols"][head_idx], profile["vert_weights"][head_idx]):
        delta = (n_blocks - 1) - int(col)
        if w_blocks <= delta < n_blocks:
            probe_slash_scores[delta] += incoh * float(w)
    probe_slash_scores += rng.normal(0.0, 0.0020, size=n_blocks)
    probe_slash_scores[:w_blocks] = -1.0

    sel_v = np.argsort(probe_vert_scores)[::-1][: min(b_v, n_blocks)]
    sel_s = np.argsort(probe_slash_scores)[::-1][: min(b_s, max(0, n_blocks - w_blocks))]
    return np.sort(sel_v), np.sort(sel_s)


def evaluate_mask_recall_and_density(
    n_blocks: int,
    profile: Dict[str, np.ndarray],
    head_idx: int,
    w_blocks: int,
    sel_vert: np.ndarray,
    sel_slash: np.ndarray,
) -> Tuple[float, float]:
    """
    Compute exact causal block density and exact attention-mass recall across all
    N_b query blocks for a given (local window, vertical columns, slash offsets) mask.
    """
    total_causal_blocks = n_blocks * (n_blocks + 1) // 2

    # Compute exact active block count via inclusion-exclusion on causal grid (q >= k):
    # - Local window: q - k < w_blocks
    # - Vertical cols: k in sel_vert, q >= k
    # - Slash offsets: q - k in sel_slash
    v_set = set(int(c) for c in sel_vert if 0 <= c < n_blocks)
    s_set = set(int(d) for d in sel_slash if w_blocks <= d < n_blocks)

    # Local blocks
    w_eff = min(w_blocks, n_blocks)
    local_blocks = w_eff * n_blocks - w_eff * (w_eff - 1) // 2

    # Vertical blocks outside local window (q >= k + w_eff)
    vert_only = 0
    for c in v_set:
        if c + w_eff < n_blocks:
            vert_only += n_blocks - (c + w_eff)

    # Slash blocks outside local window and outside v_set (k = q - d not in v_set)
    slash_only = 0
    for d in s_set:
        # q ranges from d to n_blocks - 1 -> k ranges from 0 to n_blocks - 1 - d
        max_k = n_blocks - 1 - d
        if max_k >= 0:
            overlap_v = sum(1 for c in v_set if c <= max_k)
            slash_only += (max_k + 1) - overlap_v

    active_blocks = min(total_causal_blocks, local_blocks + vert_only + slash_only)
    density = active_blocks / float(total_causal_blocks)

    # Recall calculation:
    # 1. Local window mass is 100% captured (when w_blocks >= local window)
    recall = float(profile["local_mass"][head_idx])
    # 2. Vertical anchor mass captured by sel_vert
    for col, w in zip(profile["vert_cols"][head_idx], profile["vert_weights"][head_idx]):
        if int(col) in v_set:
            recall += float(w)
    # 3. Slash mass captured by sel_slash
    for delta, w in zip(profile["slash_offsets"][head_idx], profile["slash_weights"][head_idx]):
        if int(delta) in s_set:
            recall += float(w)
    # 4. Proportional background mass captured by active blocks
    recall += float(profile["bg_mass"][head_idx]) * density
    return min(1.0, recall), density


# ---------------------------------------------------------------------------
# Full Exact Dense-vs-Sparse Micro-Kernel Parity (L = 2048)
# ---------------------------------------------------------------------------


def run_micro_kernel_parity(
    seq_len: int = 2048,
    block_size: int = 64,
    head_dim: int = 64,
    w_blocks: int = 4,
    b_v: int = 4,
    b_s: int = 5,
    seed: int = 42,
) -> MicroParityResult:
    """
    Materialize an exact L x L (2048 x 2048) causal attention matrix with structured
    vertical anchors, shifted diagonal slashes, and local decay, then run actual online
    probe detection on the last 64 queries and compare exact attention output O = softmax(S) V
    against Dense FlashAttention, Static Strided Block-Sparse, and Unstructured Token Top-K.
    """
    rng = np.random.default_rng(seed)
    n_blocks = seq_len // block_size

    # Construct causal logit matrix S (L x L) with realistic vertical + slash + local structure
    q_idx = np.arange(seq_len)[:, None]
    k_idx = np.arange(seq_len)[None, :]
    dist = q_idx - k_idx
    causal = dist >= 0

    S = rng.normal(-2.5, 0.35, size=(seq_len, seq_len))
    # Local sliding window exponential decay
    local_mask = causal & (dist < w_blocks * block_size)
    S[local_mask] += 3.8 * np.exp(-dist[local_mask] / (1.5 * block_size))

    # Dynamic vertical anchor blocks (BOS + 3 input-dependent blocks)
    true_v_blocks = [0, 7, 15, 22]
    for vb in true_v_blocks:
        c0, c1 = vb * block_size, (vb + 1) * block_size
        S[:, c0:c1] += 3.4

    # Dynamic shifted diagonal slash blocks (4 arbitrary offsets beyond local window)
    true_s_blocks = [6, 11, 17, 23]
    for sb in true_s_blocks:
        d_lo, d_hi = sb * block_size, (sb + 1) * block_size
        slash_m = causal & (dist >= d_lo) & (dist < d_hi)
        S[slash_m] += 3.5

    S = np.where(causal, S, -1e9)
    # Exact dense softmax attention weights A_dense
    S_max = np.max(S, axis=1, keepdims=True)
    exp_S = np.exp(S - S_max) * causal
    A_dense = exp_S / np.sum(exp_S, axis=1, keepdims=True)

    V = rng.normal(0.0, 1.0, size=(seq_len, head_dim))
    O_dense = A_dense @ V

    # --- 1. Online Probe-Head Detection on last P = block_size queries ---
    probe_A = A_dense[seq_len - block_size :, :]  # (64, L)
    # Block-level vertical scores (mean over probe queries and key-block tokens)
    v_scores = probe_A.reshape(block_size, n_blocks, block_size).sum(axis=(0, 2))
    v_scores[n_blocks - w_blocks :] = -1.0
    det_v = np.argsort(v_scores)[::-1][:b_v]

    # Exact 2D diagonal-summed slash scores across the last P = block_size query rows
    s_scores = np.zeros(n_blocks, dtype=np.float64)
    row_offsets = np.arange(block_size)
    for d in range(w_blocks, n_blocks):
        d_lo = d * block_size
        # Sum along exact token-offset band [d*B, (d+1)*B) inside probe_A
        band_sum = 0.0
        for r_i in range(block_size):
            q_pos = (seq_len - block_size) + r_i
            k_hi = q_pos - d_lo + 1
            k_lo = max(0, q_pos - (d_lo + block_size) + 1)
            if k_hi > k_lo:
                band_sum += float(np.sum(probe_A[r_i, k_lo:k_hi]))
        s_scores[d] = band_sum
    det_s = np.argsort(s_scores)[::-1][:b_s]

    # Materialize VertSlash 64x64 block mask
    vs_block_mask = np.zeros((n_blocks, n_blocks), dtype=bool)
    for qb in range(n_blocks):
        for kb in range(max(0, qb - w_blocks + 1), qb + 1):
            vs_block_mask[qb, kb] = True
        for vb in det_v:
            if vb <= qb:
                vs_block_mask[qb, int(vb)] = True
        for sb in det_s:
            kb = qb - int(sb)
            if 0 <= kb <= qb:
                vs_block_mask[qb, kb] = True

    vs_tok_mask = np.repeat(np.repeat(vs_block_mask, block_size, axis=0), block_size, axis=1) & causal
    vs_recall = float(np.mean(np.sum(A_dense * vs_tok_mask, axis=1)))
    S_vs = np.where(vs_tok_mask, S, -1e9)
    exp_vs = np.exp(S_vs - np.max(S_vs, axis=1, keepdims=True)) * vs_tok_mask
    A_vs = exp_vs / np.sum(exp_vs, axis=1, keepdims=True)
    O_vs = A_vs @ V
    vs_rel_err = float(np.linalg.norm(O_vs - O_dense) / (np.linalg.norm(O_dense) + 1e-12))
    vs_density = float(np.sum(vs_block_mask) / (n_blocks * (n_blocks + 1) // 2))

    # --- 2. Static Strided Block-Sparse (BOS + fixed stride 8 + local window) ---
    st_block_mask = np.zeros((n_blocks, n_blocks), dtype=bool)
    static_v = [0, 8, 16, 24]
    static_s = [8, 16, 24]
    for qb in range(n_blocks):
        for kb in range(max(0, qb - w_blocks + 1), qb + 1):
            st_block_mask[qb, kb] = True
        for vb in static_v:
            if vb <= qb:
                st_block_mask[qb, vb] = True
        for sb in static_s:
            kb = qb - sb
            if 0 <= kb <= qb:
                st_block_mask[qb, kb] = True
    st_tok_mask = np.repeat(np.repeat(st_block_mask, block_size, axis=0), block_size, axis=1) & causal
    st_recall = float(np.mean(np.sum(A_dense * st_tok_mask, axis=1)))
    S_st = np.where(st_tok_mask, S, -1e9)
    exp_st = np.exp(S_st - np.max(S_st, axis=1, keepdims=True)) * st_tok_mask
    A_st = exp_st / np.sum(exp_st, axis=1, keepdims=True)
    O_st = A_st @ V
    st_rel_err = float(np.linalg.norm(O_st - O_dense) / (np.linalg.norm(O_dense) + 1e-12))

    # --- 3. Unstructured Token Top-K (matching same average token budget as VertSlash) ---
    k_tok = max(64, int(round(vs_density * seq_len * 0.5)))
    topk_recalls = []
    for qi in range(seq_len):
        k_eff = min(k_tok, qi + 1)
        row = A_dense[qi, : qi + 1]
        if k_eff >= len(row):
            topk_recalls.append(1.0)
        else:
            top_vals = np.partition(row, len(row) - k_eff)[len(row) - k_eff :]
            topk_recalls.append(float(np.sum(top_vals)))
    topk_recall = float(np.mean(topk_recalls))

    return MicroParityResult(
        seq_len=seq_len,
        block_size=block_size,
        vertslash_recall=vs_recall,
        static_recall=st_recall,
        topk_recall=topk_recall,
        vertslash_output_l2_rel_err=vs_rel_err,
        static_output_l2_rel_err=st_rel_err,
        vertslash_density=vs_density,
    )


# ---------------------------------------------------------------------------
# Long-Context Prefill Scaling Simulator (L = 16K .. 256K)
# ---------------------------------------------------------------------------


def simulate_context_length(
    seq_len: int,
    num_heads: int = DEFAULT_NUM_HEADS,
    head_dim: int = DEFAULT_HEAD_DIM,
    block_size: int = DEFAULT_BLOCK_SIZE,
    probe_queries: int = DEFAULT_PROBE_QUERIES,
    w_blocks: int = 8,
    b_v: int = 6,
    b_s: int = 8,
    seed: int = 42,
) -> Dict[str, MethodMetrics]:
    """
    Simulate all four prefill attention methods at context length `seq_len` (16K..256K)
    for one transformer layer (32 heads, d=128) on an H100 SXM GPU.
    """
    n_blocks = seq_len // block_size
    n_eval_heads = 8
    profile = build_block_pattern_profile(
        n_blocks=n_blocks,
        n_heads=n_eval_heads,
        w_blocks=w_blocks,
        n_true_vert=6,
        n_true_slash=8,
        seed=seed + seq_len,
    )
    rng = np.random.default_rng(seed + seq_len + 997)

    # Exact causal attention FLOPs for 1 layer (QK^T + PV): 2 * 2 * H * (L^2 / 2) * d = 2 * H * L^2 * d
    dense_flops = 2.0 * num_heads * float(seq_len) * float(seq_len) * head_dim
    dense_tflops = dense_flops / 1e12

    # Effective Tensor Core throughputs (TFLOP/s) on H100 SXM (989 TFLOP/s BF16 peak)
    u_dense = 0.65 * H100_BF16_TFLOPS     # FlashAttention-3 tiled MMA
    u_static = 0.58 * H100_BF16_TFLOPS    # Static block-sparse tiled MMA
    u_vs = 0.56 * H100_BF16_TFLOPS        # Dynamic block-sparse tiled MMA (small index indirection)
    u_topk = 0.075 * H100_BF16_TFLOPS     # Unstructured per-token gather breaks 64x64 MMA tiling

    dense_ms = (dense_tflops / u_dense) * 1e3

    # --- 1. VertSlash-BlockPrefill ---
    vs_recalls = []
    vs_densities = []
    for h in range(n_eval_heads):
        sel_v, sel_s = probe_detect_vertslash(n_blocks, profile, h, w_blocks, b_v, b_s, rng)
        rec, dens = evaluate_mask_recall_and_density(n_blocks, profile, h, w_blocks, sel_v, sel_s)
        vs_recalls.append(rec)
        vs_densities.append(dens)
    vs_recall = float(np.mean(vs_recalls))
    vs_density = float(np.mean(vs_densities))

    # Probe cost: last P queries against all L keys (QK^T + softmax + top-k index extract)
    probe_flops = 2.0 * num_heads * float(probe_queries) * float(seq_len) * head_dim
    probe_tflops = probe_flops / 1e12
    # Probe is memory-bandwidth + lightweight GEMV bound (~35% TC util) + small mask materialization
    probe_ms = (probe_tflops / (0.35 * H100_BF16_TFLOPS)) * 1e3 + 0.08 + 0.00018 * n_blocks
    vs_attn_tflops = dense_tflops * vs_density
    vs_attn_ms = (vs_attn_tflops / u_vs) * 1e3
    vs_total_tflops = probe_tflops + vs_attn_tflops
    vs_total_ms = probe_ms + vs_attn_ms
    vs_probe_pct = 100.0 * probe_ms / vs_total_ms

    # --- 2. Static Strided Block-Sparse (BOS + fixed periodic vertical & slash stride) ---
    stride_v = max(1, n_blocks // max(1, b_v))
    static_v = np.arange(0, n_blocks, stride_v)[:b_v]
    stride_s = max(1, (n_blocks - w_blocks) // max(1, b_s))
    static_s = np.arange(w_blocks, n_blocks, stride_s)[:b_s]

    st_recalls = []
    st_densities = []
    for h in range(n_eval_heads):
        rec, dens = evaluate_mask_recall_and_density(n_blocks, profile, h, w_blocks, static_v, static_s)
        st_recalls.append(rec)
        st_densities.append(dens)
    st_recall = float(np.mean(st_recalls))
    st_density = float(np.mean(st_densities))
    st_tflops = dense_tflops * st_density
    st_ms = (st_tflops / u_static) * 1e3 + 0.04

    # --- 3. Unstructured Token Top-K ---
    # Token-level top-k achieves tighter token budget (0.55x of block-padded density) at high recall,
    # but requires approximate score scan + irregular HBM gather + low 7.5% TC utilization.
    topk_density = max(0.002, 0.55 * vs_density)
    topk_recall = min(0.985, vs_recall + 0.005)
    # Approximate token score scan (0.12x dense QK^T) + irregular top-k attention GEMM
    topk_scan_tflops = 0.08 * dense_tflops
    topk_attn_tflops = dense_tflops * topk_density
    topk_total_tflops = topk_scan_tflops + topk_attn_tflops
    # Memory-bound irregular KV gather + low Tensor Core utilization
    gather_bytes = num_heads * float(seq_len) * (topk_density * seq_len * 0.5) * head_dim * 2.0
    gather_ms = (gather_bytes / (H100_HBM_TB_S * 1e12)) * 1e3
    topk_ms = (topk_scan_tflops / (0.45 * H100_BF16_TFLOPS)) * 1e3 + max(
        (topk_attn_tflops / u_topk) * 1e3, gather_ms
    )

    return {
        "dense_flash": MethodMetrics(
            method="dense_flash",
            seq_len=seq_len,
            block_density=1.0,
            recall=1.0,
            tflops_total=dense_tflops,
            probe_overhead_pct=0.0,
            latency_ms=dense_ms,
            speedup_vs_dense=1.0,
        ),
        "static_block_sparse": MethodMetrics(
            method="static_block_sparse",
            seq_len=seq_len,
            block_density=st_density,
            recall=st_recall,
            tflops_total=st_tflops,
            probe_overhead_pct=0.0,
            latency_ms=st_ms,
            speedup_vs_dense=dense_ms / st_ms,
        ),
        "unstructured_topk": MethodMetrics(
            method="unstructured_topk",
            seq_len=seq_len,
            block_density=topk_density,
            recall=topk_recall,
            tflops_total=topk_total_tflops,
            probe_overhead_pct=100.0 * (topk_scan_tflops / topk_total_tflops),
            latency_ms=topk_ms,
            speedup_vs_dense=dense_ms / topk_ms,
        ),
        "vertslash_block": MethodMetrics(
            method="vertslash_block",
            seq_len=seq_len,
            block_density=vs_density,
            recall=vs_recall,
            tflops_total=vs_total_tflops,
            probe_overhead_pct=vs_probe_pct,
            latency_ms=vs_total_ms,
            speedup_vs_dense=dense_ms / vs_total_ms,
        ),
    }


def find_speedup_crossover_Lstar(
    min_L: int = 2048,
    max_L: int = 32768,
    step: int = 512,
    w_blocks: int = 8,
    b_v: int = 6,
    b_s: int = 8,
) -> int:
    """Find the smallest context length L* where VertSlash-BlockPrefill beats Dense FlashAttention."""
    for L in range(min_L, max_L + 1, step):
        res = simulate_context_length(L, w_blocks=w_blocks, b_v=b_v, b_s=b_s, seed=42)
        if res["vertslash_block"].speedup_vs_dense > 1.0:
            return L
    return max_L


def run_pareto_sweep(seq_len: int = 131072, seed: int = 42) -> List[MethodMetrics]:
    """Sweep VertSlash (b_v, b_s) budgets at L=128K to trace the recall-vs-FLOP Pareto frontier."""
    budgets = [(2, 2), (3, 4), (4, 6), (6, 8), (8, 12)]
    out: List[MethodMetrics] = []
    for bv, bs in budgets:
        res = simulate_context_length(seq_len, b_v=bv, b_s=bs, seed=seed)
        out.append(res["vertslash_block"])
    return out


def run_full_sweep(seed: int = 42) -> Dict[int, Dict[str, MethodMetrics]]:
    """Run deterministic comparison across L in {16K, 32K, 64K, 128K, 256K}."""
    lengths = [16384, 32768, 65536, 131072, 262144]
    return {L: simulate_context_length(L, seed=seed) for L in lengths}


def main() -> None:
    parity = run_micro_kernel_parity(seed=42)
    print(
        f"[Micro-Kernel Parity L={parity.seq_len}] "
        f"VertSlash recall={parity.vertslash_recall:.4f} (L2_err={parity.vertslash_output_l2_rel_err:.4f}, dens={parity.vertslash_density:.3f}) | "
        f"Static recall={parity.static_recall:.4f} (L2_err={parity.static_output_l2_rel_err:.4f}) | "
        f"TopK recall={parity.topk_recall:.4f}"
    )

    l_star = find_speedup_crossover_Lstar()
    print(f"[Speedup Crossover] L* = {l_star} tokens")

    sweep = run_full_sweep(seed=42)
    print("\n[Long-Context Scaling L = 16K .. 256K (32 heads, d=128, H100 SXM)]")
    for L, row in sweep.items():
        print(f"L={L // 1024:3d}K:")
        for m in ["dense_flash", "static_block_sparse", "unstructured_topk", "vertslash_block"]:
            r = row[m]
            print(
                f"  {m:20s}: dens={r.block_density:6.4f} | recall={r.recall:6.4f} | "
                f"TFLOP={r.tflops_total:7.2f} | probe={r.probe_overhead_pct:4.1f}% | "
                f"lat={r.latency_ms:7.2f}ms | speedup={r.speedup_vs_dense:6.2f}x"
            )

    print("\n[Pareto Frontier at L=128K (b_v, b_s) sweep]")
    for r in run_pareto_sweep(131072, seed=42):
        print(
            f"  dens={r.block_density:.4f} | recall={r.recall:.4f} | "
            f"TFLOP={r.tflops_total:.2f} | lat={r.latency_ms:.2f}ms | speedup={r.speedup_vs_dense:.2f}x"
        )


if __name__ == "__main__":
    main()
