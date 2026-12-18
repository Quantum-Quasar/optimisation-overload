"""Exact distributed online-softmax causal attention for Chunked Prefill + CP + Prefix Cache.

Implements bit-exact/FP64-exact reference and distributed CP kernels:
  1. reference_causal_prefill_with_prefix: Monolithic exact causal attention for suffix [P, L).
  2. contiguous_chunk_cp_attention: Dead End 1 (contiguous rank splitting per chunk).
  3. static_global_zigzag_prefix_attention: Dead End 2 (static 2*CP Zig-Zag over [0, L),
     skipping cached prefix [0, P) without re-balancing).
  4. prefix_aware_zigzag_chunk_cp_attention: Novel Method 1 (dynamic 2*CP Zig-Zag over each
     uncached chunk [P_m, P_m + C_m) with uniform cached-KV sharding).
  5. hier2d_prefix_zigzag_chunk_cp_attention: Novel Method 2 (2D Ulysses-intra x Prefix-Aware
     Zig-Zag Ring-inter with adaptive Pass-KV or Pass-Q Stationary-KV online softmax).

All distributed methods return both the exact output tensor O for the uncached suffix [P, L)
and the exact per-rank causal token-pair work counts (Q*K dot products) to verify load balance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class DistributedAttnResult:
    output: np.ndarray            # [U, H_q, d] output for uncached suffix [P, L)
    per_rank_work: np.ndarray     # [CP] exact causal (q, k) pair count per rank
    imbalance_factor: float       # max(per_rank_work) / mean(per_rank_work)
    active_ranks: int             # number of ranks with non-zero work
    mode: str                     # algorithm label


def _gqa_expand_kv(kv: np.ndarray, h_q: int) -> np.ndarray:
    """Expand KV from [T, H_kv, d] to [T, H_q, d] for GQA."""
    h_kv = kv.shape[1]
    assert h_q % h_kv == 0, f"H_q={h_q} must be divisible by H_kv={h_kv}"
    group = h_q // h_kv
    return np.repeat(kv, group, axis=1)


def _online_softmax_update(
    o_acc: np.ndarray,
    m_acc: np.ndarray,
    l_acc: np.ndarray,
    q_blk: np.ndarray,
    k_blk: np.ndarray,
    v_blk: np.ndarray,
    q_pos: np.ndarray,
    k_pos: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact FlashAttention-style online softmax update for one (Q_blk, KV_blk) tile.

    Args:
        o_acc: [Tq, H, d] unnormalized or normalized running output (here normalized)
        m_acc: [Tq, H] running max logit
        l_acc: [Tq, H] running sum of exp(logits - m)
        q_blk: [Tq, H, d]
        k_blk: [Tk, H, d] (already GQA-expanded to H)
        v_blk: [Tk, H, d]
        q_pos: [Tq] global token positions
        k_pos: [Tk] global token positions

    Returns:
        Updated (o_acc, m_acc, l_acc, valid_pairs) where valid_pairs is the exact
        number of causal (q, k) pairs with k_pos <= q_pos.
    """
    dtype = q_blk.dtype
    tq, h, d = q_blk.shape
    tk = k_blk.shape[0]
    if tq == 0 or tk == 0:
        return o_acc, m_acc, l_acc, 0

    # Causal mask: [Tq, Tk], True where k_pos <= q_pos
    mask = k_pos[None, :] <= q_pos[:, None]
    valid_pairs = int(np.sum(mask))
    if valid_pairs == 0:
        return o_acc, m_acc, l_acc, 0

    scale = dtype.type(1.0 / np.sqrt(float(d)))
    # scores: [H, Tq, Tk]
    scores = np.einsum("qhd,khd->hqk", q_blk, k_blk) * scale
    neg_inf = dtype.type(-np.inf)
    scores = np.where(mask[None, :, :], scores, neg_inf)

    # Local block max per (h, q): [Tq, H]
    m_blk = np.max(scores, axis=-1).T
    has_valid = np.isfinite(m_blk)

    m_new = np.where(has_valid, np.maximum(m_acc, m_blk), m_acc)

    # Safe exp for previous accumulator
    alpha = np.where(
        np.isfinite(m_acc) & has_valid,
        np.exp(np.where(np.isfinite(m_acc) & has_valid, m_acc - m_new, dtype.type(0.0))),
        dtype.type(0.0),
    )
    # Safe exp for current block
    # scores_shifted: [H, Tq, Tk]
    m_new_htq = m_new.T[:, :, None]
    p_blk = np.where(
        mask[None, :, :],
        np.exp(np.where(mask[None, :, :], scores - m_new_htq, dtype.type(0.0))),
        dtype.type(0.0),
    )
    l_blk = np.sum(p_blk, axis=-1).T  # [Tq, H]

    l_new = np.where(has_valid, l_acc * alpha + l_blk, l_acc)
    pv = np.einsum("hqk,khd->qhd", p_blk, v_blk)

    # Maintain normalized o_acc
    o_new = np.where(
        has_valid[:, :, None],
        (o_acc * (l_acc * alpha)[:, :, None] + pv) / np.where(has_valid[:, :, None], l_new[:, :, None], dtype.type(1.0)),
        o_acc,
    )
    return o_new.astype(dtype, copy=False), m_new.astype(dtype, copy=False), l_new.astype(dtype, copy=False), valid_pairs


def reference_causal_prefill_with_prefix(
    q_suffix: np.ndarray,
    k_full: np.ndarray,
    v_full: np.ndarray,
    prefix_len: int,
) -> np.ndarray:
    """Monolithic exact causal attention for uncached suffix Q[P:L] against full KV[0:L]."""
    dtype = q_suffix.dtype
    u, h_q, d = q_suffix.shape
    l_total = k_full.shape[0]
    assert l_total == prefix_len + u
    k_exp = _gqa_expand_kv(k_full, h_q)
    v_exp = _gqa_expand_kv(v_full, h_q)

    q_pos = np.arange(prefix_len, l_total, dtype=np.int64)
    k_pos = np.arange(0, l_total, dtype=np.int64)

    o_acc = np.zeros((u, h_q, d), dtype=dtype)
    m_acc = np.full((u, h_q), dtype.type(-np.inf), dtype=dtype)
    l_acc = np.zeros((u, h_q), dtype=dtype)

    o_acc, _, _, _ = _online_softmax_update(
        o_acc, m_acc, l_acc, q_suffix, k_exp, v_exp, q_pos, k_pos
    )
    return o_acc


def _imbalance(work: np.ndarray) -> Tuple[float, int]:
    active = int(np.sum(work > 0))
    mean_w = float(np.mean(work))
    if mean_w <= 0.0:
        return 1.0, active
    return float(np.max(work)) / mean_w, active


def contiguous_chunk_cp_attention(
    q_suffix: np.ndarray,
    k_full: np.ndarray,
    v_full: np.ndarray,
    prefix_len: int,
    cp: int,
    chunk_size: int,
) -> DistributedAttnResult:
    """Dead End 1: Contiguous rank splitting of each chunk [P_m, P_m + C) across CP ranks."""
    dtype = q_suffix.dtype
    u, h_q, d = q_suffix.shape
    assert u % chunk_size == 0 and chunk_size % cp == 0
    k_exp = _gqa_expand_kv(k_full, h_q)
    v_exp = _gqa_expand_kv(v_full, h_q)

    out = np.zeros((u, h_q, d), dtype=dtype)
    per_rank_work = np.zeros(cp, dtype=np.int64)
    num_chunks = u // chunk_size
    b = chunk_size // cp

    # Sharded KV store per rank (initially cached prefix split evenly)
    kv_indices: List[List[int]] = [[] for _ in range(cp)]
    for pos in range(prefix_len):
        kv_indices[pos % cp].append(pos)

    for m in range(num_chunks):
        c_start = prefix_len + m * chunk_size
        # Assign contiguous sub-blocks of chunk m to ranks 0..cp-1
        rank_q_idx = [np.arange(c_start + r * b, c_start + (r + 1) * b, dtype=np.int64) for r in range(cp)]
        for r in range(cp):
            kv_indices[r].extend(rank_q_idx[r].tolist())

        # Ring pass across all CP KV shards
        for r in range(cp):
            q_pos = rank_q_idx[r]
            q_blk = q_suffix[q_pos - prefix_len]
            o_acc = np.zeros((len(q_pos), h_q, d), dtype=dtype)
            m_acc = np.full((len(q_pos), h_q), dtype.type(-np.inf), dtype=dtype)
            l_acc = np.zeros((len(q_pos), h_q), dtype=dtype)

            for step in range(cp):
                src = (r - step) % cp
                k_pos = np.asarray(kv_indices[src], dtype=np.int64)
                if len(k_pos) == 0:
                    continue
                o_acc, m_acc, l_acc, pairs = _online_softmax_update(
                    o_acc, m_acc, l_acc, q_blk, k_exp[k_pos], v_exp[k_pos], q_pos, k_pos
                )
                per_rank_work[r] += pairs

            out[q_pos - prefix_len] = o_acc

    imb, active = _imbalance(per_rank_work)
    return DistributedAttnResult(out, per_rank_work, imb, active, "Contiguous-ChunkCP")


def static_global_zigzag_prefix_attention(
    q_suffix: np.ndarray,
    k_full: np.ndarray,
    v_full: np.ndarray,
    prefix_len: int,
    cp: int,
) -> DistributedAttnResult:
    """Dead End 2: Static Global Zig-Zag over full [0, L), skipping cached prefix [0, P).

    Each rank r statically owns global blocks r and (2*CP - 1 - r) of size B = L / (2*CP).
    When prefix_len > 0, query tokens < prefix_len are cached and skipped, breaking Zig-Zag symmetry.
    """
    dtype = q_suffix.dtype
    u, h_q, d = q_suffix.shape
    l_total = prefix_len + u
    assert l_total % (2 * cp) == 0, "L must be divisible by 2*CP for static global Zig-Zag"
    blk = l_total // (2 * cp)

    k_exp = _gqa_expand_kv(k_full, h_q)
    v_exp = _gqa_expand_kv(v_full, h_q)

    # Static global Zig-Zag ownership
    rank_all_pos: List[np.ndarray] = []
    rank_uncached_q: List[np.ndarray] = []
    for r in range(cp):
        b1 = np.arange(r * blk, (r + 1) * blk, dtype=np.int64)
        b2 = np.arange((2 * cp - 1 - r) * blk, (2 * cp - r) * blk, dtype=np.int64)
        all_p = np.concatenate([b1, b2])
        rank_all_pos.append(all_p)
        rank_uncached_q.append(all_p[all_p >= prefix_len])

    out = np.zeros((u, h_q, d), dtype=dtype)
    per_rank_work = np.zeros(cp, dtype=np.int64)

    for r in range(cp):
        q_pos = rank_uncached_q[r]
        if len(q_pos) == 0:
            continue
        q_blk = q_suffix[q_pos - prefix_len]
        o_acc = np.zeros((len(q_pos), h_q, d), dtype=dtype)
        m_acc = np.full((len(q_pos), h_q), dtype.type(-np.inf), dtype=dtype)
        l_acc = np.zeros((len(q_pos), h_q), dtype=dtype)

        for step in range(cp):
            src = (r - step) % cp
            k_pos = rank_all_pos[src]
            o_acc, m_acc, l_acc, pairs = _online_softmax_update(
                o_acc, m_acc, l_acc, q_blk, k_exp[k_pos], v_exp[k_pos], q_pos, k_pos
            )
            per_rank_work[r] += pairs

        out[q_pos - prefix_len] = o_acc

    imb, active = _imbalance(per_rank_work)
    return DistributedAttnResult(out, per_rank_work, imb, active, "Static-Global-ZigZag")


def prefix_aware_zigzag_chunk_cp_attention(
    q_suffix: np.ndarray,
    k_full: np.ndarray,
    v_full: np.ndarray,
    prefix_len: int,
    cp: int,
    chunk_size: int,
) -> DistributedAttnResult:
    """Novel Method 1: PrefixAware-ZigZag-ChunkCP.

    Dynamically partitions each uncached chunk [P_m, P_m + C) into 2*CP symmetric micro-blocks
    so rank r owns micro-blocks r and (2*CP - 1 - r). Cached prefix KV is sharded uniformly.
    Achieves EXACT 1.000000x causal load balance on every chunk and for every prefix-hit rate.
    """
    dtype = q_suffix.dtype
    u, h_q, d = q_suffix.shape
    assert u % chunk_size == 0 and chunk_size % (2 * cp) == 0
    k_exp = _gqa_expand_kv(k_full, h_q)
    v_exp = _gqa_expand_kv(v_full, h_q)

    out = np.zeros((u, h_q, d), dtype=dtype)
    per_rank_work = np.zeros(cp, dtype=np.int64)
    num_chunks = u // chunk_size
    mb = chunk_size // (2 * cp)

    # Uniformly shard cached prefix KV across CP ranks
    kv_indices: List[List[int]] = [[] for _ in range(cp)]
    for pos in range(prefix_len):
        kv_indices[pos % cp].append(pos)

    for m in range(num_chunks):
        c_start = prefix_len + m * chunk_size
        rank_q_idx: List[np.ndarray] = []
        for r in range(cp):
            b1 = np.arange(c_start + r * mb, c_start + (r + 1) * mb, dtype=np.int64)
            b2 = np.arange(c_start + (2 * cp - 1 - r) * mb, c_start + (2 * cp - r) * mb, dtype=np.int64)
            q_pos = np.concatenate([b1, b2])
            rank_q_idx.append(q_pos)
            kv_indices[r].extend(q_pos.tolist())

        # Pass-KV Ring across CP ranks
        for r in range(cp):
            q_pos = rank_q_idx[r]
            q_blk = q_suffix[q_pos - prefix_len]
            o_acc = np.zeros((len(q_pos), h_q, d), dtype=dtype)
            m_acc = np.full((len(q_pos), h_q), dtype.type(-np.inf), dtype=dtype)
            l_acc = np.zeros((len(q_pos), h_q), dtype=dtype)

            for step in range(cp):
                src = (r - step) % cp
                k_pos = np.asarray(kv_indices[src], dtype=np.int64)
                if len(k_pos) == 0:
                    continue
                o_acc, m_acc, l_acc, pairs = _online_softmax_update(
                    o_acc, m_acc, l_acc, q_blk, k_exp[k_pos], v_exp[k_pos], q_pos, k_pos
                )
                per_rank_work[r] += pairs

            out[q_pos - prefix_len] = o_acc

    imb, active = _imbalance(per_rank_work)
    return DistributedAttnResult(out, per_rank_work, imb, active, "PrefixAware-ZigZag-ChunkCP")


def hier2d_prefix_zigzag_chunk_cp_attention(
    q_suffix: np.ndarray,
    k_full: np.ndarray,
    v_full: np.ndarray,
    prefix_len: int,
    cp_u: int,
    cp_r: int,
    chunk_size: int,
    ring_direction: str = "adaptive",
) -> DistributedAttnResult:
    """Novel Method 2: Hier2D-PrefixZigZag-ChunkCP (Ulysses-Intra x Prefix-Aware Zig-Zag Ring-Inter).

    Process grid is (U = cp_u, R = cp_r) with CP = U * R and U <= H_kv (zero KV replication).
    - Intra-node axis (U): Ulysses head-parallel All-to-All (each intra-node rank handles H_q/U Q-heads
      and H_kv/U KV-heads).
    - Inter-node axis (R): Prefix-Aware Zig-Zag Ring over R nodes, supporting both:
        * 'pass_kv': Q stays stationary, KV shards rotate around the R-node ring.
        * 'pass_q':  Cached KV stays stationary in HBM, small (Q, O, m, l) rotates around the R-node ring.
        * 'adaptive': Automatically chooses Pass-Q when b_QO * C < b_KV * P_m, else Pass-KV.
    """
    dtype = q_suffix.dtype
    u_len, h_q, d = q_suffix.shape
    h_kv = k_full.shape[1]
    assert h_kv % cp_u == 0 and h_q % cp_u == 0, f"U={cp_u} must divide H_kv={h_kv} and H_q={h_q}"
    assert u_len % chunk_size == 0 and chunk_size % (2 * cp_r) == 0

    h_q_loc = h_q // cp_u
    h_kv_loc = h_kv // cp_u
    k_exp = _gqa_expand_kv(k_full, h_q)
    v_exp = _gqa_expand_kv(v_full, h_q)

    cp = cp_u * cp_r
    out = np.zeros((u_len, h_q, d), dtype=dtype)
    per_rank_work = np.zeros(cp, dtype=np.int64)
    num_chunks = u_len // chunk_size
    mb = chunk_size // (2 * cp_r)

    # Cached KV sharded uniformly across R inter-node ring stages
    kv_indices: List[List[int]] = [[] for _ in range(cp_r)]
    for pos in range(prefix_len):
        kv_indices[pos % cp_r].append(pos)

    # Byte ratio for adaptive Pass-Q vs Pass-KV decision (BF16 = 2B)
    b_kv_per_tok = 2 * h_kv_loc * d * 2
    b_qo_per_tok = 2 * h_q_loc * d * 2 + 2 * h_q_loc * 4  # Q + O + (m, l) in FP32

    for m in range(num_chunks):
        c_start = prefix_len + m * chunk_size
        p_m = c_start
        rank_q_idx: List[np.ndarray] = []
        for r_node in range(cp_r):
            b1 = np.arange(c_start + r_node * mb, c_start + (r_node + 1) * mb, dtype=np.int64)
            b2 = np.arange(c_start + (2 * cp_r - 1 - r_node) * mb, c_start + (2 * cp_r - r_node) * mb, dtype=np.int64)
            q_pos = np.concatenate([b1, b2])
            rank_q_idx.append(q_pos)
            kv_indices[r_node].extend(q_pos.tolist())

        use_pass_q = (
            (ring_direction == "pass_q")
            or (ring_direction == "adaptive" and (b_qo_per_tok * chunk_size < b_kv_per_tok * p_m))
        )

        # Intra-node Ulysses head slice u_idx in 0..cp_u-1
        for u_idx in range(cp_u):
            h_start = u_idx * h_q_loc
            h_end = (u_idx + 1) * h_q_loc

            if not use_pass_q:
                # Pass-KV Ring: each node r_node holds its Q stationary and receives KV from src
                for r_node in range(cp_r):
                    q_pos = rank_q_idx[r_node]
                    q_blk = q_suffix[q_pos - prefix_len, h_start:h_end, :]
                    o_acc = np.zeros((len(q_pos), h_q_loc, d), dtype=dtype)
                    m_acc = np.full((len(q_pos), h_q_loc), dtype.type(-np.inf), dtype=dtype)
                    l_acc = np.zeros((len(q_pos), h_q_loc), dtype=dtype)

                    for step in range(cp_r):
                        src = (r_node - step) % cp_r
                        k_pos = np.asarray(kv_indices[src], dtype=np.int64)
                        if len(k_pos) == 0:
                            continue
                        o_acc, m_acc, l_acc, pairs = _online_softmax_update(
                            o_acc, m_acc, l_acc,
                            q_blk, k_exp[k_pos, h_start:h_end, :], v_exp[k_pos, h_start:h_end, :],
                            q_pos, k_pos,
                        )
                        per_rank_work[r_node * cp_u + u_idx] += pairs

                    out[q_pos - prefix_len, h_start:h_end, :] = o_acc
            else:
                # Pass-Q (Stationary-KV) Ring: each (Q, O, m, l) packet visits every KV owner node
                q_packets = []
                for r_node in range(cp_r):
                    q_pos = rank_q_idx[r_node]
                    q_blk = q_suffix[q_pos - prefix_len, h_start:h_end, :]
                    o_acc = np.zeros((len(q_pos), h_q_loc, d), dtype=dtype)
                    m_acc = np.full((len(q_pos), h_q_loc), dtype.type(-np.inf), dtype=dtype)
                    l_acc = np.zeros((len(q_pos), h_q_loc), dtype=dtype)
                    q_packets.append([q_pos, q_blk, o_acc, m_acc, l_acc])

                for step in range(cp_r):
                    for kv_owner in range(cp_r):
                        # Which Q packet is currently visiting kv_owner?
                        q_origin = (kv_owner - step) % cp_r
                        q_pos, q_blk, o_acc, m_acc, l_acc = q_packets[q_origin]
                        k_pos = np.asarray(kv_indices[kv_owner], dtype=np.int64)
                        if len(k_pos) == 0:
                            continue
                        o_acc, m_acc, l_acc, pairs = _online_softmax_update(
                            o_acc, m_acc, l_acc,
                            q_blk, k_exp[k_pos, h_start:h_end, :], v_exp[k_pos, h_start:h_end, :],
                            q_pos, k_pos,
                        )
                        q_packets[q_origin][2] = o_acc
                        q_packets[q_origin][3] = m_acc
                        q_packets[q_origin][4] = l_acc
                        # Work is executed on kv_owner's GPU!
                        per_rank_work[kv_owner * cp_u + u_idx] += pairs

                for r_node in range(cp_r):
                    q_pos, _, o_acc, _, _ = q_packets[r_node]
                    out[q_pos - prefix_len, h_start:h_end, :] = o_acc

    imb, active = _imbalance(per_rank_work)
    return DistributedAttnResult(out, per_rank_work, imb, active, f"Hier2D-PrefixZigZag-{ring_direction}")
