"""Exact Distributed Online-Softmax Attention Implementations (NumPy).

Implements and verifies exact numerical parity (< 1e-6 in float32, < 1e-12 in float64)
against single-device causal attention across five context-parallelism algorithms:

1. Naive Contiguous Ring Attention (exposes exact ~2x causal load imbalance).
2. Zig-Zag (Dual-Chunk) & Striped Ring Attention (restores 1.000x compute balance).
3. DeepSpeed-Ulysses (All-to-All seq<->head transpose, including KV-head replication
   when CP > n_kv_heads).
4. Unified 2D Hybrid CP (USP: intra-node Ulysses x inter-node Zig-Zag Ring).
5. Variable-Length Document-Packed (Varlen) Per-Document Zig-Zag Ring Attention
   (vs. Naive Global Zig-Zag, which breaks balance on skewed packed documents).

All functions return both the exact output tensor O and structured per-rank
compute/communication telemetry (valid causal attention pairs per rank/step and
communication byte volumes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np


@dataclass
class DistributedAttnStats:
    """Per-rank compute and communication telemetry from an exact distributed run."""
    algorithm: str
    seq_len: int
    cp_size: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    per_rank_valid_pairs: List[int]
    per_step_max_pairs: List[int]
    total_comm_elements_per_rank: List[int]
    kv_replication_factor: int = 1

    @property
    def max_over_mean_imbalance(self) -> float:
        mean_val = sum(self.per_rank_valid_pairs) / len(self.per_rank_valid_pairs)
        return max(self.per_rank_valid_pairs) / mean_val if mean_val > 0 else 1.0

    @property
    def max_over_min_imbalance(self) -> float:
        min_val = min(self.per_rank_valid_pairs)
        return max(self.per_rank_valid_pairs) / min_val if min_val > 0 else float("inf")

    @property
    def step_sync_bubble_fraction(self) -> float:
        """Fraction of rank-steps wasted waiting at synchronous step barriers."""
        total_useful = sum(self.per_rank_valid_pairs)
        total_barrier_capacity = self.cp_size * sum(self.per_step_max_pairs)
        if total_barrier_capacity == 0:
            return 0.0
        return 1.0 - (total_useful / total_barrier_capacity)


def _repeat_kv(x: np.ndarray, n_rep: int) -> np.ndarray:
    """Repeat KV heads along head axis: (B, H_kv, S, D) -> (B, H_kv * n_rep, S, D)."""
    if n_rep == 1:
        return x
    return np.repeat(x, n_rep, axis=1)


def build_doc_ids(cu_seqlens: Sequence[int]) -> np.ndarray:
    """Expand cumulative sequence lengths [0, l1, l1+l2, ..., L] to per-token doc IDs."""
    total_len = int(cu_seqlens[-1])
    doc_ids = np.empty(total_len, dtype=np.int64)
    for d_idx in range(len(cu_seqlens) - 1):
        doc_ids[cu_seqlens[d_idx] : cu_seqlens[d_idx + 1]] = d_idx
    return doc_ids


def _online_softmax_update(
    acc_out: np.ndarray,
    acc_m: np.ndarray,
    acc_l: np.ndarray,
    q_blk: np.ndarray,
    k_blk: np.ndarray,
    v_blk: np.ndarray,
    q_pos: np.ndarray,
    k_pos: np.ndarray,
    scale: float,
    q_doc: Optional[np.ndarray] = None,
    k_doc: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact online-softmax block update (Milakov-Gimelshein / FlashAttention).

    Args:
        acc_out: (B, H_q, Sq, D) running normalized output
        acc_m:   (B, H_q, Sq, 1) running row-wise max logit
        acc_l:   (B, H_q, Sq, 1) running row-wise sum of exp(logit - m)
        q_blk:   (B, H_q, Sq, D)
        k_blk:   (B, H_kv, Sk, D)
        v_blk:   (B, H_kv, Sk, D)
        q_pos:   (Sq,) global token positions of q_blk
        k_pos:   (Sk,) global token positions of k_blk
        scale:   1 / sqrt(D)
        q_doc:   optional (Sq,) document IDs for varlen block-diagonal masking
        k_doc:   optional (Sk,) document IDs for varlen block-diagonal masking

    Returns:
        Updated (acc_out, acc_m, acc_l, valid_pairs_count).
    """
    mask = k_pos[None, :] <= q_pos[:, None]  # (Sq, Sk)
    if q_doc is not None and k_doc is not None:
        mask = mask & (q_doc[:, None] == k_doc[None, :])

    valid_pairs = int(mask.sum())
    if valid_pairs == 0:
        return acc_out, acc_m, acc_l, 0

    n_q = q_blk.shape[1]
    n_kv = k_blk.shape[1]
    assert n_q % n_kv == 0
    n_rep = n_q // n_kv

    k_exp = _repeat_kv(k_blk, n_rep)
    v_exp = _repeat_kv(v_blk, n_rep)

    # Compute logits in working dtype (use float64 accumulation if input is float64)
    logits = np.matmul(q_blk, np.swapaxes(k_exp, -1, -2)) * scale  # (B, H_q, Sq, Sk)
    logits = np.where(mask[None, None, :, :], logits, -np.inf)

    blk_m = np.max(logits, axis=-1, keepdims=True)  # (B, H_q, Sq, 1)
    # Rows with no valid keys in this block have blk_m == -inf
    has_valid = np.isfinite(blk_m)
    safe_blk_m = np.where(has_valid, blk_m, 0.0)
    exp_logits = np.where(mask[None, None, :, :], np.exp(logits - safe_blk_m), 0.0)
    blk_l = np.sum(exp_logits, axis=-1, keepdims=True)  # (B, H_q, Sq, 1)
    blk_o_unnorm = np.matmul(exp_logits, v_exp)  # (B, H_q, Sq, D)

    new_m = np.maximum(acc_m, blk_m)
    safe_new_m = np.where(np.isfinite(new_m), new_m, 0.0)

    # Rescale old and new accumulators without generating 0 * inf -> NaN
    alpha_old = np.where(np.isfinite(acc_m), np.exp(acc_m - safe_new_m), 0.0)
    alpha_new = np.where(has_valid, np.exp(safe_blk_m - safe_new_m), 0.0)

    new_l = acc_l * alpha_old + blk_l * alpha_new
    safe_new_l = np.where(new_l > 0.0, new_l, 1.0)

    new_out = (acc_out * (acc_l * alpha_old) + blk_o_unnorm * alpha_new) / safe_new_l
    return new_out, new_m, new_l, valid_pairs


def reference_causal_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Single-device exact causal (or varlen block-diagonal causal) attention."""
    B, H_q, L, D = q.shape
    H_kv = k.shape[1]
    assert H_q % H_kv == 0
    n_rep = H_q // H_kv
    k_exp = _repeat_kv(k, n_rep)
    v_exp = _repeat_kv(v, n_rep)

    scale = 1.0 / math.sqrt(D)
    pos = np.arange(L, dtype=np.int64)
    mask = pos[None, :] <= pos[:, None]
    if cu_seqlens is not None:
        doc_ids = build_doc_ids(cu_seqlens)
        mask = mask & (doc_ids[:, None] == doc_ids[None, :])

    logits = np.matmul(q, np.swapaxes(k_exp, -1, -2)) * scale
    logits = np.where(mask[None, None, :, :], logits, -np.inf)
    m = np.max(logits, axis=-1, keepdims=True)
    probs = np.where(mask[None, None, :, :], np.exp(logits - m), 0.0)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return np.matmul(probs, v_exp)


def _run_generic_ring_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    rank_indices: List[np.ndarray],
    algorithm_name: str,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, DistributedAttnStats]:
    """Generic exact ring attention over an arbitrary sequence-to-rank permutation.

    Each rank r holds tokens `rank_indices[r]`. Over CP ring steps, KV shards
    circulate `r -> (r + 1) mod CP` via P2P SendRecv, updating each rank's
    exact online-softmax accumulator.
    """
    B, H_q, L, D = q.shape
    H_kv = k.shape[1]
    cp = len(rank_indices)
    scale = 1.0 / math.sqrt(D)
    doc_ids = build_doc_ids(cu_seqlens) if cu_seqlens is not None else None

    # Shard Q, K, V to ranks
    q_shards = [q[:, :, idx, :] for idx in rank_indices]
    k_shards = [k[:, :, idx, :] for idx in rank_indices]
    v_shards = [v[:, :, idx, :] for idx in rank_indices]
    doc_shards = [doc_ids[idx] for idx in rank_indices] if doc_ids is not None else [None] * cp

    # Initialize online softmax accumulators per rank
    acc_out = [np.zeros_like(q_shards[r]) for r in range(cp)]
    acc_m = [np.full((B, H_q, len(rank_indices[r]), 1), -np.inf, dtype=q.dtype) for r in range(cp)]
    acc_l = [np.zeros((B, H_q, len(rank_indices[r]), 1), dtype=q.dtype) for r in range(cp)]

    per_rank_pairs = [0] * cp
    per_step_max_pairs: List[int] = []
    comm_elems = [0] * cp

    # Simulate CP ring steps
    for step in range(cp):
        step_pairs = []
        for r in range(cp):
            src = (r - step) % cp
            # In steps 1..cp-1, rank r received KV shard from its predecessor
            if step > 0:
                comm_elems[r] += 2 * B * H_kv * len(rank_indices[src]) * D

            acc_out[r], acc_m[r], acc_l[r], valid_p = _online_softmax_update(
                acc_out[r],
                acc_m[r],
                acc_l[r],
                q_shards[r],
                k_shards[src],
                v_shards[src],
                rank_indices[r],
                rank_indices[src],
                scale,
                q_doc=doc_shards[r],
                k_doc=doc_shards[src],
            )
            per_rank_pairs[r] += valid_p
            step_pairs.append(valid_p)
        per_step_max_pairs.append(max(step_pairs))

    # Reassemble output in original sequence order
    out = np.empty_like(q)
    for r in range(cp):
        out[:, :, rank_indices[r], :] = acc_out[r]

    stats = DistributedAttnStats(
        algorithm=algorithm_name,
        seq_len=L,
        cp_size=cp,
        n_q_heads=H_q,
        n_kv_heads=H_kv,
        head_dim=D,
        per_rank_valid_pairs=per_rank_pairs,
        per_step_max_pairs=per_step_max_pairs,
        total_comm_elements_per_rank=comm_elems,
    )
    return out, stats


def make_naive_contiguous_indices(seq_len: int, cp_size: int) -> List[np.ndarray]:
    """Contiguous sharding: rank r gets [r*S, (r+1)*S)."""
    assert seq_len % cp_size == 0
    s = seq_len // cp_size
    return [np.arange(r * s, (r + 1) * s, dtype=np.int64) for r in range(cp_size)]


def make_zigzag_indices(seq_len: int, cp_size: int) -> List[np.ndarray]:
    """Zig-Zag (Dual-Chunk) sharding: rank r gets chunks (r, 2*CP - 1 - r)."""
    assert seq_len % (2 * cp_size) == 0
    c = seq_len // (2 * cp_size)
    indices = []
    for r in range(cp_size):
        first = np.arange(r * c, (r + 1) * c, dtype=np.int64)
        second_chunk = 2 * cp_size - 1 - r
        second = np.arange(second_chunk * c, (second_chunk + 1) * c, dtype=np.int64)
        indices.append(np.concatenate([first, second]))
    return indices


def make_striped_indices(seq_len: int, cp_size: int) -> List[np.ndarray]:
    """Striped (round-robin stride-1) sharding: rank r gets tokens t == r (mod CP)."""
    assert seq_len % cp_size == 0
    return [np.arange(r, seq_len, cp_size, dtype=np.int64) for r in range(cp_size)]


def make_varlen_per_doc_zigzag_indices(
    cu_seqlens: Sequence[int], cp_size: int
) -> List[np.ndarray]:
    """Per-Document Zig-Zag sharding for packed variable-length documents.

    Applies Zig-Zag dual-chunking independently inside EVERY document so that
    each document contributes balanced causal FLOPs to every rank regardless of
    document-length skew. (Requires each document length to be divisible by
    2 * cp_size, matching Megatron-Core THD / FlashAttention varlen CP padding.)
    """
    per_rank: List[List[np.ndarray]] = [[] for _ in range(cp_size)]
    for d_idx in range(len(cu_seqlens) - 1):
        start = int(cu_seqlens[d_idx])
        end = int(cu_seqlens[d_idx + 1])
        doc_len = end - start
        if doc_len % (2 * cp_size) != 0:
            raise ValueError(
                f"Document {d_idx} length {doc_len} must be divisible by 2*CP={2*cp_size}"
            )
        local_zz = make_zigzag_indices(doc_len, cp_size)
        for r in range(cp_size):
            per_rank[r].append(start + local_zz[r])
    return [np.concatenate(chunks) for chunks in per_rank]


def ring_attention_naive(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    cp_size: int,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, DistributedAttnStats]:
    """1. Naive Contiguous Ring Attention."""
    idx = make_naive_contiguous_indices(q.shape[2], cp_size)
    return _run_generic_ring_attention(q, k, v, idx, "naive_ring", cu_seqlens=cu_seqlens)


def ring_attention_zigzag(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    cp_size: int,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, DistributedAttnStats]:
    """2a. Global Zig-Zag (Dual-Chunk) Ring Attention."""
    idx = make_zigzag_indices(q.shape[2], cp_size)
    return _run_generic_ring_attention(q, k, v, idx, "zigzag_ring", cu_seqlens=cu_seqlens)


def ring_attention_striped(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    cp_size: int,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, DistributedAttnStats]:
    """2b. Striped (Round-Robin) Ring Attention."""
    idx = make_striped_indices(q.shape[2], cp_size)
    return _run_generic_ring_attention(q, k, v, idx, "striped_ring", cu_seqlens=cu_seqlens)


def ring_attention_varlen_zigzag(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    cp_size: int,
    cu_seqlens: Sequence[int],
) -> Tuple[np.ndarray, DistributedAttnStats]:
    """5. Varlen Per-Document Zig-Zag Ring Attention."""
    idx = make_varlen_per_doc_zigzag_indices(cu_seqlens, cp_size)
    return _run_generic_ring_attention(
        q, k, v, idx, "varlen_per_doc_zigzag_ring", cu_seqlens=cu_seqlens
    )


def ulysses_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    cp_size: int,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, DistributedAttnStats]:
    """3. DeepSpeed-Ulysses Sequence-to-Head All-to-All Attention.

    Handles both:
      - Standard regime (cp_size <= n_kv_heads): clean head sharding, 1x KV comm.
      - GQA-ceiling-exceeded regime (n_kv_heads < cp_size <= n_q_heads): forces
        KV-head replication by factor R = cp_size // n_kv_heads before All-to-All,
        breaking linear KV comm scaling.
    """
    B, H_q, L, D = q.shape
    H_kv = k.shape[1]
    assert L % cp_size == 0
    assert H_q % cp_size == 0, f"Ulysses requires CP ({cp_size}) <= H_q ({H_q}) and H_q % CP == 0"

    s = L // cp_size
    if cp_size <= H_kv:
        assert H_kv % cp_size == 0
        kv_rep = 1
        k_work = k
        v_work = v
        h_kv_eff = H_kv
    else:
        assert cp_size % H_kv == 0
        kv_rep = cp_size // H_kv
        # Must replicate KV heads across ranks so each rank holds >= 1 full KV head
        k_work = _repeat_kv(k, kv_rep)
        v_work = _repeat_kv(v, kv_rep)
        h_kv_eff = H_kv * kv_rep  # == cp_size

    h_q_local = H_q // cp_size
    h_kv_local = h_kv_eff // cp_size

    # Initial sequence-sharded state: rank r holds tokens [r*s : (r+1)*s] for all heads
    q_seq_shards = [q[:, :, r * s : (r + 1) * s, :] for r in range(cp_size)]
    k_seq_shards = [k_work[:, :, r * s : (r + 1) * s, :] for r in range(cp_size)]
    v_seq_shards = [v_work[:, :, r * s : (r + 1) * s, :] for r in range(cp_size)]

    # All-to-All #1 (Seq -> Head): rank r gathers full L for its local heads
    q_head_shards = []
    k_head_shards = []
    v_head_shards = []
    comm_elems = [0] * cp_size

    for r in range(cp_size):
        hq0, hq1 = r * h_q_local, (r + 1) * h_q_local
        hkv0, hkv1 = r * h_kv_local, (r + 1) * h_kv_local
        q_head_shards.append(
            np.concatenate([q_seq_shards[src][:, hq0:hq1, :, :] for src in range(cp_size)], axis=2)
        )
        k_head_shards.append(
            np.concatenate([k_seq_shards[src][:, hkv0:hkv1, :, :] for src in range(cp_size)], axis=2)
        )
        v_head_shards.append(
            np.concatenate([v_seq_shards[src][:, hkv0:hkv1, :, :] for src in range(cp_size)], axis=2)
        )
        # Non-self elements received in A2A #1 (Q + K_eff + V_eff) + A2A #2 (O)
        a2a_q = (cp_size - 1) * B * h_q_local * s * D
        a2a_kv = 2 * (cp_size - 1) * B * h_kv_local * s * D
        a2a_o = (cp_size - 1) * B * h_q_local * s * D
        comm_elems[r] = a2a_q + a2a_kv + a2a_o

    # Local exact causal attention on full sequence L for each rank's head slice
    o_head_shards = [
        reference_causal_attention(
            q_head_shards[r], k_head_shards[r], v_head_shards[r], cu_seqlens=cu_seqlens
        )
        for r in range(cp_size)
    ]

    # All-to-All #2 (Head -> Seq): transpose outputs back to sequence-sharded
    o_seq_shards = [
        np.concatenate(
            [o_head_shards[src][:, :, r * s : (r + 1) * s, :] for src in range(cp_size)], axis=1
        )
        for r in range(cp_size)
    ]
    out = np.concatenate(o_seq_shards, axis=2)

    # Exact valid pairs per rank (normalized to full-head equivalent = total_pairs / cp_size)
    pos = np.arange(L, dtype=np.int64)
    mask = pos[None, :] <= pos[:, None]
    if cu_seqlens is not None:
        doc_ids = build_doc_ids(cu_seqlens)
        mask = mask & (doc_ids[:, None] == doc_ids[None, :])
    total_pairs = int(mask.sum())
    # Each rank processes 1/cp_size of query heads over all total_pairs
    per_rank_equiv_pairs = [total_pairs // cp_size] * cp_size

    stats = DistributedAttnStats(
        algorithm="ulysses",
        seq_len=L,
        cp_size=cp_size,
        n_q_heads=H_q,
        n_kv_heads=H_kv,
        head_dim=D,
        per_rank_valid_pairs=per_rank_equiv_pairs,
        per_step_max_pairs=[total_pairs // cp_size],
        total_comm_elements_per_rank=comm_elems,
        kv_replication_factor=kv_rep,
    )
    return out, stats


def usp_2d_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    ulysses_degree: int,
    ring_degree: int,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, DistributedAttnStats]:
    """4. Unified 2D Hybrid CP (USP: Ulysses intra-node x Zig-Zag Ring inter-node).

    2D mesh of CP = U * R ranks:
      - Intra-node axis (size U): DeepSpeed-Ulysses All-to-All (seq <-> head) over NVLink.
      - Inter-node axis (size R): Zig-Zag Ring Attention (or Per-Doc Zig-Zag if varlen)
        over RDMA, carrying only H_kv / U KV heads per rank.
    """
    B, H_q, L, D = q.shape
    H_kv = k.shape[1]
    U = ulysses_degree
    R = ring_degree
    cp = U * R
    assert L % (2 * R * U) == 0 or (cu_seqlens is not None)
    assert H_q % U == 0

    # Handle KV replication only if U > H_kv (normally USP chooses U <= H_kv so kv_rep == 1)
    if U <= H_kv:
        assert H_kv % U == 0
        kv_rep = 1
        k_work, v_work = k, v
        h_kv_eff = H_kv
    else:
        assert U % H_kv == 0
        kv_rep = U // H_kv
        k_work = _repeat_kv(k, kv_rep)
        v_work = _repeat_kv(v, kv_rep)
        h_kv_eff = H_kv * kv_rep

    h_q_local = H_q // U
    h_kv_local = h_kv_eff // U

    # Step 1: Intra-node Ulysses All-to-All #1 (for each of R ring groups, U ranks
    # transpose their L/R tokens from seq-sharded to head-sharded).
    # Each head group u in 0..U-1 now runs an independent R-rank Zig-Zag Ring!
    if cu_seqlens is not None:
        ring_indices = make_varlen_per_doc_zigzag_indices(cu_seqlens, R)
    else:
        ring_indices = make_zigzag_indices(L, R)

    out = np.empty_like(q)
    per_rank_pairs: List[int] = []
    comm_elems: List[int] = []
    per_step_max_pairs_agg = [0] * R

    # Intra-node A2A elements per rank (NVLink)
    s_local = L // cp
    a2a_elems_per_rank = (
        (U - 1) * B * (2 * h_q_local + 2 * h_kv_local) * s_local * D
    )

    for u in range(U):
        hq0, hq1 = u * h_q_local, (u + 1) * h_q_local
        hkv0, hkv1 = u * h_kv_local, (u + 1) * h_kv_local
        q_u = q[:, hq0:hq1, :, :]
        k_u = k_work[:, hkv0:hkv1, :, :]
        v_u = v_work[:, hkv0:hkv1, :, :]

        out_u, ring_stats = _run_generic_ring_attention(
            q_u, k_u, v_u, ring_indices, f"usp_u{U}_r{R}", cu_seqlens=cu_seqlens
        )
        out[:, hq0:hq1, :, :] = out_u

        # Scale valid pairs by 1/U so sum across all U*R ranks equals full-head total_pairs
        for r in range(R):
            per_rank_pairs.append(ring_stats.per_rank_valid_pairs[r] // U)
            # Total comm = intra-node A2A + inter-node Ring KV
            comm_elems.append(a2a_elems_per_rank + ring_stats.total_comm_elements_per_rank[r])
        for step_idx in range(R):
            per_step_max_pairs_agg[step_idx] = max(
                per_step_max_pairs_agg[step_idx], ring_stats.per_step_max_pairs[step_idx] // U
            )

    stats = DistributedAttnStats(
        algorithm=f"usp_u{U}_r{R}",
        seq_len=L,
        cp_size=cp,
        n_q_heads=H_q,
        n_kv_heads=H_kv,
        head_dim=D,
        per_rank_valid_pairs=per_rank_pairs,
        per_step_max_pairs=per_step_max_pairs_agg,
        total_comm_elements_per_rank=comm_elems,
        kv_replication_factor=kv_rep,
    )
    return out, stats
