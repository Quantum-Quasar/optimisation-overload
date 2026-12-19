"""DeepSpeed-Ulysses Sequence-to-Head All-to-All Overlap & GQA Replication Optimizer.

Models sequence-parallel Ulysses attention across P ranks with GQA (H_q query heads,
H_kv KV heads, head_dim d) on NVLink/IB interconnects:
- Novel Alg 1: `GQA-Unreplicated-Multicast-Ulysses` (transmits only unique H_kv heads across
  All-to-All + local zero-copy KV view expansion after comm; cuts KV bytes by exact P/H_kv)
- Novel Alg 2: `MicroChunk-Pipelined-Ulysses-Overlap` (combines Alg 1 with C-chunk pipelined
  All-to-All <-> FlashAttention double-buffering across CUDA/NCCL streams)
- Dead End D1: `Naive-PreReplicated-GQA-Ulysses` (replicates KV to P or H_q before All-to-All)
- Dead End D2: `Sync-Bulk-AllToAll-NoOverlap` (serializes All-to-All -> Attn -> All-to-All)
- Dead End D3: `Ulysses-Over-P-Exceeds-Hq` (pads dummy heads when P > H_q, wasting >=50% compute/comm)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np


@dataclass(frozen=True)
class UlyssesConfig:
    name: str
    seq_len: int
    h_q: int
    h_kv: int
    head_dim: int
    sp_degree: int          # P (sequence-parallel ranks)
    dtype_bytes: int = 2    # BF16/FP16
    a2a_bw_gb_s: float = 225.0  # Effective All-to-All unidirectional BW per GPU (NVLink/IB)
    attn_tflops: float = 450.0  # Effective FlashAttention TFLOPS per GPU
    micro_chunks: int = 4


@dataclass(frozen=True)
class UlyssesMetrics:
    strategy: str
    kv_comm_mb: float
    total_comm_mb: float
    comm_time_ms: float
    compute_time_ms: float
    exposed_comm_ms: float
    total_latency_ms: float
    kv_comm_reduction: float
    overlap_efficiency_pct: float


def _flash_attn_compute_ms(cfg: UlyssesConfig, padded_h_q: int | None = None) -> float:
    """Causal FlashAttention FLOPs per rank: 2 * N^2 * (H_q / P) * d (factor 2 for QK + PV, /2 causal)."""
    hq = padded_h_q if padded_h_q is not None else cfg.h_q
    heads_per_rank = max(1, hq // cfg.sp_degree)
    # Causal attention FLOPs per rank = 2 * N^2 * heads_per_rank * d
    flops = 2.0 * (cfg.seq_len ** 2) * heads_per_rank * cfg.head_dim
    return (flops / (cfg.attn_tflops * 1e12)) * 1e3


def _a2a_bytes_per_rank(seq_len: int, n_heads: int, head_dim: int, sp_degree: int, dtype_bytes: int) -> float:
    """All-to-All send volume per rank: ((P - 1) / P) * (N / P) * n_heads * head_dim * dtype_bytes."""
    local_tokens = seq_len / sp_degree
    return ((sp_degree - 1) / sp_degree) * local_tokens * n_heads * head_dim * dtype_bytes


def eval_gqa_unreplicated_multicast(cfg: UlyssesConfig) -> UlyssesMetrics:
    """Novel Algorithm 1: `GQA-Unreplicated-Multicast-Ulysses`.

    Sends Q (H_q heads), K (only unique H_kv heads), V (only unique H_kv heads), and output O (H_q heads),
    expanding KV views locally inside SRAM/HBM after communication when P > H_kv.
    """
    q_bytes = _a2a_bytes_per_rank(cfg.seq_len, cfg.h_q, cfg.head_dim, cfg.sp_degree, cfg.dtype_bytes)
    o_bytes = q_bytes
    # Unique KV communication: each rank only sends/receives its unique H_kv share (no pre-replication!)
    kv_unique_bytes = 2.0 * _a2a_bytes_per_rank(cfg.seq_len, cfg.h_kv, cfg.head_dim, cfg.sp_degree, cfg.dtype_bytes)
    total_bytes = q_bytes + kv_unique_bytes + o_bytes

    # Baseline pre-replicated KV bytes for comparison
    rep_factor = max(1, cfg.sp_degree // cfg.h_kv)
    naive_kv_bytes = kv_unique_bytes * rep_factor

    comm_ms = (total_bytes / (cfg.a2a_bw_gb_s * 1e9)) * 1e3
    comp_ms = _flash_attn_compute_ms(cfg)
    # Alg 1 runs synchronous A2A (no micro-chunk overlap yet)
    total_ms = comm_ms + comp_ms
    return UlyssesMetrics(
        strategy="GQA-Unreplicated-Multicast-Ulysses",
        kv_comm_mb=kv_unique_bytes / 1e6,
        total_comm_mb=total_bytes / 1e6,
        comm_time_ms=comm_ms,
        compute_time_ms=comp_ms,
        exposed_comm_ms=comm_ms,
        total_latency_ms=total_ms,
        kv_comm_reduction=naive_kv_bytes / max(kv_unique_bytes, 1e-9),
        overlap_efficiency_pct=0.0,
    )


def eval_microchunk_pipelined_overlap(cfg: UlyssesConfig) -> UlyssesMetrics:
    """Novel Algorithm 2: `MicroChunk-Pipelined-Ulysses-Overlap`.

    Combines GQA-Unreplicated-Multicast with C-chunk head-group pipelining:
    Chunk 0 QKV A2A -> [Chunk c Attn || Chunk c+1 QKV A2A || Chunk c-1 O A2A] -> Chunk C-1 O A2A.
    """
    base = eval_gqa_unreplicated_multicast(cfg)
    C = max(2, cfg.micro_chunks)

    # Split total comm into forward QKV (q+kv) and backward O (o)
    q_bytes = _a2a_bytes_per_rank(cfg.seq_len, cfg.h_q, cfg.head_dim, cfg.sp_degree, cfg.dtype_bytes)
    kv_bytes = 2.0 * _a2a_bytes_per_rank(cfg.seq_len, cfg.h_kv, cfg.head_dim, cfg.sp_degree, cfg.dtype_bytes)
    fwd_comm_ms = ((q_bytes + kv_bytes) / (cfg.a2a_bw_gb_s * 1e9)) * 1e3
    bwd_comm_ms = (q_bytes / (cfg.a2a_bw_gb_s * 1e9)) * 1e3

    # Pipeline stages:
    # - Prologue: 1 chunk of fwd_comm_ms / C
    # - Steady state: C chunks of max(comp/C, (fwd+bwd)/C * overlap_overhead)
    #   (specifically, for C chunks, chunk 0 fwd + max((C-1)*comp/C, ...) + chunk C-1 bwd)
    # Exact 3-stage pipeline makespan across C micro-chunks with 4% NCCL launch overhead:
    stream_overhead = 1.04
    t_fwd_c = (fwd_comm_ms * stream_overhead) / C
    t_bwd_c = (bwd_comm_ms * stream_overhead) / C
    t_comp_c = base.compute_time_ms / C

    # Deterministic pipeline simulation:
    # Stage 1 (fwd_comm), Stage 2 (compute), Stage 3 (bwd_comm) on 2 concurrent streams (comm + compute)
    comm_free = 0.0
    comp_free = 0.0
    fwd_done = [0.0] * C
    comp_done = [0.0] * C
    bwd_done = [0.0] * C

    for c in range(C):
        # Fwd A2A for chunk c
        start_fwd = comm_free
        fwd_done[c] = start_fwd + t_fwd_c
        comm_free = fwd_done[c]

        # Compute for chunk c starts once fwd_done[c] and compute stream free
        start_comp = max(comp_free, fwd_done[c])
        comp_done[c] = start_comp + t_comp_c
        comp_free = comp_done[c]

        # Bwd O A2A for previous chunk c-1 can run on comm stream right after fwd[c]
        if c > 0:
            start_bwd = max(comm_free, comp_done[c - 1])
            bwd_done[c - 1] = start_bwd + t_bwd_c
            comm_free = bwd_done[c - 1]

    # Final chunk bwd O A2A
    start_last_bwd = max(comm_free, comp_done[C - 1])
    bwd_done[C - 1] = start_last_bwd + t_bwd_c
    total_ms = max(comp_done[C - 1], bwd_done[C - 1])

    exposed_comm = max(0.0, total_ms - base.compute_time_ms)
    hidden_pct = 100.0 * max(0.0, base.comm_time_ms - exposed_comm) / max(base.comm_time_ms, 1e-9)

    return UlyssesMetrics(
        strategy="MicroChunk-Pipelined-Ulysses-Overlap",
        kv_comm_mb=base.kv_comm_mb,
        total_comm_mb=base.total_comm_mb,
        comm_time_ms=base.comm_time_ms,
        compute_time_ms=base.compute_time_ms,
        exposed_comm_ms=exposed_comm,
        total_latency_ms=total_ms,
        kv_comm_reduction=base.kv_comm_reduction,
        overlap_efficiency_pct=hidden_pct,
    )


def eval_dead_end_d1_prereplicated_gqa(cfg: UlyssesConfig) -> UlyssesMetrics:
    """Dead End D1: Replicates H_kv up to H_q (or max(H_kv, P)) before All-to-All."""
    q_bytes = _a2a_bytes_per_rank(cfg.seq_len, cfg.h_q, cfg.head_dim, cfg.sp_degree, cfg.dtype_bytes)
    o_bytes = q_bytes
    # Naive pre-replication inflates KV heads to full H_q before All-to-All
    kv_rep_bytes = 2.0 * _a2a_bytes_per_rank(cfg.seq_len, cfg.h_q, cfg.head_dim, cfg.sp_degree, cfg.dtype_bytes)
    total_bytes = q_bytes + kv_rep_bytes + o_bytes

    comm_ms = (total_bytes / (cfg.a2a_bw_gb_s * 1e9)) * 1e3
    comp_ms = _flash_attn_compute_ms(cfg)
    return UlyssesMetrics(
        strategy="DeadEnd-D1-PreReplicated-GQA",
        kv_comm_mb=kv_rep_bytes / 1e6,
        total_comm_mb=total_bytes / 1e6,
        comm_time_ms=comm_ms,
        compute_time_ms=comp_ms,
        exposed_comm_ms=comm_ms,
        total_latency_ms=comm_ms + comp_ms,
        kv_comm_reduction=1.0,
        overlap_efficiency_pct=0.0,
    )


def eval_dead_end_d2_sync_no_overlap(cfg: UlyssesConfig) -> UlyssesMetrics:
    """Dead End D2: Synchronous bulk All-to-All with zero compute-communication overlap."""
    # Even if KV is only replicated to sp_degree (P > H_kv), zero overlap exposes 100% comm
    rep_heads = max(cfg.h_kv, cfg.sp_degree)
    q_bytes = _a2a_bytes_per_rank(cfg.seq_len, cfg.h_q, cfg.head_dim, cfg.sp_degree, cfg.dtype_bytes)
    kv_bytes = 2.0 * _a2a_bytes_per_rank(cfg.seq_len, rep_heads, cfg.head_dim, cfg.sp_degree, cfg.dtype_bytes)
    total_bytes = 2.0 * q_bytes + kv_bytes
    comm_ms = (total_bytes / (cfg.a2a_bw_gb_s * 1e9)) * 1e3
    comp_ms = _flash_attn_compute_ms(cfg)
    return UlyssesMetrics(
        strategy="DeadEnd-D2-Sync-Bulk-NoOverlap",
        kv_comm_mb=kv_bytes / 1e6,
        total_comm_mb=total_bytes / 1e6,
        comm_time_ms=comm_ms,
        compute_time_ms=comp_ms,
        exposed_comm_ms=comm_ms,
        total_latency_ms=comm_ms + comp_ms,
        kv_comm_reduction=1.0,
        overlap_efficiency_pct=0.0,
    )


def eval_dead_end_d3_p_exceeds_hq(cfg: UlyssesConfig) -> UlyssesMetrics:
    """Dead End D3: Pure Ulysses when P > H_q (e.g., P = 2 * H_q) forcing dummy head padding."""
    p_over = 2 * cfg.h_q
    padded_hq = p_over  # Must pad H_q -> 2*H_q (50% dummy heads!)
    q_bytes = _a2a_bytes_per_rank(cfg.seq_len, padded_hq, cfg.head_dim, p_over, cfg.dtype_bytes)
    kv_bytes = 2.0 * _a2a_bytes_per_rank(cfg.seq_len, padded_hq, cfg.head_dim, p_over, cfg.dtype_bytes)
    total_bytes = 2.0 * q_bytes + kv_bytes
    comm_ms = (total_bytes / (cfg.a2a_bw_gb_s * 1e9)) * 1e3
    # Compute wastes 50% of FLOPs on dummy padded heads
    comp_ms = _flash_attn_compute_ms(
        UlyssesConfig(cfg.name, cfg.seq_len, padded_hq, cfg.h_kv, cfg.head_dim, p_over, cfg.dtype_bytes, cfg.a2a_bw_gb_s, cfg.attn_tflops),
        padded_h_q=padded_hq,
    )
    return UlyssesMetrics(
        strategy="DeadEnd-D3-Ulysses-P-Exceeds-Hq",
        kv_comm_mb=kv_bytes / 1e6,
        total_comm_mb=total_bytes / 1e6,
        comm_time_ms=comm_ms,
        compute_time_ms=comp_ms,
        exposed_comm_ms=comm_ms,
        total_latency_ms=comm_ms + comp_ms,
        kv_comm_reduction=0.5,
        overlap_efficiency_pct=0.0,
    )


def verify_exact_ulysses_gqa_parity(seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 attention parity between single-GPU GQA and sharded Ulysses GQA (P=8, H_q=16, H_kv=4)."""
    rng = np.random.default_rng(seed)
    N, H_q, H_kv, d, P = 64, 16, 4, 32, 8
    gqa_group = H_q // H_kv
    q = rng.standard_normal((N, H_q, d), dtype=np.float64)
    k = rng.standard_normal((N, H_kv, d), dtype=np.float64)
    v = rng.standard_normal((N, H_kv, d), dtype=np.float64)

    # Causal mask
    mask = np.triu(np.full((N, N), -1e30, dtype=np.float64), k=1)

    def _causal_attn(qh: np.ndarray, kh: np.ndarray, vh: np.ndarray) -> np.ndarray:
        sc = (qh @ kh.T) / math.sqrt(d) + mask
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        return pr @ vh

    # Single-GPU reference
    ref = np.zeros_like(q)
    for h in range(H_q):
        kv_idx = h // gqa_group
        ref[:, h, :] = _causal_attn(q[:, h, :], k[:, kv_idx, :], v[:, kv_idx, :])

    # Ulysses sequence-sharded -> All-to-All head-sharded (unreplicated unique KV multicast) -> All-to-All back
    chunk_n = N // P
    heads_per_rank = H_q // P
    # Initial sequence shards across P ranks
    q_seq_shards = [q[r * chunk_n : (r + 1) * chunk_n] for r in range(P)]
    k_seq_shards = [k[r * chunk_n : (r + 1) * chunk_n] for r in range(P)]
    v_seq_shards = [v[r * chunk_n : (r + 1) * chunk_n] for r in range(P)]

    # All-to-All 1: gather full sequence for each rank's local heads (unique KV head per subgroup)
    out_head_shards = []
    for r in range(P):
        h_start = r * heads_per_rank
        h_end = (r + 1) * heads_per_rank
        q_local = np.concatenate([q_seq_shards[src][:, h_start:h_end, :] for src in range(P)], axis=0)
        # Each rank r only needs KV head index h_start // gqa_group (single unique KV head!)
        kv_idx = h_start // gqa_group
        k_local = np.concatenate([k_seq_shards[src][:, kv_idx : kv_idx + 1, :] for src in range(P)], axis=0)
        v_local = np.concatenate([v_seq_shards[src][:, kv_idx : kv_idx + 1, :] for src in range(P)], axis=0)

        o_r = np.zeros_like(q_local)
        for lh in range(heads_per_rank):
            o_r[:, lh, :] = _causal_attn(q_local[:, lh, :], k_local[:, 0, :], v_local[:, 0, :])
        out_head_shards.append(o_r)

    # All-to-All 2: scatter back to sequence shards and reassemble
    reconstructed = np.zeros_like(q)
    for r in range(P):
        h_start = r * heads_per_rank
        h_end = (r + 1) * heads_per_rank
        reconstructed[:, h_start:h_end, :] = out_head_shards[r]

    return {
        "ulysses_unreplicated_gqa_max_err": float(np.max(np.abs(reconstructed - ref))),
        "unique_kv_heads_per_rank": 1.0,
    }


def build_configs() -> List[UlyssesConfig]:
    return [
        UlyssesConfig("llama3_70b_sp16_64k", seq_len=65_536, h_q=64, h_kv=8, head_dim=128, sp_degree=16, micro_chunks=4),
        UlyssesConfig("llama3_70b_sp32_128k", seq_len=131_072, h_q=64, h_kv=8, head_dim=128, sp_degree=32, micro_chunks=4),
        UlyssesConfig("qwen72b_sp16_128k", seq_len=131_072, h_q=64, h_kv=8, head_dim=128, sp_degree=16, micro_chunks=4),
    ]


def run_all_benchmarks() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for cfg in build_configs():
        rows.append(
            {
                "config": cfg.name,
                "sp_degree": cfg.sp_degree,
                "h_kv": cfg.h_kv,
                "alg1": eval_gqa_unreplicated_multicast(cfg),
                "alg2": eval_microchunk_pipelined_overlap(cfg),
                "d1": eval_dead_end_d1_prereplicated_gqa(cfg),
                "d2": eval_dead_end_d2_sync_no_overlap(cfg),
                "d3": eval_dead_end_d3_p_exceeds_hq(cfg),
            }
        )
    return rows
