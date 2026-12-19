"""
Simulator and exact FP64 parity engine for:
  `gqa-kv-head-replication-tp` — GQA KV-head replication vs all-gather trade-off
  when Tensor Parallelism (TP) degree P exceeds KV heads H_kv.

Compares:
  - Novel Algorithm 1: `Subgroup-SeqShard-LSE-Merge-TP`
      Partitions P ranks into H_kv subgroups of R = P / H_kv ranks. Each rank stores
      only L / R tokens of its subgroup's KV head (exact 1x cluster KV memory, R x
      reduction vs replication). On decode, gathers only Q across the R-rank subgroup
      (O(B * G * d) bytes, independent of sequence length L) and merges partial
      outputs via exact online log-sum-exp ReduceScatter.
  - Novel Algorithm 2: `Adaptive-Dual-Regime-KV-Router`
      Closed-form roofline & HBM-capacity crossover router that selects Replication
      only when L <= L_crit AND HBM utilization is slack, and automatically switches
      to Subgroup-SeqShard-LSE-Merge-TP when L > L_crit or KV memory binds, achieving
      Pareto-optimal latency and throughput across all context lengths.
  - Dead End D1: `Naive-Full-KV-Replication`
      Replicates KV cache R = P / H_kv times across TP ranks. Zero comm, but R x
      cluster KV-cache memory explosion slashes max batch size by R x and OOMs at
      long context.
  - Dead End D2: `Unoverlapped-KV-AllGather-Every-Step`
      Shards KV cache across R ranks (1x memory) but AllGathers the full KV cache
      (O(B * L * d) bytes) across the subgroup before attention, causing severe
      interconnect bandwidth collapse at long L.
  - Dead End D3: `Duplicate-KV-Weight-With-Redundant-AllGather`
      Replicates KV projection weights AND KV cache while still synchronizing KV
      activations across the subgroup, paying both R x memory and comm overhead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np


@dataclass(frozen=True)
class GQATPConfig:
    name: str
    h_q: int               # Total query heads (e.g., 64 or 128)
    h_kv: int              # Total KV heads (e.g., 8 or 4)
    tp_degree: int         # Tensor parallel degree P > h_kv (e.g., 16 or 32)
    head_dim: int          # Head dimension d (e.g., 128)
    num_layers: int        # Transformer layers
    batch_size: int        # Active decode batch size B
    seq_len: int           # Context length L
    bytes_per_elem: int = 2  # FP16/BF16 = 2 bytes
    hbm_bw_gbps: float = 3350.0        # H100 SXM HBM3 BW (GB/s)
    interconnect_bw_gbps: float = 450.0  # Unidirectional NVLink / IB BW per rank (GB/s)
    hbm_kv_budget_gb: float = 40.0     # Per-GPU HBM budget available for KV cache (GB)
    comm_latency_us: float = 4.0       # Base collective launch latency (us)

    @property
    def replication_factor(self) -> int:
        assert self.tp_degree > self.h_kv and self.tp_degree % self.h_kv == 0
        return self.tp_degree // self.h_kv

    @property
    def gqa_group_size(self) -> int:
        assert self.h_q % self.h_kv == 0
        return self.h_q // self.h_kv

    @property
    def q_heads_per_rank(self) -> int:
        assert self.h_q % self.tp_degree == 0
        return self.h_q // self.tp_degree


@dataclass(frozen=True)
class GQATPMetrics:
    strategy: str
    kv_mem_per_rank_gb: float
    cluster_kv_mem_gb: float
    kv_mem_replication_ratio: float
    comm_bytes_per_layer: int
    hbm_read_bytes_per_layer: int
    step_latency_us: float
    max_batch_size: int
    throughput_tok_per_s: float
    oom: bool


def _base_cluster_kv_bytes(cfg: GQATPConfig) -> int:
    # 2 (K and V) * num_layers * B * h_kv * L * d * bytes_per_elem
    return 2 * cfg.num_layers * cfg.batch_size * cfg.h_kv * cfg.seq_len * cfg.head_dim * cfg.bytes_per_elem


def _ring_collective_time_us(payload_bytes: int, group_size: int, bw_gbps: float, base_lat_us: float) -> float:
    if group_size <= 1 or payload_bytes <= 0:
        return 0.0
    # Ring AllGather / ReduceScatter transfers (R - 1) / R of total payload per rank
    effective_bytes = payload_bytes * (group_size - 1) / group_size
    transfer_us = (effective_bytes / (bw_gbps * 1e9)) * 1e6
    return base_lat_us + transfer_us


def eval_dead_end_d1_full_replication(cfg: GQATPConfig) -> GQATPMetrics:
    """Dead End D1: Replicate KV head R = P / H_kv times across subgroup."""
    R = cfg.replication_factor
    base_cluster = _base_cluster_kv_bytes(cfg)
    cluster_kv_bytes = base_cluster * R
    per_rank_kv_bytes = cluster_kv_bytes / cfg.tp_degree  # 1 full KV head per rank
    per_rank_gb = per_rank_kv_bytes / 1e9
    cluster_gb = cluster_kv_bytes / 1e9

    # Each rank reads 1 full KV head of length L from HBM per layer
    hbm_read_layer = 2 * cfg.batch_size * 1 * cfg.seq_len * cfg.head_dim * cfg.bytes_per_elem
    hbm_time_us = (hbm_read_layer / (cfg.hbm_bw_gbps * 1e9)) * 1e6 * cfg.num_layers
    comm_bytes_layer = 0
    step_us = hbm_time_us

    # Max batch size constrained by per-rank KV budget
    bytes_per_seq_per_rank = per_rank_kv_bytes / cfg.batch_size
    max_batch = max(0, int((cfg.hbm_kv_budget_gb * 1e9) // bytes_per_seq_per_rank))
    oom = per_rank_gb > cfg.hbm_kv_budget_gb
    effective_batch = min(cfg.batch_size, max_batch) if max_batch > 0 else 0
    throughput = (effective_batch / (step_us * 1e-6)) if (not oom and step_us > 0) else 0.0

    return GQATPMetrics(
        strategy="D1:Naive-Full-KV-Replication",
        kv_mem_per_rank_gb=per_rank_gb,
        cluster_kv_mem_gb=cluster_gb,
        kv_mem_replication_ratio=float(R),
        comm_bytes_per_layer=comm_bytes_layer,
        hbm_read_bytes_per_layer=hbm_read_layer,
        step_latency_us=step_us,
        max_batch_size=max_batch,
        throughput_tok_per_s=throughput,
        oom=oom,
    )


def eval_dead_end_d2_kv_allgather(cfg: GQATPConfig) -> GQATPMetrics:
    """Dead End D2: Shard KV across R ranks (1x memory) but AllGather full KV cache every step."""
    R = cfg.replication_factor
    base_cluster = _base_cluster_kv_bytes(cfg)
    per_rank_kv_bytes = base_cluster / cfg.tp_degree  # 1/R of a KV head per rank
    per_rank_gb = per_rank_kv_bytes / 1e9
    cluster_gb = base_cluster / 1e9

    # Must AllGather full KV head (2 * B * L * d * bytes) across R ranks per layer
    full_kv_head_layer = 2 * cfg.batch_size * cfg.seq_len * cfg.head_dim * cfg.bytes_per_elem
    comm_bytes_layer = full_kv_head_layer
    comm_us_layer = _ring_collective_time_us(
        comm_bytes_layer, R, cfg.interconnect_bw_gbps, cfg.comm_latency_us
    )
    # Local HBM read of 1/R shard + materialized gathered KV read
    hbm_read_layer = full_kv_head_layer + (full_kv_head_layer // R)
    hbm_us_layer = (hbm_read_layer / (cfg.hbm_bw_gbps * 1e9)) * 1e6
    step_us = (comm_us_layer + hbm_us_layer) * cfg.num_layers

    bytes_per_seq_per_rank = per_rank_kv_bytes / cfg.batch_size
    max_batch = max(0, int((cfg.hbm_kv_budget_gb * 1e9) // bytes_per_seq_per_rank))
    oom = per_rank_gb > cfg.hbm_kv_budget_gb
    throughput = (cfg.batch_size / (step_us * 1e-6)) if (not oom and step_us > 0) else 0.0

    return GQATPMetrics(
        strategy="D2:Unoverlapped-KV-AllGather-Every-Step",
        kv_mem_per_rank_gb=per_rank_gb,
        cluster_kv_mem_gb=cluster_gb,
        kv_mem_replication_ratio=1.0,
        comm_bytes_per_layer=comm_bytes_layer,
        hbm_read_bytes_per_layer=hbm_read_layer,
        step_latency_us=step_us,
        max_batch_size=max_batch,
        throughput_tok_per_s=throughput,
        oom=oom,
    )


def eval_dead_end_d3_dup_weight_redundant_comm(cfg: GQATPConfig) -> GQATPMetrics:
    """Dead End D3: Replicates KV cache R x AND still synchronizes KV projections across subgroup."""
    R = cfg.replication_factor
    base_cluster = _base_cluster_kv_bytes(cfg)
    cluster_kv_bytes = base_cluster * R
    per_rank_kv_bytes = cluster_kv_bytes / cfg.tp_degree
    per_rank_gb = per_rank_kv_bytes / 1e9
    cluster_gb = cluster_kv_bytes / 1e9

    hbm_read_layer = 2 * cfg.batch_size * cfg.seq_len * cfg.head_dim * cfg.bytes_per_elem
    # Redundant per-token KV AllGather across subgroup of size R
    comm_bytes_layer = 2 * cfg.batch_size * R * cfg.head_dim * cfg.bytes_per_elem
    comm_us_layer = _ring_collective_time_us(
        comm_bytes_layer, R, cfg.interconnect_bw_gbps, cfg.comm_latency_us
    )
    hbm_us_layer = (hbm_read_layer / (cfg.hbm_bw_gbps * 1e9)) * 1e6
    step_us = (hbm_us_layer + comm_us_layer) * cfg.num_layers

    bytes_per_seq_per_rank = per_rank_kv_bytes / cfg.batch_size
    max_batch = max(0, int((cfg.hbm_kv_budget_gb * 1e9) // bytes_per_seq_per_rank))
    oom = per_rank_gb > cfg.hbm_kv_budget_gb
    throughput = (cfg.batch_size / (step_us * 1e-6)) if (not oom and step_us > 0) else 0.0

    return GQATPMetrics(
        strategy="D3:Duplicate-KV-With-Redundant-Comm",
        kv_mem_per_rank_gb=per_rank_gb,
        cluster_kv_mem_gb=cluster_gb,
        kv_mem_replication_ratio=float(R),
        comm_bytes_per_layer=comm_bytes_layer,
        hbm_read_bytes_per_layer=hbm_read_layer,
        step_latency_us=step_us,
        max_batch_size=max_batch,
        throughput_tok_per_s=throughput,
        oom=oom,
    )


def eval_alg1_subgroup_seqshard_lse(cfg: GQATPConfig) -> GQATPMetrics:
    """
    Novel Algorithm 1: `Subgroup-SeqShard-LSE-Merge-TP`
    - Shards KV cache along sequence length L/R across the R ranks sharing a KV head.
      Exact 1.0x cluster KV memory (R x lower than D1) and R x lower HBM read per rank!
    - AllGathers only the decode queries Q (B * G * d * bytes) across R ranks,
      computes exact local attention + LSE on L/R tokens, and runs ReduceScatter
      (B * G * (d + 2) * bytes, FP32 LSE metadata) to return exact outputs.
    - Total comm is O(B * G * d), completely independent of sequence length L!
    """
    R = cfg.replication_factor
    G = cfg.gqa_group_size
    base_cluster = _base_cluster_kv_bytes(cfg)
    per_rank_kv_bytes = base_cluster / cfg.tp_degree  # L/R tokens of 1 KV head
    per_rank_gb = per_rank_kv_bytes / 1e9
    cluster_gb = base_cluster / 1e9

    # Local HBM read is ONLY 1/R of the KV head!
    hbm_read_layer = (2 * cfg.batch_size * cfg.seq_len * cfg.head_dim * cfg.bytes_per_elem) // R
    hbm_us_layer = (hbm_read_layer / (cfg.hbm_bw_gbps * 1e9)) * 1e6

    # Comm: Q AllGather (B * G * d * b) + LSE-O ReduceScatter (B * G * (d * b + 8))
    q_ag_bytes = cfg.batch_size * G * cfg.head_dim * cfg.bytes_per_elem
    lse_rs_bytes = cfg.batch_size * G * (cfg.head_dim * cfg.bytes_per_elem + 8)
    comm_bytes_layer = q_ag_bytes + lse_rs_bytes

    comm_us_layer = (
        _ring_collective_time_us(q_ag_bytes, R, cfg.interconnect_bw_gbps, cfg.comm_latency_us)
        + _ring_collective_time_us(lse_rs_bytes, R, cfg.interconnect_bw_gbps, cfg.comm_latency_us)
    )
    step_us = (hbm_us_layer + comm_us_layer) * cfg.num_layers

    bytes_per_seq_per_rank = per_rank_kv_bytes / cfg.batch_size
    max_batch = max(0, int((cfg.hbm_kv_budget_gb * 1e9) // bytes_per_seq_per_rank))
    oom = per_rank_gb > cfg.hbm_kv_budget_gb
    throughput = (cfg.batch_size / (step_us * 1e-6)) if (not oom and step_us > 0) else 0.0

    return GQATPMetrics(
        strategy="Alg1:Subgroup-SeqShard-LSE-Merge-TP",
        kv_mem_per_rank_gb=per_rank_gb,
        cluster_kv_mem_gb=cluster_gb,
        kv_mem_replication_ratio=1.0,
        comm_bytes_per_layer=comm_bytes_layer,
        hbm_read_bytes_per_layer=hbm_read_layer,
        step_latency_us=step_us,
        max_batch_size=max_batch,
        throughput_tok_per_s=throughput,
        oom=oom,
    )


def compute_crossover_seq_len(cfg: GQATPConfig) -> float:
    """
    Closed-form analytical crossover sequence length L_crit where
    Alg1 (Subgroup-SeqShard-LSE-Merge) beats D1 (Full-KV-Replication) in latency.
    Savings in HBM read time per layer: ((R - 1)/R) * (2 * B * L * d * b) / BW_hbm
    Extra comm time per layer: 2 * lat_comm + ((R - 1)/R) * (comm_bytes) / BW_ic
    """
    R = cfg.replication_factor
    G = cfg.gqa_group_size
    frac = (R - 1) / R
    q_ag_bytes = cfg.batch_size * G * cfg.head_dim * cfg.bytes_per_elem
    lse_rs_bytes = cfg.batch_size * G * (cfg.head_dim * cfg.bytes_per_elem + 8)
    comm_us = 2.0 * cfg.comm_latency_us + (frac * (q_ag_bytes + lse_rs_bytes) / (cfg.interconnect_bw_gbps * 1e9)) * 1e6
    hbm_us_per_tok = (frac * 2 * cfg.batch_size * cfg.head_dim * cfg.bytes_per_elem / (cfg.hbm_bw_gbps * 1e9)) * 1e6
    return comm_us / hbm_us_per_tok


def eval_alg2_adaptive_dual_regime_router(cfg: GQATPConfig) -> GQATPMetrics:
    """
    Novel Algorithm 2: `Adaptive-Dual-Regime-KV-Router`
    Chooses Replication strictly when D1 fits within 80% of HBM KV budget AND
    L < L_crit (where collective launch latency dominates tiny HBM read savings);
    otherwise routes to Subgroup-SeqShard-LSE-Merge-TP.
    """
    d1 = eval_dead_end_d1_full_replication(cfg)
    a1 = eval_alg1_subgroup_seqshard_lse(cfg)
    l_crit = compute_crossover_seq_len(cfg)

    use_replication = (not d1.oom) and (d1.kv_mem_per_rank_gb <= 0.80 * cfg.hbm_kv_budget_gb) and (cfg.seq_len < l_crit)
    chosen = d1 if use_replication else a1
    return GQATPMetrics(
        strategy=f"Alg2:Adaptive-Router({'Rep' if use_replication else 'SeqShard'})",
        kv_mem_per_rank_gb=chosen.kv_mem_per_rank_gb,
        cluster_kv_mem_gb=chosen.cluster_kv_mem_gb,
        kv_mem_replication_ratio=chosen.kv_mem_replication_ratio,
        comm_bytes_per_layer=chosen.comm_bytes_per_layer,
        hbm_read_bytes_per_layer=chosen.hbm_read_bytes_per_layer,
        step_latency_us=chosen.step_latency_us,
        max_batch_size=chosen.max_batch_size,
        throughput_tok_per_s=chosen.throughput_tok_per_s,
        oom=chosen.oom,
    )


def verify_exact_subgroup_seqshard_lse_parity(
    seed: int = 42,
    h_q: int = 32,
    h_kv: int = 4,
    tp_degree: int = 16,
    seq_len: int = 1024,
    head_dim: int = 64,
) -> Dict[str, float]:
    """
    Exact FP64 numerical parity check between:
      (1) Reference full-KV GQA attention on unsharded K, V.
      (2) Subgroup-SeqShard-LSE-Merge-TP where each KV head is sharded across
          R = tp_degree / h_kv ranks along sequence length, each rank computes
          local online softmax (O_r, m_r, l_r) on its L/R slice, and exact
          log-sum-exp ReduceScatter merges the partial outputs.
    """
    rng = np.random.default_rng(seed)
    R = tp_degree // h_kv
    G = h_q // h_kv
    scale = 1.0 / math.sqrt(head_dim)

    Q = rng.standard_normal((h_q, head_dim), dtype=np.float64)
    K = rng.standard_normal((h_kv, seq_len, head_dim), dtype=np.float64)
    V = rng.standard_normal((h_kv, seq_len, head_dim), dtype=np.float64)

    # 1. Exact unsharded reference GQA
    ref_out = np.zeros((h_q, head_dim), dtype=np.float64)
    for g_idx in range(h_kv):
        q_grp = Q[g_idx * G : (g_idx + 1) * G]  # (G, d)
        logits = (q_grp @ K[g_idx].T) * scale   # (G, L)
        m = np.max(logits, axis=-1, keepdims=True)
        w = np.exp(logits - m)
        probs = w / np.sum(w, axis=-1, keepdims=True)
        ref_out[g_idx * G : (g_idx + 1) * G] = probs @ V[g_idx]

    # 2. Subgroup-SeqShard-LSE-Merge-TP
    sharded_out = np.zeros((h_q, head_dim), dtype=np.float64)
    shard_len = seq_len // R
    assert seq_len % R == 0

    for g_idx in range(h_kv):
        # Subgroup AllGather of Q for this KV head
        q_grp = Q[g_idx * G : (g_idx + 1) * G]  # (G, d)
        partial_o = []
        partial_m = []
        partial_l = []

        # Each of the R ranks computes local attention over its L/R KV shard
        for r in range(R):
            k_slice = K[g_idx, r * shard_len : (r + 1) * shard_len]
            v_slice = V[g_idx, r * shard_len : (r + 1) * shard_len]
            logits_r = (q_grp @ k_slice.T) * scale  # (G, L/R)
            m_r = np.max(logits_r, axis=-1, keepdims=True)
            w_r = np.exp(logits_r - m_r)
            l_r = np.sum(w_r, axis=-1, keepdims=True)
            o_r = (w_r @ v_slice) / l_r
            partial_o.append(o_r)
            partial_m.append(m_r)
            partial_l.append(l_r)

        # Exact log-sum-exp ReduceScatter across the R subgroup ranks
        m_stack = np.stack(partial_m, axis=0)  # (R, G, 1)
        l_stack = np.stack(partial_l, axis=0)  # (R, G, 1)
        o_stack = np.stack(partial_o, axis=0)  # (R, G, d)

        m_global = np.max(m_stack, axis=0, keepdims=True)  # (1, G, 1)
        scaled_l = l_stack * np.exp(m_stack - m_global)    # (R, G, 1)
        denom = np.sum(scaled_l, axis=0)                   # (G, 1)
        merged_o = np.sum(scaled_l * o_stack, axis=0) / denom  # (G, d)
        sharded_out[g_idx * G : (g_idx + 1) * G] = merged_o

    max_err = float(np.max(np.abs(ref_out - sharded_out)))
    return {
        "max_abs_err": max_err,
        "replication_factor": float(R),
        "kv_tokens_per_rank": float(shard_len),
    }


def run_all_benchmarks() -> List[Dict[str, object]]:
    """Run standardized TP > H_kv benchmark matrix across Llama-3 / Qwen-2.5 scale regimes."""
    scenarios = [
        # Short context: latency-sensitive (Alg2 routes to Replication, zero comm)
        GQATPConfig("Llama3-70B-TP16-Short2K", h_q=64, h_kv=8, tp_degree=16, head_dim=128, num_layers=80, batch_size=8, seq_len=2048),
        # Medium-long context: HBM read savings dominate comm
        GQATPConfig("Llama3-70B-TP16-Long32K", h_q=64, h_kv=8, tp_degree=16, head_dim=128, num_layers=80, batch_size=16, seq_len=32768),
        # Extreme long context with TP=32 (R=4): D1 OOMs, D2 collapses on comm, Alg1/Alg2 thrive
        GQATPConfig("Llama3-70B-TP32-Long128K", h_q=64, h_kv=8, tp_degree=32, head_dim=128, num_layers=80, batch_size=16, seq_len=131072, interconnect_bw_gbps=200.0),
        # Ultra-high GQA ratio (H_kv=4, TP=16 -> R=4)
        GQATPConfig("Qwen-GQA4-TP16-Long64K", h_q=64, h_kv=4, tp_degree=16, head_dim=128, num_layers=64, batch_size=32, seq_len=65536),
    ]
    results = []
    for cfg in scenarios:
        results.append({
            "scenario": cfg.name,
            "cfg": cfg,
            "l_crit": compute_crossover_seq_len(cfg),
            "alg1": eval_alg1_subgroup_seqshard_lse(cfg),
            "alg2": eval_alg2_adaptive_dual_regime_router(cfg),
            "d1": eval_dead_end_d1_full_replication(cfg),
            "d2": eval_dead_end_d2_kv_allgather(cfg),
            "d3": eval_dead_end_d3_dup_weight_redundant_comm(cfg),
        })
    return results
