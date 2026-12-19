"""Deterministic simulator for Two-Level NVLink + InfiniBand Hierarchical All-to-All (`HierEP-AllToAll`).

Compares three MoE Expert-Parallel (EP) All-to-All dispatch+combine designs across
EP = 64, 128, 256, 512, 1024 GPUs (8 GPUs/node, NVLink 900 GB/s, IB 50 GB/s):
  1. Flat All-to-All: direct per-expert RDMA over IB (no node-level token dedup).
  2. Naive Two-Hop: intra-node NVLink gather + sequential un-deduplicated IB relay (no dedup, no overlap).
  3. HierEP-AllToAll (DeepEP-style): node-limited top-M routing + node-local token deduplication
     + rail-striped IB dispatch + chunked NVLink-IB pipeline overlap.

Also probes exact failure/crossover regimes for the graveyard:
  - G1: Small-batch / decode latency inversion (Flat beats HierEP below crossover token count).
  - G2: Unconstrained uniform top-k routing at large EP (dedup factor collapses toward 1.0x without node-limit M).
  - G3: Single-leader GPU IB aggregation bottleneck (8x serialization vs rail-striped 8-GPU dispatch).
  - G4: Unpipelined / over-chunked two-hop dispatch (synchronization overhead or exposed NVLink latency).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math
import numpy as np

DEFAULT_SEED = 20261218


@dataclass(frozen=True)
class ClusterConfig:
    ep_size: int                  # Total EP GPUs (64..1024)
    gpus_per_node: int = 8        # NVLink domain size G
    bw_nvlink_gbps: float = 900.0 # Intra-node NVLink effective BW per GPU (GB/s)
    bw_ib_gbps: float = 50.0      # Inter-node IB NDR effective BW per GPU (GB/s)
    alpha_nvlink_us: float = 1.5  # Intra-node NVLink hop latency (us)
    alpha_ib_us: float = 5.0      # Inter-node IB RDMA hop latency (us)

    @property
    def num_nodes(self) -> int:
        assert self.ep_size % self.gpus_per_node == 0
        return self.ep_size // self.gpus_per_node


@dataclass(frozen=True)
class WorkloadConfig:
    tokens_per_gpu: int = 4096    # Micro-batch tokens per GPU
    hidden_dim: int = 7168        # DeepSeek-V3 style hidden dim
    bytes_per_elem: int = 2       # BF16 activations
    top_k: int = 8                # Top-k experts per token
    node_limit_m: int = 4         # Node-limited routing cap M (DeepSeek-V3: M=4)
    pipeline_chunks: int = 4      # NVLink-IB pipeline micro-chunks C

    @property
    def token_bytes(self) -> int:
        return self.hidden_dim * self.bytes_per_elem


def sample_routing_stats(
    cluster: ClusterConfig,
    workload: WorkloadConfig,
    node_limited: bool,
    seed: int = DEFAULT_SEED,
    skew_zipf: float = 0.0,
) -> dict[str, float]:
    """Deterministically sample per-token expert routes and measure exact dedup stats.

    Returns exact empirical averages per token:
      - avg_total_experts: k
      - avg_remote_expert_copies: number of selected experts on remote nodes (Flat IB msgs/token)
      - avg_unique_nodes: distinct destination nodes per token (<= min(k, N_nodes))
      - avg_unique_remote_nodes: distinct remote nodes per token (HierEP IB msgs/token)
      - avg_local_experts: experts on the sender's own node
      - dedup_reduction_factor: avg_remote_expert_copies / avg_unique_remote_nodes
    """
    rng = np.random.default_rng(seed + cluster.ep_size + (1000 if node_limited else 0))
    n_tok = workload.tokens_per_gpu
    n_nodes = cluster.num_nodes
    g = cluster.gpus_per_node
    k = workload.top_k
    m_cap = min(workload.node_limit_m, n_nodes) if node_limited else n_nodes

    # Sender is on node 0 (by symmetry all nodes have identical distribution)
    sender_node = 0

    if node_limited:
        # Step 1: select M distinct candidate nodes per token (uniform or Zipf-skewed)
        # Step 2: select k distinct experts from those M*G experts
        # Vectorized deterministic sampling:
        # For each token, draw M distinct nodes from [0, n_nodes)
        if skew_zipf <= 0.0:
            # Uniform selection of M nodes
            # Use random scores + argpartition for fast vectorized distinct sampling
            node_scores = rng.random((n_tok, n_nodes))
            chosen_nodes = np.argpartition(node_scores, m_cap, axis=1)[:, :m_cap]  # (n_tok, m_cap)
        else:
            ranks = np.arange(1, n_nodes + 1, dtype=np.float64)
            probs = (ranks ** (-skew_zipf))
            probs /= probs.sum()
            chosen_nodes = np.array([
                rng.choice(n_nodes, size=m_cap, replace=False, p=probs)
                for _ in range(n_tok)
            ])

        # Within the M*G candidate experts, pick k distinct experts uniformly
        cand_experts = m_cap * g
        exp_scores = rng.random((n_tok, cand_experts))
        chosen_local_exp = np.argpartition(exp_scores, k, axis=1)[:, :k]
        # Map local expert index -> which of the M chosen nodes it belongs to
        chosen_node_slot = chosen_local_exp // g
        dest_nodes = np.take_along_axis(chosen_nodes, chosen_node_slot, axis=1)  # (n_tok, k)
    else:
        # Unconstrained top-k across all EP = n_nodes * g experts
        # Sample k distinct experts per token using vectorized random permutation / choice
        ep = cluster.ep_size
        # Fast exact sampling without replacement for small k=8 out of ep>=64
        dest_experts = np.empty((n_tok, k), dtype=np.int32)
        for i in range(n_tok):
            dest_experts[i] = rng.choice(ep, size=k, replace=False)
        dest_nodes = dest_experts // g

    # Compute exact per-token counts
    is_remote = dest_nodes != sender_node
    remote_expert_copies = np.sum(is_remote, axis=1)  # Flat IB messages per token
    local_experts = k - remote_expert_copies

    # Unique nodes and unique remote nodes per token (exact via sorted diff)
    sorted_nodes = np.sort(dest_nodes, axis=1)
    unique_mask = np.ones_like(sorted_nodes, dtype=bool)
    unique_mask[:, 1:] = sorted_nodes[:, 1:] != sorted_nodes[:, :-1]
    unique_nodes = np.sum(unique_mask, axis=1)

    # Unique remote nodes = unique_nodes - (1 if sender_node in dest_nodes else 0)
    has_local = np.any(dest_nodes == sender_node, axis=1)
    unique_remote_nodes = unique_nodes - has_local.astype(np.int32)

    avg_remote_copies = float(np.mean(remote_expert_copies))
    avg_unique_nodes = float(np.mean(unique_nodes))
    avg_unique_remote = float(np.mean(unique_remote_nodes))
    avg_local = float(np.mean(local_experts))
    dedup_factor = avg_remote_copies / avg_unique_remote if avg_unique_remote > 0 else 1.0

    # Max observed values for formal bound checks
    max_unique_nodes = int(np.max(unique_nodes))
    max_unique_remote = int(np.max(unique_remote_nodes))

    return {
        "avg_total_experts": float(k),
        "avg_remote_expert_copies": avg_remote_copies,
        "avg_unique_nodes": avg_unique_nodes,
        "avg_unique_remote_nodes": avg_unique_remote,
        "avg_local_experts": avg_local,
        "dedup_reduction_factor": dedup_factor,
        "max_unique_nodes": float(max_unique_nodes),
        "max_unique_remote_nodes": float(max_unique_remote),
    }


def _bytes_to_us(n_bytes: float, bw_gbps: float) -> float:
    """Convert byte volume and bandwidth (GB/s = 1e9 B/s) to microseconds."""
    return (n_bytes / (bw_gbps * 1e9)) * 1e6


def simulate_ep_point(
    cluster: ClusterConfig,
    workload: WorkloadConfig,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Simulate Flat All-to-All, Naive Two-Hop, and HierEP-AllToAll at a single EP scale."""
    # Unconstrained routing stats (for Flat baseline & unconstrained dedup comparison)
    stats_unconstrained = sample_routing_stats(cluster, workload, node_limited=False, seed=seed)
    # Node-limited routing stats (for HierEP-AllToAll & Flat-with-node-limit)
    stats_limited = sample_routing_stats(cluster, workload, node_limited=True, seed=seed)

    tok_bytes = workload.tokens_per_gpu * workload.token_bytes
    k = workload.top_k
    c = workload.pipeline_chunks

    # 1. Flat All-to-All (unconstrained top-k, direct RDMA per expert, no node dedup)
    # Each GPU sends avg_remote_expert_copies * tok_bytes over IB, and local copies over NVLink.
    flat_ib_bytes = stats_unconstrained["avg_remote_expert_copies"] * tok_bytes
    flat_nv_bytes = stats_unconstrained["avg_local_experts"] * tok_bytes
    t_flat_ib = _bytes_to_us(flat_ib_bytes, cluster.bw_ib_gbps)
    t_flat_nv = _bytes_to_us(flat_nv_bytes, cluster.bw_nvlink_gbps)
    # Flat runs IB and NVLink concurrently per dispatch (single-stage)
    flat_dispatch_us = cluster.alpha_ib_us + max(t_flat_ib, t_flat_nv)
    flat_total_us = 2.0 * flat_dispatch_us  # Dispatch + Combine

    # 2. Naive Two-Hop (sequential NVLink gather + un-deduplicated IB relay + NVLink scatter, no overlap)
    # Without token deduplication, every remote expert copy still crosses IB, PLUS full k copies cross NVLink twice.
    naive_ib_bytes = stats_unconstrained["avg_remote_expert_copies"] * tok_bytes
    naive_nv_bytes = float(k) * tok_bytes
    t_naive_ib = _bytes_to_us(naive_ib_bytes, cluster.bw_ib_gbps)
    t_naive_nv = _bytes_to_us(naive_nv_bytes, cluster.bw_nvlink_gbps)
    naive_dispatch_us = (
        cluster.alpha_nvlink_us + t_naive_nv
        + cluster.alpha_ib_us + t_naive_ib
        + cluster.alpha_nvlink_us + t_naive_nv
    )
    naive_total_us = 2.0 * naive_dispatch_us

    # 3. HierEP-AllToAll (node-limited top-M + node-local dedup + rail-striped IB + NVLink-IB pipeline overlap)
    # Inter-node IB volume: only 1 copy per unique remote node!
    hierep_ib_bytes = stats_limited["avg_unique_remote_nodes"] * tok_bytes
    # Intra-node NVLink fan-out volume on receiver node: k expert copies per token (or remote copies fanned out)
    hierep_nv_bytes = float(k) * tok_bytes
    t_hierep_ib = _bytes_to_us(hierep_ib_bytes, cluster.bw_ib_gbps)
    t_hierep_nv = _bytes_to_us(hierep_nv_bytes, cluster.bw_nvlink_gbps)
    # Chunked C-stage pipeline overlap between IB dispatch and NVLink fan-out:
    # T_pipe = alpha_ib + alpha_nv + max(T_ib, T_nv) + min(T_ib, T_nv) / C
    hierep_dispatch_us = (
        cluster.alpha_ib_us
        + cluster.alpha_nvlink_us
        + max(t_hierep_ib, t_hierep_nv)
        + min(t_hierep_ib, t_hierep_nv) / float(c)
    )
    hierep_total_us = 2.0 * hierep_dispatch_us

    # Also compute HierEP without node-limited routing (dedup only, for Graveyard G2)
    dedup_only_ib_bytes = stats_unconstrained["avg_unique_remote_nodes"] * tok_bytes
    t_dedup_only_ib = _bytes_to_us(dedup_only_ib_bytes, cluster.bw_ib_gbps)
    dedup_only_dispatch_us = (
        cluster.alpha_ib_us
        + cluster.alpha_nvlink_us
        + max(t_dedup_only_ib, t_hierep_nv)
        + min(t_dedup_only_ib, t_hierep_nv) / float(c)
    )

    ib_traffic_reduction = flat_ib_bytes / hierep_ib_bytes
    speedup_vs_flat = flat_total_us / hierep_total_us
    speedup_vs_naive = naive_total_us / hierep_total_us

    return {
        "ep_size": cluster.ep_size,
        "num_nodes": cluster.num_nodes,
        "flat_ib_mb": flat_ib_bytes / 1e6,
        "hierep_ib_mb": hierep_ib_bytes / 1e6,
        "ib_traffic_reduction": ib_traffic_reduction,
        "unconstrained_dedup_factor": stats_unconstrained["dedup_reduction_factor"],
        "limited_dedup_factor": stats_limited["dedup_reduction_factor"],
        "max_unique_nodes_limited": int(stats_limited["max_unique_nodes"]),
        "flat_total_us": flat_total_us,
        "naive_twohop_total_us": naive_total_us,
        "hierep_total_us": hierep_total_us,
        "dedup_only_total_us": 2.0 * dedup_only_dispatch_us,
        "speedup_vs_flat": speedup_vs_flat,
        "speedup_vs_naive": speedup_vs_naive,
    }


def run_ep_sweep(
    ep_sizes: list[int] | None = None,
    workload: WorkloadConfig | None = None,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Run full deterministic sweep across EP = 64, 128, 256, 512, 1024."""
    if ep_sizes is None:
        ep_sizes = [64, 128, 256, 512, 1024]
    if workload is None:
        workload = WorkloadConfig()
    return [
        simulate_ep_point(ClusterConfig(ep_size=ep), workload, seed=seed)
        for ep in ep_sizes
    ]


def probe_graveyard_failures(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Quantitatively measure all 4 graveyard failure modes."""
    cluster_256 = ClusterConfig(ep_size=256)
    cluster_1024 = ClusterConfig(ep_size=1024)

    # G1: Small-batch latency inversion (decode T=1..8 tokens/GPU at EP=256)
    w_decode_1 = WorkloadConfig(tokens_per_gpu=1)
    res_decode_1 = simulate_ep_point(cluster_256, w_decode_1, seed=seed)
    # Find exact crossover token count where HierEP first beats Flat
    crossover_tokens = None
    for t in range(1, 65):
        r = simulate_ep_point(cluster_256, WorkloadConfig(tokens_per_gpu=t), seed=seed)
        if r["hierep_total_us"] < r["flat_total_us"]:
            crossover_tokens = t
            break

    # G2: Unconstrained uniform top-k routing at EP=1024 (128 nodes) without node-limited M
    res_1024 = simulate_ep_point(cluster_1024, WorkloadConfig(), seed=seed)

    # G3: Single-leader GPU IB aggregation bottleneck (1 NIC handles all 8 GPUs' IB traffic)
    w_std = WorkloadConfig()
    tok_bytes = w_std.tokens_per_gpu * w_std.token_bytes
    stats_lim = sample_routing_stats(cluster_256, w_std, node_limited=True, seed=seed)
    hierep_ib_bytes = stats_lim["avg_unique_remote_nodes"] * tok_bytes
    leader_ib_bytes = 8.0 * hierep_ib_bytes
    t_leader_ib_us = _bytes_to_us(leader_ib_bytes, cluster_256.bw_ib_gbps)
    t_rail_ib_us = _bytes_to_us(hierep_ib_bytes, cluster_256.bw_ib_gbps)
    leader_slowdown_vs_flat = (2.0 * (cluster_256.alpha_ib_us + t_leader_ib_us)) / res_1024["flat_total_us"]

    # G4: Unpipelined / Naive Two-Hop overhead (no dedup, no pipeline overlap)
    res_256 = simulate_ep_point(cluster_256, w_std, seed=seed)

    return {
        "G1_small_batch_inversion": {
            "ep_size": 256,
            "decode_T1_flat_us": res_decode_1["flat_total_us"],
            "decode_T1_hierep_us": res_decode_1["hierep_total_us"],
            "flat_faster_at_T1": res_decode_1["flat_total_us"] < res_decode_1["hierep_total_us"],
            "crossover_tokens_per_gpu": crossover_tokens,
        },
        "G2_unconstrained_dedup_collapse": {
            "ep_size": 1024,
            "num_nodes": 128,
            "unconstrained_dedup_factor": res_1024["unconstrained_dedup_factor"],
            "limited_M4_dedup_factor": res_1024["limited_dedup_factor"],
            "unconstrained_speedup_vs_flat": res_1024["flat_total_us"] / res_1024["dedup_only_total_us"],
            "limited_M4_speedup_vs_flat": res_1024["speedup_vs_flat"],
        },
        "G3_single_leader_bottleneck": {
            "ep_size": 256,
            "rail_striped_ib_us": t_rail_ib_us,
            "single_leader_ib_us": t_leader_ib_us,
            "serialization_factor": t_leader_ib_us / t_rail_ib_us,
            "leader_slowdown_vs_flat": leader_slowdown_vs_flat,
        },
        "G4_naive_twohop_regression": {
            "ep_size": 256,
            "flat_total_us": res_256["flat_total_us"],
            "naive_twohop_total_us": res_256["naive_twohop_total_us"],
            "hierep_total_us": res_256["hierep_total_us"],
            "naive_overhead_vs_flat_pct": 100.0 * (res_256["naive_twohop_total_us"] / res_256["flat_total_us"] - 1.0),
        },
    }


if __name__ == "__main__":
    rows = run_ep_sweep()
    print(f"{'EP':>5} {'Nodes':>5} {'Flat-IB(MB)':>11} {'Hier-IB(MB)':>11} {'IB-Red':>7} {'Flat(us)':>10} {'Naive2H(us)':>11} {'HierEP(us)':>10} {'vsFlat':>7} {'vsNaive':>8}")
    for r in rows:
        print(
            f"{r['ep_size']:5d} {r['num_nodes']:5d} {r['flat_ib_mb']:11.1f} {r['hierep_ib_mb']:11.1f} "
            f"{r['ib_traffic_reduction']:6.2f}x {r['flat_total_us']:10.1f} {r['naive_twohop_total_us']:11.1f} "
            f"{r['hierep_total_us']:10.1f} {r['speedup_vs_flat']:6.2f}x {r['speedup_vs_naive']:7.2f}x"
        )
