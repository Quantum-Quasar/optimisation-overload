"""Two-tier NVLink intra-node combine + InfiniBand inter-node deduplicated All-to-All simulator.

Compares two novel hierarchical All-to-All algorithms against three falsified dead ends:
  - Alg 1: Hierarchical-2Tier-Dedup-A2A (IB dedup dispatch + NVLink fanout/combine + IB 1-copy return)
  - Alg 2: Node-Affinity-Aware-2Tier-A2A (top-M node-limited routing + 2-tier dedup, guaranteed <=M IB copies)
  - Dead End D1: Flat-Pairwise-IB-AllToAll (sends k separate IB copies; up to 8x excess IB traffic)
  - Dead End D2: Uncombined-Return-AllToAll (dedup dispatch only; uncombined return loses half the savings)
  - Dead End D3: AllGather-AllNodes-Broadcast (broadcasts every token to all N_nodes-1 remote nodes)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class ClusterConfig:
    name: str
    num_nodes: int
    gpus_per_node: int
    experts_per_gpu: int
    top_k: int
    num_tokens_per_gpu: int
    d_model: int
    node_locality_prob: float  # Probability a token's experts cluster onto <=2 nodes
    max_affinity_nodes: int    # Node-group limit M for Alg 2
    ib_bw_gb_s: float = 50.0   # 400 Gb/s NDR InfiniBand per GPU
    nvlink_bw_gb_s: float = 900.0  # NVLink 4.0 bidirectional per GPU


@dataclass(frozen=True)
class CommResult:
    method: str
    ib_dispatch_mb: float
    ib_combine_mb: float
    ib_total_mb: float
    nvlink_total_mb: float
    comm_latency_ms: float
    ib_reduction_vs_d1: float


def verify_exact_2tier_combine_parity(seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 dispatch/combine parity of 2-tier NVLink local combine vs flat pairwise A2A."""
    rng = np.random.default_rng(seed)
    num_nodes, gpus_per_node = 4, 8
    num_experts = num_nodes * gpus_per_node
    top_k = 8
    t_count, d_model, d_ff = 32, 24, 32

    x = rng.normal(0.0, 1.0, size=(t_count, d_model))
    w1 = rng.normal(0.0, 0.2, size=(num_experts, d_model, d_ff))
    w2 = rng.normal(0.0, 0.2, size=(num_experts, d_ff, d_model))

    # Build clustered top-8 routing (hitting 1-2 nodes per token)
    indices = np.empty((t_count, top_k), dtype=np.int64)
    weights = np.empty((t_count, top_k), dtype=np.float64)
    for t in range(t_count):
        target_node = int(rng.integers(0, num_nodes))
        # All 8 experts on target_node -> exact 8x IB dedup case
        indices[t] = np.arange(target_node * gpus_per_node, (target_node + 1) * gpus_per_node)
        rw = rng.uniform(0.2, 1.0, size=top_k)
        weights[t] = rw / rw.sum()

    # Exact flat pairwise reference
    ref = np.zeros((t_count, d_model), dtype=np.float64)
    flat_ib_msgs = 0
    for t in range(t_count):
        src_node = t % num_nodes
        for j in range(top_k):
            e = int(indices[t, j])
            dst_node = e // gpus_per_node
            if dst_node != src_node:
                flat_ib_msgs += 2  # dispatch + combine
            ref[t] += weights[t, j] * (np.maximum(0.0, x[t] @ w1[e]) @ w2[e])

    # 2-tier hierarchical dedup dispatch + local NVLink weighted combine + 1-copy IB return
    out_2tier = np.zeros((t_count, d_model), dtype=np.float64)
    hier_ib_msgs = 0
    for t in range(t_count):
        src_node = t % num_nodes
        # Group selected experts by destination node
        by_node: Dict[int, List[Tuple[int, float]]] = {}
        for j in range(top_k):
            e = int(indices[t, j])
            dst_node = e // gpus_per_node
            by_node.setdefault(dst_node, []).append((e, float(weights[t, j])))
        for dst_node, pairs in by_node.items():
            if dst_node != src_node:
                hier_ib_msgs += 1  # 1 deduplicated token sent over IB
            # Local NVLink fanout + expert compute + local NVLink weighted reduction
            node_partial = np.zeros(d_model, dtype=np.float64)
            for e, g in pairs:
                node_partial += g * (np.maximum(0.0, x[t] @ w1[e]) @ w2[e])
            if dst_node != src_node:
                hier_ib_msgs += 1  # 1 combined vector returned over IB
            out_2tier[t] += node_partial

    return {
        "max_err": float(np.max(np.abs(out_2tier - ref))),
        "flat_ib_msgs": float(flat_ib_msgs),
        "hier_ib_msgs": float(hier_ib_msgs),
        "exact_ib_reduction": float(flat_ib_msgs / max(1, hier_ib_msgs)),
    }


def _sample_node_assignments(
    cfg: ClusterConfig,
    enforce_affinity_limit: bool,
    seed: int,
) -> Tuple[int, int]:
    """Return (total_remote_expert_copies, total_remote_unique_node_copies) for src_node=0."""
    rng = np.random.default_rng(seed)
    remote_expert_copies = 0
    remote_unique_nodes = 0
    num_experts = cfg.num_nodes * cfg.gpus_per_node * cfg.experts_per_gpu
    experts_per_node = cfg.gpus_per_node * cfg.experts_per_gpu

    for _ in range(cfg.num_tokens_per_gpu):
        if enforce_affinity_limit:
            # Node-affinity limited routing: pick top-M nodes, then top-k experts inside those M nodes
            m_nodes = min(cfg.max_affinity_nodes, cfg.num_nodes)
            chosen_nodes = rng.choice(cfg.num_nodes, size=m_nodes, replace=False)
            pool = np.concatenate([
                np.arange(n * experts_per_node, (n + 1) * experts_per_node) for n in chosen_nodes
            ])
            chosen_experts = rng.choice(pool, size=cfg.top_k, replace=False)
        elif rng.random() < cfg.node_locality_prob:
            # Naturally clustered token routing (all top-k on 1-2 nodes)
            m_nodes = 1 if rng.random() < 0.70 else min(2, cfg.num_nodes)
            chosen_nodes = rng.choice(cfg.num_nodes, size=m_nodes, replace=False)
            pool = np.concatenate([
                np.arange(n * experts_per_node, (n + 1) * experts_per_node) for n in chosen_nodes
            ])
            chosen_experts = rng.choice(pool, size=cfg.top_k, replace=False)
        else:
            chosen_experts = rng.choice(num_experts, size=cfg.top_k, replace=False)

        dst_nodes = chosen_experts // experts_per_node
        remote_mask = dst_nodes != 0
        remote_expert_copies += int(np.sum(remote_mask))
        remote_unique_nodes += int(len(set(int(n) for n in dst_nodes[remote_mask])))

    return remote_expert_copies, remote_unique_nodes


def evaluate_cluster(cfg: ClusterConfig, seed: int = 42) -> Dict[str, CommResult]:
    token_mb = (cfg.d_model * 2.0) / 1e6  # BF16 hidden state in MB
    rem_exp_nat, rem_nodes_nat = _sample_node_assignments(cfg, enforce_affinity_limit=False, seed=seed)
    rem_exp_aff, rem_nodes_aff = _sample_node_assignments(cfg, enforce_affinity_limit=True, seed=seed + 100)

    def _latency_ms(ib_mb: float, nvlink_mb: float) -> float:
        t_ib = (ib_mb / (cfg.ib_bw_gb_s * 1e3)) * 1e3
        t_nv = (nvlink_mb / (cfg.nvlink_bw_gb_s * 1e3)) * 1e3
        # IB and NVLink pipelines overlap partially; IB is dominant bottleneck
        return max(t_ib, t_nv) + 0.15 * min(t_ib, t_nv) + 0.04

    # Dead End D1: Flat Pairwise IB All-to-All (sends & returns every remote expert copy separately)
    d1_disp = rem_exp_nat * token_mb
    d1_comb = rem_exp_nat * token_mb
    d1_ib = d1_disp + d1_comb
    d1_nv = (cfg.num_tokens_per_gpu * cfg.top_k - rem_exp_nat) * 2.0 * token_mb
    d1 = CommResult("Flat-Pairwise-IB-AllToAll", d1_disp, d1_comb, d1_ib, d1_nv, _latency_ms(d1_ib, d1_nv), 1.0)

    # Alg 1: Hierarchical 2-Tier Dedup A2A (IB dedup dispatch + NVLink fanout/combine + IB 1-copy return)
    a1_disp = rem_nodes_nat * token_mb
    a1_comb = rem_nodes_nat * token_mb
    a1_ib = a1_disp + a1_comb
    a1_nv = cfg.num_tokens_per_gpu * cfg.top_k * 2.0 * token_mb
    alg1 = CommResult(
        "Hierarchical-2Tier-Dedup-A2A",
        a1_disp, a1_comb, a1_ib, a1_nv, _latency_ms(a1_ib, a1_nv),
        d1_ib / max(1e-9, a1_ib),
    )

    # Alg 2: Node-Affinity-Aware 2-Tier A2A (bounds remote unique nodes <= M)
    a2_disp = rem_nodes_aff * token_mb
    a2_comb = rem_nodes_aff * token_mb
    a2_ib = a2_disp + a2_comb
    a2_nv = cfg.num_tokens_per_gpu * cfg.top_k * 2.0 * token_mb
    alg2 = CommResult(
        f"Node-Affinity-2Tier-A2A(M={cfg.max_affinity_nodes})",
        a2_disp, a2_comb, a2_ib, a2_nv, _latency_ms(a2_ib, a2_nv),
        d1_ib / max(1e-9, a2_ib),
    )

    # Dead End D2: Uncombined Return A2A (dedup dispatch over IB, but uncombined expert return over IB)
    d2_disp = rem_nodes_nat * token_mb
    d2_comb = rem_exp_nat * token_mb
    d2_ib = d2_disp + d2_comb
    d2_nv = cfg.num_tokens_per_gpu * cfg.top_k * token_mb
    d2 = CommResult(
        "Uncombined-Return-AllToAll",
        d2_disp, d2_comb, d2_ib, d2_nv, _latency_ms(d2_ib, d2_nv),
        d1_ib / max(1e-9, d2_ib),
    )

    # Dead End D3: AllGather Broadcast to all N_nodes - 1 remote nodes
    d3_disp = cfg.num_tokens_per_gpu * (cfg.num_nodes - 1) * token_mb
    d3_comb = d3_disp
    d3_ib = d3_disp + d3_comb
    d3_nv = cfg.num_tokens_per_gpu * cfg.top_k * 2.0 * token_mb
    d3 = CommResult(
        "AllGather-AllNodes-Broadcast",
        d3_disp, d3_comb, d3_ib, d3_nv, _latency_ms(d3_ib, d3_nv),
        d1_ib / max(1e-9, d3_ib),
    )

    return {"alg1": alg1, "alg2": alg2, "d1": d1, "d2": d2, "d3": d3}


def run_all_benchmarks() -> List[Dict[str, object]]:
    clusters = [
        ClusterConfig("4Node-32GPU-ClusteredK8", num_nodes=4, gpus_per_node=8, experts_per_gpu=2, top_k=8, num_tokens_per_gpu=2048, d_model=5120, node_locality_prob=0.90, max_affinity_nodes=1),
        ClusterConfig("8Node-64GPU-DeepSeekK8", num_nodes=8, gpus_per_node=8, experts_per_gpu=4, top_k=8, num_tokens_per_gpu=2048, d_model=5120, node_locality_prob=0.80, max_affinity_nodes=2),
        ClusterConfig("16Node-128GPU-UniformMix", num_nodes=16, gpus_per_node=8, experts_per_gpu=2, top_k=8, num_tokens_per_gpu=2048, d_model=5120, node_locality_prob=0.50, max_affinity_nodes=2),
        ClusterConfig("8Node-64GPU-HighSkewK8", num_nodes=8, gpus_per_node=8, experts_per_gpu=4, top_k=8, num_tokens_per_gpu=4096, d_model=4096, node_locality_prob=0.85, max_affinity_nodes=1),
    ]
    rows = []
    for i, c in enumerate(clusters):
        res = evaluate_cluster(c, seed=42 + i)
        rows.append({"workload": c.name, **res})
    return rows
