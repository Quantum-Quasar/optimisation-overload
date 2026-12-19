"""DeepEP Hierarchical Node-Deduplicated All-to-All MoE Dispatch & Combine Simulator.

Extracts and quantitatively evaluates the two-level scale-out (RDMA/IB) + scale-up (NVLink)
algorithmic optimization from `deepseek-ai/DeepEP` (`hybrid_dispatch.cuh`, `hybrid_combine.cuh`):
  1. Naive Flat All-to-All: sends each token separately over IB to every remote expert GPU,
     and returns every expert output separately over IB.
  2. DeepEP Two-Level Node-Deduplicated RDMA+NVLink:
     - Dispatch: deduplicates destination nodes per token, sending at most 1 copy per remote
       node over slow IB/RDMA (`ncclTeamTagRail`), then fans out locally to target GPUs over
       fast NVLink (`ncclTeamTagLsa`).
     - Combine: pre-reduces weighted expert outputs locally per node over NVLink before
       returning 1 partial sum per remote node over IB/RDMA.

Runs deterministically (fixed NumPy RNG seed) on an 8-node x 8-GPU (64-GPU) cluster with
256 experts (4 experts/GPU) and top-k = 8 routing across multiple routing distributions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class ClusterConfig:
    num_nodes: int = 8
    gpus_per_node: int = 8
    experts_per_gpu: int = 4
    top_k: int = 8
    hidden_dim: int = 7168
    dispatch_bytes_per_elem: int = 2   # BF16 (set 1 for FP8 dispatch)
    combine_bytes_per_elem: int = 2    # BF16 combine
    ib_bw_gbps: float = 50.0           # 400 Gbps NDR IB per GPU (50 GB/s)
    nvlink_bw_gbps: float = 450.0      # Hopper NVLink 4.0 unidirectional per GPU (450 GB/s)
    ib_fixed_us: float = 6.0           # RDMA round-trip / QP setup fixed latency
    nvlink_fixed_us: float = 1.2       # Intra-node NVLink TMA + barrier fixed latency
    overlap_efficiency: float = 0.0    # 0.0 = conservative non-overlapped upper bound

    @property
    def total_gpus(self) -> int:
        return self.num_nodes * self.gpus_per_node

    @property
    def total_experts(self) -> int:
        return self.total_gpus * self.experts_per_gpu

    @property
    def experts_per_node(self) -> int:
        return self.gpus_per_node * self.experts_per_gpu

    @property
    def dispatch_token_bytes(self) -> int:
        return self.hidden_dim * self.dispatch_bytes_per_elem

    @property
    def combine_token_bytes(self) -> int:
        return self.hidden_dim * self.combine_bytes_per_elem


@dataclass
class RoutingWorkload:
    name: str
    src_ranks: np.ndarray        # shape (T,), int in [0, total_gpus)
    expert_ids: np.ndarray       # shape (T, k), int in [0, total_experts)
    gate_weights: np.ndarray     # shape (T, k), float64 summing to 1 per token


@dataclass
class CommMetrics:
    regime: str
    num_tokens: int
    top_k: int
    # Exact inter-node message counts (excluding local-node transfers)
    flat_ib_dispatch_msgs: int
    dedup_ib_dispatch_msgs: int
    flat_ib_combine_msgs: int
    dedup_ib_combine_msgs: int
    # Intra-node NVLink fan-out / pre-reduce message counts
    dedup_nvlink_dispatch_msgs: int
    dedup_nvlink_combine_msgs: int
    # Ratios & traffic
    avg_flat_remote_sends_per_tok: float
    avg_dedup_remote_sends_per_tok: float
    ib_dispatch_reduction_x: float
    ib_total_reduction_x: float
    flat_ib_mb_per_gpu: float
    dedup_ib_mb_per_gpu: float
    # End-to-end communication latency (microseconds, dispatch + combine)
    flat_latency_us: float
    dedup_latency_us: float
    latency_speedup_x: float
    # Graveyard ablations
    broadcast_ib_dispatch_msgs: int
    broadcast_vs_dedup_inflation_x: float
    dispatch_only_dedup_total_reduction_x: float


def generate_routing_workload(
    cfg: ClusterConfig,
    num_tokens: int,
    regime: str,
    seed: int = 42,
) -> RoutingWorkload:
    """Generate deterministic MoE routing assignments for a given cluster regime."""
    rng = np.random.default_rng(seed)
    T = num_tokens
    k = cfg.top_k
    E = cfg.total_experts
    N = cfg.num_nodes
    epn = cfg.experts_per_node

    # Distribute tokens evenly across all GPUs
    src_ranks = np.arange(T, dtype=np.int64) % cfg.total_gpus
    expert_ids = np.zeros((T, k), dtype=np.int64)

    if regime == "uniform":
        for t in range(T):
            expert_ids[t] = rng.choice(E, size=k, replace=False)

    elif regime.startswith("node_limited_M"):
        M = int(regime.split("M")[1])
        assert 1 <= M <= N
        assert k <= M * epn
        for t in range(T):
            chosen_nodes = rng.choice(N, size=M, replace=False)
            pool = np.concatenate([
                np.arange(n * epn, (n + 1) * epn, dtype=np.int64)
                for n in chosen_nodes
            ])
            expert_ids[t] = rng.choice(pool, size=k, replace=False)

    elif regime == "zipf_clustered":
        # Domain-clustered experts: each token picks a primary domain (node) with
        # Zipfian node-affinity weights, causing heavy intra-node expert co-activation.
        ranks_1_to_N = np.arange(1, N + 1, dtype=np.float64)
        base_probs = 1.0 / (ranks_1_to_N ** 1.5)
        base_probs /= base_probs.sum()
        for t in range(T):
            # Shift Zipf peak per token's domain cluster so cluster load stays balanced
            shift = int(rng.integers(0, N))
            node_probs = np.roll(base_probs, shift)
            # Sample experts without replacement using node-clustered probabilities
            expert_probs = np.repeat(node_probs / epn, epn)
            expert_probs /= expert_probs.sum()
            expert_ids[t] = rng.choice(E, size=k, replace=False, p=expert_probs)
    else:
        raise ValueError(f"Unknown routing regime: {regime}")

    raw_w = rng.uniform(0.1, 1.0, size=(T, k))
    gate_weights = raw_w / raw_w.sum(axis=1, keepdims=True)
    return RoutingWorkload(
        name=regime,
        src_ranks=src_ranks,
        expert_ids=expert_ids,
        gate_weights=gate_weights,
    )


def _deterministic_expert_transform(x: np.ndarray, expert_id: int) -> np.ndarray:
    """Deterministic nonlinear expert FFN surrogate for exact parity verification."""
    # Exact FP64 deterministic per-expert scale + shift + quadratic mixing
    scale = 1.0 + 0.013 * ((expert_id % 17) - 8)
    bias = 0.007 * ((expert_id % 11) - 5)
    shifted = np.roll(x, expert_id % x.shape[-1], axis=-1)
    return scale * x + 0.25 * shifted + bias


def flat_alltoall_dispatch_combine(
    tokens: np.ndarray,
    workload: RoutingWorkload,
    cfg: ClusterConfig,
) -> Tuple[np.ndarray, Dict[Tuple[int, int], np.ndarray]]:
    """Naive Flat All-to-All MoE Dispatch + Combine (baseline)."""
    T, d = tokens.shape
    delivered: Dict[Tuple[int, int], np.ndarray] = {}
    outputs = np.zeros((T, d), dtype=np.float64)

    for t in range(T):
        acc = np.zeros(d, dtype=np.float64)
        for j in range(cfg.top_k):
            e = int(workload.expert_ids[t, j])
            w = float(workload.gate_weights[t, j])
            # Flat dispatch sends an independent copy directly to destination GPU
            x_recv = tokens[t].copy()
            delivered[(t, e)] = x_recv
            y_e = _deterministic_expert_transform(x_recv, e)
            # Flat combine sends every weighted expert output separately back to src GPU
            acc += w * y_e
        outputs[t] = acc

    return outputs, delivered


def deepep_hierarchical_dispatch_combine(
    tokens: np.ndarray,
    workload: RoutingWorkload,
    cfg: ClusterConfig,
) -> Tuple[np.ndarray, Dict[Tuple[int, int], np.ndarray]]:
    """DeepEP Two-Level Node-Deduplicated RDMA + NVLink Dispatch & Combine."""
    T, d = tokens.shape
    epn = cfg.experts_per_node
    delivered: Dict[Tuple[int, int], np.ndarray] = {}
    outputs = np.zeros((T, d), dtype=np.float64)

    for t in range(T):
        # Group routed (expert, weight) pairs by destination node
        node_groups: Dict[int, List[Tuple[int, float]]] = {}
        for j in range(cfg.top_k):
            e = int(workload.expert_ids[t, j])
            w = float(workload.gate_weights[t, j])
            dst_node = e // epn
            node_groups.setdefault(dst_node, []).append((e, w))

        # Phase 1 & 2: Send token ONCE per unique destination node over RDMA rail,
        # then fan out locally over NVLink to target GPUs on that node.
        # Phase 3 & 4: Compute expert outputs and pre-reduce locally over NVLink per node.
        node_partials: List[np.ndarray] = []
        for dst_node, expert_list in node_groups.items():
            # Single RDMA copy received at rail peer on dst_node
            rail_token_copy = tokens[t].copy()
            node_partial = np.zeros(d, dtype=np.float64)
            for e, w in expert_list:
                # Intra-node NVLink fan-out copy to target GPU holding expert e
                x_local = rail_token_copy.copy()
                delivered[(t, e)] = x_local
                y_e = _deterministic_expert_transform(x_local, e)
                # Intra-node NVLink pre-reduction
                node_partial += w * y_e
            node_partials.append(node_partial)

        # Phase 5: Inter-node RDMA return of ONE partial sum per unique node
        acc = np.zeros(d, dtype=np.float64)
        for p in node_partials:
            acc += p
        outputs[t] = acc

    return outputs, delivered


def verify_exact_parity(
    cfg: ClusterConfig,
    num_tokens: int = 128,
    sim_dim: int = 32,
    regime: str = "node_limited_M4",
    seed: int = 42,
) -> Tuple[float, bool]:
    """Verify exact token-to-expert delivery parity and FP64 combine parity."""
    rng = np.random.default_rng(seed + 100)
    tokens = rng.standard_normal((num_tokens, sim_dim)).astype(np.float64)
    workload = generate_routing_workload(cfg, num_tokens, regime, seed=seed)

    flat_out, flat_deliv = flat_alltoall_dispatch_combine(tokens, workload, cfg)
    deep_out, deep_deliv = deepep_hierarchical_dispatch_combine(tokens, workload, cfg)

    delivery_exact = (flat_deliv.keys() == deep_deliv.keys()) and all(
        np.array_equal(flat_deliv[key], deep_deliv[key]) for key in flat_deliv
    )
    max_abs_diff = float(np.max(np.abs(flat_out - deep_out)))
    return max_abs_diff, delivery_exact


def evaluate_communication(
    cfg: ClusterConfig,
    workload: RoutingWorkload,
) -> CommMetrics:
    """Measure exact IB/NVLink message counts, traffic volumes, and latencies."""
    T = workload.expert_ids.shape[0]
    epn = cfg.experts_per_node
    epg = cfg.experts_per_gpu

    src_nodes = workload.src_ranks // cfg.gpus_per_node      # (T,)
    dst_gpus = workload.expert_ids // epg                    # (T, k)
    dst_nodes = workload.expert_ids // epn                   # (T, k)

    flat_ib_dispatch = 0
    dedup_ib_dispatch = 0
    dedup_nvlink_dispatch = 0
    dedup_nvlink_combine = 0

    for t in range(T):
        sn = int(src_nodes[t])
        sr = int(workload.src_ranks[t])
        sr_local = sr % cfg.gpus_per_node

        # Flat All-to-All: deduplicates at most per exact GPU (or sends per expert slot);
        # in standard flat GPU-to-GPU All-to-All, each distinct remote GPU receives 1 copy.
        # Even giving flat All-to-All per-GPU dedup, multiple GPUs on the same remote node
        # still require separate IB transfers!
        unique_dst_gpus = np.unique(dst_gpus[t])
        unique_dst_nodes = np.unique(dst_nodes[t])

        for g in unique_dst_gpus:
            gn = int(g) // cfg.gpus_per_node
            if gn != sn:
                flat_ib_dispatch += 1
            # NVLink fan-out inside destination node: rail peer (local rank == sr_local)
            # forwards to each destination GPU on gn whose local rank != sr_local
            if (int(g) % cfg.gpus_per_node) != sr_local:
                dedup_nvlink_dispatch += 1
                dedup_nvlink_combine += 1

        for dn in unique_dst_nodes:
            if int(dn) != sn:
                dedup_ib_dispatch += 1

    # Symmetric combine:
    # - Flat returns 1 vector per unique remote GPU (or per remote expert) over IB.
    # - DeepEP pre-reduces locally on each remote node and returns 1 partial per unique remote node.
    flat_ib_combine = flat_ib_dispatch
    dedup_ib_combine = dedup_ib_dispatch

    # Graveyard 2: Unconditional all-node broadcast sends every token to all (N - 1) remote nodes
    broadcast_ib_dispatch = T * (cfg.num_nodes - 1)
    broadcast_inflation = broadcast_ib_dispatch / max(dedup_ib_dispatch, 1)

    # Graveyard 3: Dispatch-only dedup (no intra-node combine pre-reduction)
    disp_only_total_ib = dedup_ib_dispatch + flat_ib_combine
    flat_total_ib = flat_ib_dispatch + flat_ib_combine
    dedup_total_ib = dedup_ib_dispatch + dedup_ib_combine
    disp_only_reduction = flat_total_ib / max(disp_only_total_ib, 1)

    # Per-GPU traffic (MB) averaged across all GPUs in the cluster
    flat_ib_bytes_per_gpu = (
        flat_ib_dispatch * cfg.dispatch_token_bytes
        + flat_ib_combine * cfg.combine_token_bytes
    ) / cfg.total_gpus
    dedup_ib_bytes_per_gpu = (
        dedup_ib_dispatch * cfg.dispatch_token_bytes
        + dedup_ib_combine * cfg.combine_token_bytes
    ) / cfg.total_gpus

    dedup_nvlink_bytes_per_gpu = (
        dedup_nvlink_dispatch * cfg.dispatch_token_bytes
        + dedup_nvlink_combine * cfg.combine_token_bytes
    ) / cfg.total_gpus

    # Latency model (microseconds):
    # bytes / (GB/s * 1e9) * 1e6 = bytes / (GB/s * 1e3)
    flat_ib_time_us = flat_ib_bytes_per_gpu / (cfg.ib_bw_gbps * 1e3)
    flat_latency_us = 2.0 * cfg.ib_fixed_us + flat_ib_time_us

    dedup_ib_time_us = dedup_ib_bytes_per_gpu / (cfg.ib_bw_gbps * 1e3)
    dedup_nvlink_time_us = dedup_nvlink_bytes_per_gpu / (cfg.nvlink_bw_gbps * 1e3)
    # Conservative non-overlapped (overlap_efficiency=0) or pipelined overlap
    ov = cfg.overlap_efficiency
    dedup_transfer_us = (
        max(dedup_ib_time_us, dedup_nvlink_time_us) * ov
        + (dedup_ib_time_us + dedup_nvlink_time_us) * (1.0 - ov)
    )
    dedup_latency_us = 2.0 * (cfg.ib_fixed_us + cfg.nvlink_fixed_us) + dedup_transfer_us

    return CommMetrics(
        regime=workload.name,
        num_tokens=T,
        top_k=cfg.top_k,
        flat_ib_dispatch_msgs=flat_ib_dispatch,
        dedup_ib_dispatch_msgs=dedup_ib_dispatch,
        flat_ib_combine_msgs=flat_ib_combine,
        dedup_ib_combine_msgs=dedup_ib_combine,
        dedup_nvlink_dispatch_msgs=dedup_nvlink_dispatch,
        dedup_nvlink_combine_msgs=dedup_nvlink_combine,
        avg_flat_remote_sends_per_tok=flat_ib_dispatch / T,
        avg_dedup_remote_sends_per_tok=dedup_ib_dispatch / T,
        ib_dispatch_reduction_x=flat_ib_dispatch / max(dedup_ib_dispatch, 1),
        ib_total_reduction_x=flat_total_ib / max(dedup_total_ib, 1),
        flat_ib_mb_per_gpu=flat_ib_bytes_per_gpu / 1e6,
        dedup_ib_mb_per_gpu=dedup_ib_bytes_per_gpu / 1e6,
        flat_latency_us=flat_latency_us,
        dedup_latency_us=dedup_latency_us,
        latency_speedup_x=flat_latency_us / max(dedup_latency_us, 1e-9),
        broadcast_ib_dispatch_msgs=broadcast_ib_dispatch,
        broadcast_vs_dedup_inflation_x=broadcast_inflation,
        dispatch_only_dedup_total_reduction_x=disp_only_reduction,
    )


def run_full_benchmark(
    num_tokens_per_gpu: int = 256,
    seed: int = 42,
) -> Dict[str, object]:
    """Run parity check and full 8-node x 8-GPU benchmark sweep across routing regimes."""
    cfg = ClusterConfig()
    total_tokens = num_tokens_per_gpu * cfg.total_gpus  # 256 * 64 = 16,384 tokens

    max_diff, delivery_exact = verify_exact_parity(cfg, num_tokens=128, sim_dim=32, seed=seed)

    regimes = [
        "uniform",
        "node_limited_M4",
        "zipf_clustered",
        "node_limited_M3",
        "node_limited_M2",
    ]
    results: List[CommMetrics] = []
    for idx, reg in enumerate(regimes):
        wl = generate_routing_workload(cfg, total_tokens, reg, seed=seed + idx)
        results.append(evaluate_communication(cfg, wl))

    # Graveyard 4: PCIe-only node ablation (intra-node BW = 32 GB/s < IB BW = 50 GB/s)
    pcie_cfg = ClusterConfig(nvlink_bw_gbps=32.0, ib_bw_gbps=50.0)
    wl_m4 = generate_routing_workload(pcie_cfg, total_tokens, "node_limited_M4", seed=seed + 1)
    pcie_ablation = evaluate_communication(pcie_cfg, wl_m4)

    return {
        "config": cfg,
        "max_abs_diff": max_diff,
        "delivery_exact": delivery_exact,
        "results": results,
        "pcie_ablation": pcie_ablation,
    }


def main() -> None:
    bench = run_full_benchmark()
    cfg: ClusterConfig = bench["config"]  # type: ignore[assignment]
    print(
        f"DeepEP Hierarchical Node-Deduplicated All-to-All Benchmark "
        f"({cfg.num_nodes} nodes x {cfg.gpus_per_node} GPUs = {cfg.total_gpus} GPUs, "
        f"E={cfg.total_experts}, k={cfg.top_k}, H={cfg.hidden_dim}, BF16)"
    )
    print(
        f"Exact Parity Check: delivery_exact={bench['delivery_exact']}, "
        f"max_abs_diff={bench['max_abs_diff']:.3e}"
    )
    print()
    header = (
        f"{'Regime':<18} {'Flat IB/tok':>11} {'Dedup IB/tok':>12} "
        f"{'IB Reduc':>9} {'Flat us':>9} {'Dedup us':>9} {'Speedup':>8} "
        f"{'Bcast Infl':>10} {'DispOnly':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in bench["results"]:  # type: ignore[attr-defined]
        print(
            f"{r.regime:<18} {r.avg_flat_remote_sends_per_tok:11.3f} "
            f"{r.avg_dedup_remote_sends_per_tok:12.3f} "
            f"{r.ib_total_reduction_x:8.2f}x {r.flat_latency_us:9.1f} "
            f"{r.dedup_latency_us:9.1f} {r.latency_speedup_x:7.2f}x "
            f"{r.broadcast_vs_dedup_inflation_x:9.2f}x "
            f"{r.dispatch_only_dedup_total_reduction_x:8.2f}x"
        )
    pcie: CommMetrics = bench["pcie_ablation"]  # type: ignore[assignment]
    print()
    print(
        f"PCIe-only Ablation (M=4, intra-node 32 GB/s vs IB 50 GB/s): "
        f"flat={pcie.flat_latency_us:.1f} us, dedup={pcie.dedup_latency_us:.1f} us, "
        f"speedup={pcie.latency_speedup_x:.2f}x (<1.0x regression!)"
    )


if __name__ == "__main__":
    main()
