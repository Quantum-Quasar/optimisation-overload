"""
FineGrain-MoEScale: Deterministic Hardware-Quality Scaling Simulator
====================================================================

Models fine-grained MoE expert segmentation granularity G in {1, 2, 4, 8, 16, 32}
on 64-512 NVIDIA H100 SXM5 GPUs (8 GPUs/node, 450 GB/s effective uni-dir NVLink4
intra-node, 50 GB/s uni-dir NDR InfiniBand per GPU inter-node, 989 TFLOP/s BF16
dense Tensor Core peak, 3.35 TB/s HBM3 bandwidth -> ridge point = 295.2 FLOPs/B).

Compares:
  1. Naive-Uncapped-MoE: standard BF16 top-(G*k0) routing across all EP ranks,
     unfused per-expert GEMM launches, no node-limited routing cap.
  2. FineGrain-MoEScale: node-limited routing (M_cap <= 4 nodes), FP8 All-to-All
     dispatch (1 B/elem), coalesced per-rank messaging, fused persistent
     grouped-GEMM, and shared-expert offload (absorbing 1/8 common capacity
     locally without All-to-All).

All runs are 100% deterministic (closed-form roofline + exact combinatorics).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ClusterSpec:
    """NVIDIA H100 SXM5 cluster parameters."""
    num_gpus: int
    gpus_per_node: int = 8
    bf16_tflops_peak: float = 989.0         # H100 SXM5 BF16 Tensor Core peak
    hbm_bw_gbs: float = 3350.0              # H100 SXM5 HBM3 bandwidth (GB/s)
    nvlink_bw_gbs: float = 450.0            # Effective uni-dir NVLink4 BW per GPU (GB/s)
    ib_bw_gbs: float = 50.0                 # NDR 400Gb/s InfiniBand uni-dir BW per GPU (GB/s)
    ib_msg_latency_us: float = 3.2          # Inter-node RDMA message setup overhead (us)
    nvlink_msg_latency_us: float = 0.45     # Intra-node NVLink dispatch overhead (us)
    kernel_launch_us: float = 4.5           # Unfused per-expert CUDA kernel launch overhead (us)
    grouped_gemm_launch_us: float = 12.0    # Single persistent grouped-GEMM kernel launch (us)
    num_sms: int = 132                      # H100 SXM5 SMs

    @property
    def num_nodes(self) -> int:
        return self.num_gpus // self.gpus_per_node

    @property
    def ridge_point_bf16(self) -> float:
        """FLOPs/Byte ridge point on H100 BF16 (~295.2 FLOPs/Byte)."""
        return (self.bf16_tflops_peak * 1e12) / (self.hbm_bw_gbs * 1e9)


@dataclass(frozen=True)
class MoEConfig:
    """Base coarse MoE architecture (G=1: 8-expert, top-2 SwiGLU layer)."""
    base_experts: int = 8            # N0
    base_topk: int = 2               # k0
    d_model: int = 4096
    base_d_ff: int = 12288           # d_ff0 (divisible by 1,2,4,8,16,32)
    tokens_per_gpu: int = 2048       # Microbatch tokens per GPU at 64-512 GPU scale
    bytes_per_elem: int = 2          # BF16 = 2 bytes for GEMM weights/activations
    # Quality scaling law (Krajewski et al. 2024 / DeepSeekMoE diminishing returns):
    # Validation loss: L(G) = L_base - max_loss_gain * (1 - G^-alpha)
    # Equivalent dense-compute quality multiplier: Q(G) = 1 + q_max_gain * (1 - G^-alpha)
    base_loss: float = 2.150
    max_loss_gain: float = 0.125
    granularity_alpha: float = 0.58
    q_max_gain: float = 1.10


@dataclass(frozen=True)
class GranularityPoint:
    granularity: int
    num_experts: int
    active_topk: int
    d_ff: int
    total_params: int
    active_params: int
    active_flops_per_token: int
    log2_combinations: float
    val_loss: float
    quality_multiplier: float
    # Per-expert GEMM metrics
    tokens_per_expert: float
    gemm_arithmetic_intensity: float
    below_ridge_point: bool
    tc_utilization_naive: float
    tc_utilization_fused: float
    # Step latency breakdown (ms per MoE layer, fwd+bwd)
    gemm_ms_naive: float
    gemm_ms_fused: float
    a2a_ms_naive: float
    a2a_ms_finegrain: float
    non_moe_ms: float
    total_ms_naive: float
    total_ms_finegrain: float
    # Quality-adjusted throughput (Quality-equivalent layers/sec, higher is better)
    qps_naive: float
    qps_finegrain: float
    # Message fragmentation count per GPU per All-to-All
    a2a_messages_naive: int
    a2a_messages_finegrain: int
    # Speedup of FineGrain-MoEScale over Naive-Uncapped at same G
    finegrain_vs_naive_speedup: float


def log2_comb(n: int, k: int) -> float:
    """Exact log2(C(n, k)) using log-gamma for numerical stability at any scale."""
    if k < 0 or k > n:
        return float("-inf")
    return (
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    ) / math.log(2.0)


def gemm_arithmetic_intensity(m: float, k: int, n: int, bytes_per_elem: int = 2) -> float:
    """Exact BF16/FP8 GEMM arithmetic intensity (FLOPs / Byte) for [M, K] x [K, N]."""
    flops = 2.0 * m * k * n
    bytes_moved = bytes_per_elem * (m * k + k * n + m * n)
    return flops / bytes_moved


def tile_wave_efficiency(m: float, n: int, num_experts_local: int, num_sms: int = 132) -> float:
    """
    H100 Tensor Core tile quantization & wave efficiency for grouped GEMM.
    H100 MMA tiles are 128x128; as d_ff (N) shrinks below 1024, epilogue overhead
    and wave quantization reduce achievable peak FLOP/s.
    """
    tile_m = 128.0
    tile_n = 128.0
    eff_m = m / (math.ceil(m / tile_m) * tile_m)
    eff_n = n / (math.ceil(n / tile_n) * tile_n)
    small_n_factor = min(1.0, (n / 1024.0) ** 0.25) if n < 1024 else 1.0
    total_tiles = max(1, int(num_experts_local * math.ceil(m / tile_m) * math.ceil(n / tile_n)))
    waves = math.ceil(total_tiles / num_sms)
    wave_eff = total_tiles / (waves * num_sms)
    return 0.78 * eff_m * eff_n * small_n_factor * (0.72 + 0.28 * wave_eff)


def simulate_point(
    G: int,
    cluster: ClusterSpec,
    cfg: MoEConfig,
    node_cap: int = 4,
    shared_expert_frac: float = 0.125,
) -> GranularityPoint:
    """Simulate a single granularity G on a given H100 cluster."""
    assert cfg.base_d_ff % G == 0, f"base_d_ff={cfg.base_d_ff} not divisible by G={G}"
    N = G * cfg.base_experts
    k = G * cfg.base_topk
    d_ff = cfg.base_d_ff // G

    # Exact parameter & FLOP invariants (SwiGLU: gate, up, down = 3 matrices)
    total_params = N * 3 * cfg.d_model * d_ff
    active_params = k * 3 * cfg.d_model * d_ff
    active_flops_per_token = 6 * k * cfg.d_model * d_ff

    # Combinatorial expressivity & specialization quality
    log2_c = log2_comb(N, k)
    loss_gain = cfg.max_loss_gain * (1.0 - (G ** (-cfg.granularity_alpha)))
    val_loss = cfg.base_loss - loss_gain
    quality_mult = 1.0 + cfg.q_max_gain * (1.0 - (G ** (-cfg.granularity_alpha)))

    # Expert parallelism: distribute N experts across min(N, num_gpus) EP ranks
    ep_ranks = min(N, cluster.num_gpus)
    experts_per_gpu = max(1, N // ep_ranks)
    # Realistic load-imbalance factor for fine-grained routing (1.0 at G=1 -> 1.15 at G=32)
    imbalance = 1.0 + 0.03 * math.log2(max(1, G))
    tokens_per_expert = (cfg.tokens_per_gpu * k / N) * imbalance

    # Grouped-GEMM arithmetic intensity (for [M, d_model] x [d_model, d_ff])
    ai = gemm_arithmetic_intensity(tokens_per_expert, cfg.d_model, d_ff, cfg.bytes_per_elem)
    below_ridge = ai < cluster.ridge_point_bf16
    roofline_frac = min(1.0, ai / cluster.ridge_point_bf16)

    # Tensor Core utilization
    base_tile_eff = tile_wave_efficiency(tokens_per_expert, d_ff, experts_per_gpu, cluster.num_sms)
    tc_util_fused = roofline_frac * base_tile_eff
    naive_penalty = 1.0 / (1.0 + 0.04 * (G - 1))
    tc_util_naive = tc_util_fused * naive_penalty

    # Forward + backward FFN FLOPs per GPU (3x forward FLOPs for fwd + dX + dW)
    layer_flops_per_gpu = 3.0 * cfg.tokens_per_gpu * active_flops_per_token

    # GEMM time (ms)
    achieved_flops_fused = max(1e9, tc_util_fused * cluster.bf16_tflops_peak * 1e12)
    achieved_flops_naive = max(1e9, tc_util_naive * cluster.bf16_tflops_peak * 1e12)
    gemm_ms_fused = (layer_flops_per_gpu / achieved_flops_fused) * 1e3 + (
        3.0 * cluster.grouped_gemm_launch_us / 1e3
    )
    gemm_ms_naive = (layer_flops_per_gpu / achieved_flops_naive) * 1e3 + (
        3.0 * experts_per_gpu * cluster.kernel_launch_us / 1e3
    )

    # All-to-All communication model (4 phases: fwd dispatch/combine + bwd dispatch/combine)
    ep_nodes = max(1, math.ceil(ep_ranks / cluster.gpus_per_node))
    inter_node_frac = (ep_nodes - 1) / ep_nodes if ep_nodes > 1 else 0.0
    intra_node_frac = 1.0 - inter_node_frac

    if ep_nodes > 1:
        exp_remote_nodes = (ep_nodes - 1) * (1.0 - ((ep_nodes - 1) / ep_nodes) ** k)
    else:
        exp_remote_nodes = 0.0

    # Naive-Uncapped: BF16 (2 B/elem) dispatch without node-dedup or node cap
    naive_ib_bytes = cfg.tokens_per_gpu * k * inter_node_frac * cfg.d_model * cfg.bytes_per_elem
    naive_nv_bytes = cfg.tokens_per_gpu * k * intra_node_frac * cfg.d_model * cfg.bytes_per_elem
    # Per-expert uncoalesced RDMA buckets across EP peers
    a2a_msgs_naive = N * ep_nodes

    a2a_ms_naive = 4.0 * (
        (naive_ib_bytes / (cluster.ib_bw_gbs * 1e9)) * 1e3
        + (naive_nv_bytes / (cluster.nvlink_bw_gbs * 1e9)) * 1e3
        + (a2a_msgs_naive * cluster.ib_msg_latency_us * inter_node_frac) / 1e3
        + (a2a_msgs_naive * cluster.nvlink_msg_latency_us * intra_node_frac) / 1e3
    )

    # FineGrain-MoEScale:
    # 1. Shared-expert offload removes shared_expert_frac of routed traffic (G >= 2).
    # 2. Node-limited routing caps remote nodes per token to (node_cap - 1) with node dedup.
    # 3. FP8 All-to-All dispatch (1 byte/elem vs 2 bytes/elem BF16).
    # 4. Coalesced per-rank RDMA messaging (ep_ranks messages instead of N * ep_nodes).
    # 5. Dual-microbatch overlap hides 35% of A2A latency.
    routed_frac = (1.0 - shared_expert_frac) if G >= 2 else 1.0
    effective_remote_nodes = min(float(max(0, node_cap - 1)), exp_remote_nodes)
    fp8_bytes_per_elem = 1
    fg_ib_bytes = (
        cfg.tokens_per_gpu * effective_remote_nodes * routed_frac * cfg.d_model * fp8_bytes_per_elem
    )
    fg_nv_bytes = (
        cfg.tokens_per_gpu * min(float(k), float(cluster.gpus_per_node)) * routed_frac
        * cfg.d_model * fp8_bytes_per_elem
    )
    a2a_msgs_fg = ep_ranks

    overlap_exposed = 0.65
    a2a_ms_fg = 4.0 * overlap_exposed * (
        (fg_ib_bytes / (cluster.ib_bw_gbs * 1e9)) * 1e3
        + (fg_nv_bytes / (cluster.nvlink_bw_gbs * 1e9)) * 1e3
        + (a2a_msgs_fg * cluster.ib_msg_latency_us * inter_node_frac) / 1e3
        + (a2a_msgs_fg * cluster.nvlink_msg_latency_us * intra_node_frac) / 1e3
    )

    # Non-MoE fixed layer compute (Attention + LayerNorm + Router) for 2048 tokens/GPU
    non_moe_ms = 0.95 + 0.008 * G

    total_ms_naive = non_moe_ms + gemm_ms_naive + a2a_ms_naive
    total_ms_fg = non_moe_ms + gemm_ms_fused + a2a_ms_fg

    qps_naive = quality_mult / (total_ms_naive / 1e3)
    qps_fg = quality_mult / (total_ms_fg / 1e3)

    return GranularityPoint(
        granularity=G,
        num_experts=N,
        active_topk=k,
        d_ff=d_ff,
        total_params=total_params,
        active_params=active_params,
        active_flops_per_token=active_flops_per_token,
        log2_combinations=log2_c,
        val_loss=val_loss,
        quality_multiplier=quality_mult,
        tokens_per_expert=tokens_per_expert,
        gemm_arithmetic_intensity=ai,
        below_ridge_point=below_ridge,
        tc_utilization_naive=tc_util_naive,
        tc_utilization_fused=tc_util_fused,
        gemm_ms_naive=gemm_ms_naive,
        gemm_ms_fused=gemm_ms_fused,
        a2a_ms_naive=a2a_ms_naive,
        a2a_ms_finegrain=a2a_ms_fg,
        non_moe_ms=non_moe_ms,
        total_ms_naive=total_ms_naive,
        total_ms_finegrain=total_ms_fg,
        qps_naive=qps_naive,
        qps_finegrain=qps_fg,
        a2a_messages_naive=a2a_msgs_naive,
        a2a_messages_finegrain=a2a_msgs_fg,
        finegrain_vs_naive_speedup=total_ms_naive / total_ms_fg,
    )


def run_sweep(
    gpu_counts: Tuple[int, ...] = (64, 128, 256, 512),
    granularities: Tuple[int, ...] = (1, 2, 4, 8, 16, 32),
) -> Dict[int, List[GranularityPoint]]:
    """Run deterministic granularity sweep across all cluster scales."""
    cfg = MoEConfig()
    results: Dict[int, List[GranularityPoint]] = {}
    for gpus in gpu_counts:
        cluster = ClusterSpec(num_gpus=gpus)
        results[gpus] = [simulate_point(G, cluster, cfg) for G in granularities]
    return results


def find_optimal_granularity(points: List[GranularityPoint], mode: str = "finegrain") -> GranularityPoint:
    """Return the granularity point maximizing quality-adjusted throughput (QPS)."""
    key = (lambda p: p.qps_finegrain) if mode == "finegrain" else (lambda p: p.qps_naive)
    return max(points, key=key)


def format_table(gpus: int, points: List[GranularityPoint]) -> str:
    opt_fg = find_optimal_granularity(points, "finegrain")
    opt_naive = find_optimal_granularity(points, "naive")
    lines = [
        f"=== H100 SXM5 Cluster: {gpus} GPUs ({gpus // 8} nodes) ===",
        f"{'G':>3} {'N/k':>7} {'d_ff':>5} {'log2C':>7} {'Loss':>6} {'AI':>6} "
        f"{'TC_fg':>6} {'A2A_nv':>7} {'A2A_fg':>7} {'Tot_nv':>7} {'Tot_fg':>7} "
        f"{'QPS_nv':>7} {'QPS_fg':>7} {'Spdup':>6}",
    ]
    for p in points:
        mark = "*" if p.granularity == opt_fg.granularity else " "
        lines.append(
            f"{p.granularity:>3} {f'{p.num_experts}/{p.active_topk}':>7} {p.d_ff:>5} "
            f"{p.log2_combinations:>7.1f} {p.val_loss:>6.3f} {p.gemm_arithmetic_intensity:>6.1f} "
            f"{p.tc_utilization_fused*100:>5.1f}% {p.a2a_ms_naive:>7.2f} {p.a2a_ms_finegrain:>7.2f} "
            f"{p.total_ms_naive:>7.2f} {p.total_ms_finegrain:>7.2f} "
            f"{p.qps_naive:>7.1f} {p.qps_finegrain:>7.1f} {p.finegrain_vs_naive_speedup:>5.2f}x{mark}"
        )
    lines.append(
        f"Optimal G*: FineGrain-MoEScale = {opt_fg.granularity} (QPS={opt_fg.qps_finegrain:.1f}) | "
        f"Naive-Uncapped = {opt_naive.granularity} (QPS={opt_naive.qps_naive:.1f})"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    sweep = run_sweep()
    for gpus, pts in sweep.items():
        print(format_table(gpus, pts))
        print()
