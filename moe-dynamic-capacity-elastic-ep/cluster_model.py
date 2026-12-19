"""Hardware, HBM memory, communication, and latency roofline model for 64-256 GPU MoE clusters."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ClusterConfig:
    """Configuration for a 64-256 GPU H100 SXM5 MoE Expert-Parallel cluster."""

    num_gpus: int = 64
    gpus_per_node: int = 8
    num_experts: int = 256
    top_k: int = 8
    tokens_per_gpu: int = 2048
    d_model: int = 7168
    d_ff: int = 2048
    num_moe_layers: int = 58
    dtype_bytes: int = 2  # BF16 activations / FP8 weights modeled explicitly

    # H100 SXM5 hardware limits
    hbm_cap_gb: float = 80.0
    expert_hbm_gb: float = 2.8  # Full-model shard footprint of 1 logical expert (58 layers, FP8 + scales)
    hbm_headroom_gb: float = 10.0  # Available HBM headroom above base weights + primary experts + KV
    max_shadow_slots_per_gpu: int = 3  # 3 * 2.8 GB = 8.4 GB <= 10.0 GB headroom (guaranteed OOM-free)

    # Effective hardware throughput (single MoE step across all layers, scaled to ms)
    eff_tflops_per_gpu: float = 1080.0  # Effective FP8 grouped-GEMM throughput on H100 SXM5
    nvlink_bw_gbps: float = 450.0  # Unidirectional NVLink
    rdma_bw_gbps: float = 50.0  # 400 Gbps NDR InfiniBand per GPU
    bg_rdma_bw_gbps: float = 12.5  # Background RDMA budget for shadow pre-warming

    # Latency & quality penalty parameters
    prewarm_steps: int = 2  # Steps to pre-warm a shadow replica over background RDMA
    shadow_activate_ms: float = 1.2  # Metadata/router switch barrier when pre-warmed
    offline_eplb_pause_ms: float = 120.0  # Stop-the-world offline EPLB rebalance pause (weight shuffle)
    drop_quality_penalty: float = 1.00  # Surrogate quality loss weight per dropped token fraction
    dense_fallback_quality_penalty: float = 0.08  # Surrogate quality loss weight per dense-fallback fraction

    def __post_init__(self) -> None:
        if self.num_gpus <= 0 or self.num_experts % self.num_gpus != 0:
            raise ValueError("num_experts must be divisible by num_gpus")
        if self.max_shadow_slots_per_gpu * self.expert_hbm_gb > self.hbm_headroom_gb:
            raise ValueError("max_shadow_slots_per_gpu exceeds HBM headroom")

    @property
    def sync_migrate_penalty_ms(self) -> float:
        """Physical foreground RDMA transfer stall (ms) for 1 un-prewarmed expert shard."""
        return (self.expert_hbm_gb / self.rdma_bw_gbps) * 1e3

    @property
    def num_nodes(self) -> int:
        return max(1, self.num_gpus // self.gpus_per_node)

    @property
    def primary_experts_per_gpu(self) -> int:
        return self.num_experts // self.num_gpus

    @property
    def base_plus_primary_hbm_gb(self) -> float:
        return self.hbm_cap_gb - self.hbm_headroom_gb

    @property
    def total_token_assignments(self) -> int:
        return self.num_gpus * self.tokens_per_gpu * self.top_k

    @property
    def mean_tokens_per_expert(self) -> float:
        return self.total_token_assignments / self.num_experts

    @property
    def mean_tokens_per_gpu(self) -> float:
        return self.total_token_assignments / self.num_gpus

    @property
    def inter_node_fraction(self) -> float:
        """Fraction of All-to-All traffic crossing inter-node RDMA links."""
        if self.num_nodes <= 1:
            return 0.0
        return (self.num_nodes - 1) / self.num_nodes


def expert_ffn_compute_ms(routed_tokens_on_gpu: float, cfg: ClusterConfig) -> float:
    """SwiGLU MoE FFN compute time (ms) on one GPU across all MoE layers."""
    flops = routed_tokens_on_gpu * 6.0 * cfg.d_model * cfg.d_ff * cfg.num_moe_layers
    return flops / (cfg.eff_tflops_per_gpu * 1e9)


def dense_fallback_compute_ms(fallback_tokens_on_gpu: float, cfg: ClusterConfig) -> float:
    """Local dense fallback FFN compute time (ms) — zero RDMA, lightweight shared expert."""
    if fallback_tokens_on_gpu <= 0.0:
        return 0.0
    flops = fallback_tokens_on_gpu * 3.0 * cfg.d_model * cfg.d_ff * cfg.num_moe_layers
    return flops / (cfg.eff_tflops_per_gpu * 1e9)


def alltoall_comm_ms(max_gpu_tokens: float, cfg: ClusterConfig) -> float:
    """All-to-All dispatch + combine latency (ms) dominated by the straggler GPU."""
    bytes_per_token = 2.0 * cfg.d_model * cfg.dtype_bytes * cfg.num_moe_layers
    total_gb = (max_gpu_tokens * bytes_per_token) / 1e9

    inter_frac = cfg.inter_node_fraction
    intra_frac = 1.0 - inter_frac

    t_rdma_ms = (total_gb * inter_frac / cfg.rdma_bw_gbps) * 1e3
    t_nvlink_ms = (total_gb * intra_frac / cfg.nvlink_bw_gbps) * 1e3
    launch_ms = 0.35 * math.log2(cfg.num_gpus)
    return max(t_rdma_ms, t_nvlink_ms) + launch_ms


def ideal_uniform_step_ms(cfg: ClusterConfig) -> float:
    """Ideal zero-imbalance, zero-padding, zero-migration step latency (ms)."""
    mean_gpu = cfg.mean_tokens_per_gpu
    t_comp = expert_ffn_compute_ms(mean_gpu, cfg)
    t_comm = alltoall_comm_ms(mean_gpu, cfg)
    return max(t_comp, t_comm) + 0.30 * min(t_comp, t_comm)


def step_latency_ms(
    max_gpu_routed: float,
    max_gpu_fallback: float,
    cfg: ClusterConfig,
    padded_capacity_factor: float | None = None,
    migration_overhead_ms: float = 0.0,
) -> float:
    """Total step latency (ms) for a MoE layer stack given straggler GPU load."""
    if padded_capacity_factor is not None:
        effective_load = padded_capacity_factor * cfg.mean_tokens_per_gpu
    else:
        effective_load = max_gpu_routed

    t_comp = expert_ffn_compute_ms(effective_load, cfg) + dense_fallback_compute_ms(max_gpu_fallback, cfg)
    t_comm = alltoall_comm_ms(effective_load, cfg)
    base_step = max(t_comp, t_comm) + 0.30 * min(t_comp, t_comm)
    return base_step + migration_overhead_ms


def peak_hbm_gb(max_shadow_slots_used: int, cfg: ClusterConfig) -> float:
    """Peak HBM footprint (GB) on the most memory-loaded GPU."""
    return cfg.base_plus_primary_hbm_gb + max_shadow_slots_used * cfg.expert_hbm_gb


def migration_breakeven_rounds(migration_cost_ms: float, per_step_savings_ms: float) -> int:
    """Exact ceiling break-even round count matching Lean 4 Theorem 7."""
    if per_step_savings_ms <= 0.0:
        return 10**9
    return math.ceil(migration_cost_ms / per_step_savings_ms)
