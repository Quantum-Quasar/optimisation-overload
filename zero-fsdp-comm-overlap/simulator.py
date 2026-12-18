"""Deterministic multi-node distributed training communication & memory simulator.

Models H100 SXM5 (NVLink 4.0 + 400G NDR IB) and B200 SXM (NVLink 5.0 + 800G XDR IB)
across N in {8, 32, 128, 512, 2048} GPUs for 7B, 70B, and 405B LLMs.

Covers:
  - Exact alpha-beta collective costs (AllGather, ReduceScatter, AllReduce)
  - Exact HBM memory breakdown (params, grads, optimizer states, comm buffers, activations, hpZ)
  - Exact 2-stage pipeline backward-pass overlap model (compute stream + comm stream)
  - Strategies: DDP, ZeRO-1, ZeRO-2, FSDP2/ZeRO-3, HSDP, ZeRO++ (qZ, hpZ, qG)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

GIB = 1024 ** 3
MIB = 1024 ** 2
GB = 10 ** 9
MB = 10 ** 6


@dataclass(frozen=True)
class ClusterTopology:
    """Multi-node GPU cluster hardware specification."""

    name: str
    gpus_per_node: int
    peak_bf16_tflops: float          # Peak BF16 Tensor Core TFLOP/s per GPU
    compute_eff: float               # Effective GEMM utilization fraction (excluding comms)
    hbm_capacity_gib: float          # HBM capacity per GPU in GiB
    bw_intra_gbps: float             # Unidirectional algorithmic intra-node NVLink BW (GB/s)
    bw_inter_gbps: float             # Unidirectional algorithmic inter-node IB BW per GPU (GB/s)
    alpha_intra_base_us: float       # Base intra-node collective latency (us)
    alpha_intra_step_us: float       # Per-tree-step intra-node latency (us)
    alpha_inter_base_us: float       # Base inter-node collective latency (us)
    alpha_inter_step_us: float       # Per-tree-step inter-node latency (us)
    system_overhead_gib: float = 2.0 # CUDA context + PyTorch allocator + NCCL internal buffers

    @property
    def hbm_capacity_bytes(self) -> float:
        return self.hbm_capacity_gib * GIB

    @property
    def effective_flops(self) -> float:
        return self.peak_bf16_tflops * 1e12 * self.compute_eff

    @property
    def peak_flops(self) -> float:
        return self.peak_bf16_tflops * 1e12


H100_400G = ClusterTopology(
    name="H100-SXM5-400G-IB",
    gpus_per_node=8,
    peak_bf16_tflops=989.0,
    compute_eff=0.65,
    hbm_capacity_gib=80.0,
    bw_intra_gbps=450.0,       # NVLink 4.0: 900 GB/s bidir -> 450 GB/s unidir algorithmic
    bw_inter_gbps=45.0,        # 400Gb/s NDR IB (50 GB/s line rate * ~0.90 algorithmic)
    alpha_intra_base_us=4.0,
    alpha_intra_step_us=1.5,
    alpha_inter_base_us=18.0,
    alpha_inter_step_us=4.0,
    system_overhead_gib=2.0,
)

B200_800G = ClusterTopology(
    name="B200-SXM-800G-IB",
    gpus_per_node=8,
    peak_bf16_tflops=2250.0,
    compute_eff=0.65,
    hbm_capacity_gib=192.0,
    bw_intra_gbps=900.0,       # NVLink 5.0: 1800 GB/s bidir -> 900 GB/s unidir algorithmic
    bw_inter_gbps=90.0,        # 800Gb/s XDR IB (100 GB/s line rate * ~0.90 algorithmic)
    alpha_intra_base_us=3.5,
    alpha_intra_step_us=1.2,
    alpha_inter_base_us=14.0,
    alpha_inter_step_us=3.0,
    system_overhead_gib=3.0,
)


@dataclass(frozen=True)
class LLMConfig:
    """Llama-style SwiGLU + GQA Transformer specification."""

    name: str
    num_layers: int
    hidden_size: int
    ffn_size: int
    num_heads: int
    num_kv_heads: int
    vocab_size: int

    @property
    def params_per_layer(self) -> int:
        d = self.hidden_size
        kv_d = d * self.num_kv_heads // self.num_heads
        attn = 2 * d * d + 2 * d * kv_d
        ffn = 3 * d * self.ffn_size
        norms = 2 * d
        return attn + ffn + norms

    @property
    def embedding_params(self) -> int:
        # Untied input embedding + output LM head
        return 2 * self.vocab_size * self.hidden_size

    @property
    def total_params(self) -> int:
        return self.num_layers * self.params_per_layer + self.embedding_params

    @property
    def bf16_model_bytes(self) -> float:
        return float(self.total_params) * 2.0

    @property
    def bf16_layer_bytes(self) -> float:
        return float(self.params_per_layer) * 2.0


LLAMA_7B = LLMConfig(
    name="LLM-7B",
    num_layers=32,
    hidden_size=4096,
    ffn_size=11008,
    num_heads=32,
    num_kv_heads=32,
    vocab_size=32000,
)

LLAMA_70B = LLMConfig(
    name="LLM-70B",
    num_layers=80,
    hidden_size=8192,
    ffn_size=28672,
    num_heads=64,
    num_kv_heads=8,
    vocab_size=128256,
)

LLAMA_405B = LLMConfig(
    name="LLM-405B",
    num_layers=126,
    hidden_size=16384,
    ffn_size=53248,
    num_heads=128,
    num_kv_heads=8,
    vocab_size=128256,
)


StrategyKind = Literal[
    "DDP",
    "ZeRO-1",
    "ZeRO-2",
    "ZeRO-3",
    "HSDP",
    "HSDP-ZeRO1",
    "ZeRO++",
    "Custom",
]


@dataclass(frozen=True)
class StrategyConfig:
    """Distributed data-parallel / sharding configuration."""

    name: str
    kind: StrategyKind
    s_intra: int                     # Intra-node sharding factor for params/grads (divides gpus_per_node)
    s_inter: int                     # Inter-node sharding factor for params/grads (divides num_nodes)
    s_opt_total: int                 # Total sharding factor for optimizer states (divides N)
    s_grad_total: Optional[int] = None  # Total sharding factor for grads (defaults to s_intra * s_inter)
    s_param_total: Optional[int] = None # Total sharding factor for params (defaults to s_intra * s_inter)
    bucket_bytes: float = 25.0 * MIB # Communication bucket size in bytes (PyTorch default = 25 MiB)
    ag_bits: int = 16                # AllGather precision bits (16=BF16, 8=FP8/INT8)
    rs_bits: int = 16                # ReduceScatter/AllReduce precision bits (16=BF16, 8=INT8, 4=INT4)
    hpz_secondary: bool = False      # ZeRO++ hierarchical secondary weight sharding on local node
    hierarchical_fp32_accum: bool = True  # Use FP32 accumulation for quantized gradients
    activation_checkpointing: bool = True # Per-layer activation checkpointing (FlashAttention)

    def resolved_param_shard(self) -> int:
        return self.s_param_total if self.s_param_total is not None else self.s_intra * self.s_inter

    def resolved_grad_shard(self) -> int:
        return self.s_grad_total if self.s_grad_total is not None else self.s_intra * self.s_inter


def make_standard_strategy(
    kind: StrategyKind,
    num_gpus: int,
    gpus_per_node: int = 8,
    bucket_bytes: float = 25.0 * MIB,
    activation_checkpointing: bool = True,
) -> StrategyConfig:
    """Construct canonical baseline configurations for DDP, ZeRO-1/2/3, HSDP, and ZeRO++."""
    num_nodes = max(1, num_gpus // gpus_per_node)
    s_node = min(num_gpus, gpus_per_node)

    if kind == "DDP":
        return StrategyConfig(
            name="DDP",
            kind="DDP",
            s_intra=1,
            s_inter=1,
            s_opt_total=1,
            s_grad_total=1,
            s_param_total=1,
            bucket_bytes=bucket_bytes,
            activation_checkpointing=activation_checkpointing,
        )
    if kind == "ZeRO-1":
        return StrategyConfig(
            name="ZeRO-1",
            kind="ZeRO-1",
            s_intra=1,
            s_inter=1,
            s_opt_total=num_gpus,
            s_grad_total=1,
            s_param_total=1,
            bucket_bytes=bucket_bytes,
            activation_checkpointing=activation_checkpointing,
        )
    if kind == "ZeRO-2":
        return StrategyConfig(
            name="ZeRO-2",
            kind="ZeRO-2",
            s_intra=1,
            s_inter=1,
            s_opt_total=num_gpus,
            s_grad_total=num_gpus,
            s_param_total=1,
            bucket_bytes=bucket_bytes,
            activation_checkpointing=activation_checkpointing,
        )
    if kind == "ZeRO-3":
        return StrategyConfig(
            name="FSDP2/ZeRO-3",
            kind="ZeRO-3",
            s_intra=s_node,
            s_inter=num_nodes,
            s_opt_total=num_gpus,
            s_grad_total=num_gpus,
            s_param_total=num_gpus,
            bucket_bytes=bucket_bytes,
            activation_checkpointing=activation_checkpointing,
        )
    if kind == "HSDP":
        return StrategyConfig(
            name="HSDP",
            kind="HSDP",
            s_intra=s_node,
            s_inter=1,
            s_opt_total=s_node,
            s_grad_total=s_node,
            s_param_total=s_node,
            bucket_bytes=bucket_bytes,
            activation_checkpointing=activation_checkpointing,
        )
    if kind == "HSDP-ZeRO1":
        return StrategyConfig(
            name="HSDP-ZeRO1",
            kind="HSDP-ZeRO1",
            s_intra=s_node,
            s_inter=1,
            s_opt_total=num_gpus,
            s_grad_total=s_node,
            s_param_total=s_node,
            bucket_bytes=bucket_bytes,
            activation_checkpointing=activation_checkpointing,
        )
    if kind == "ZeRO++":
        return StrategyConfig(
            name="ZeRO++",
            kind="ZeRO++",
            s_intra=s_node,
            s_inter=num_nodes,
            s_opt_total=num_gpus,
            s_grad_total=num_gpus,
            s_param_total=num_gpus,
            bucket_bytes=bucket_bytes,
            ag_bits=8,
            rs_bits=8,
            hpz_secondary=(num_nodes > 1),
            hierarchical_fp32_accum=True,
            activation_checkpointing=activation_checkpointing,
        )
    raise ValueError(f"Unknown strategy kind: {kind}")


@dataclass(frozen=True)
class MemoryBreakdown:
    """Exact per-GPU HBM breakdown in bytes."""

    params_bytes: float
    grads_bytes: float
    optimizer_bytes: float
    hpz_secondary_bytes: float
    comm_buffer_bytes: float
    activation_bytes: float
    system_bytes: float
    hbm_capacity_bytes: float

    @property
    def total_bytes(self) -> float:
        return (
            self.params_bytes
            + self.grads_bytes
            + self.optimizer_bytes
            + self.hpz_secondary_bytes
            + self.comm_buffer_bytes
            + self.activation_bytes
            + self.system_bytes
        )

    @property
    def total_gib(self) -> float:
        return self.total_bytes / GIB

    @property
    def headroom_bytes(self) -> float:
        return self.hbm_capacity_bytes - self.total_bytes

    @property
    def headroom_gib(self) -> float:
        return self.headroom_bytes / GIB

    @property
    def oom(self) -> bool:
        return self.total_bytes > self.hbm_capacity_bytes


def compute_memory_breakdown(
    model: LLMConfig,
    topo: ClusterTopology,
    strategy: StrategyConfig,
    micro_batch_size: int,
    seq_len: int,
    num_gpus: int,
) -> MemoryBreakdown:
    """Compute exact per-GPU HBM memory footprint in bytes."""
    p = float(model.total_params)
    sp = float(strategy.resolved_param_shard())
    sg = float(strategy.resolved_grad_shard())
    so = float(strategy.s_opt_total)

    # Mixed precision BF16 params (2B) + BF16 grads (2B) + FP32 AdamW (master 4B + m 4B + v 4B = 12B)
    params_bytes = (2.0 * p) / sp
    grads_bytes = (2.0 * p) / sg
    optimizer_bytes = (12.0 * p) / so

    # ZeRO++ hpZ secondary weight partition: keeps a local-node shard of params in HBM
    # (quantized to ag_bits/8 bytes per param) so backward AllGather stays intra-node.
    if strategy.hpz_secondary and strategy.s_inter > 1:
        s_node = float(min(num_gpus, topo.gpus_per_node))
        hpz_bytes_per_param = strategy.ag_bits / 8.0
        hpz_secondary_bytes = (hpz_bytes_per_param * p) / s_node
    else:
        hpz_secondary_bytes = 0.0

    # Communication double-buffering (prefetch + active bucket) + unsharded active layer working param buffer
    # For DDP/ZeRO-1/ZeRO-2, params are already unsharded so only grad comm double-buffer is needed.
    # For ZeRO-3/HSDP, we hold 2x bucket_bytes for double-buffered comm plus 1 layer unsharded if bucket < layer.
    comm_buffer_bytes = 2.0 * strategy.bucket_bytes
    if sp > 1.0:
        comm_buffer_bytes += min(model.bf16_layer_bytes, max(0.0, model.bf16_layer_bytes - strategy.bucket_bytes))

    # Activations (FlashAttention + SwiGLU):
    # With activation checkpointing: store layer inputs (2 * B * S * d * L) + 1 active layer working set (~10 * 2 * B * S * d)
    # Without activation checkpointing: ~10 * 2 * B * S * d * L
    bs_d_bf16 = float(micro_batch_size * seq_len * model.hidden_size) * 2.0
    if strategy.activation_checkpointing:
        activation_bytes = bs_d_bf16 * model.num_layers + 10.0 * bs_d_bf16
    else:
        activation_bytes = 10.0 * bs_d_bf16 * model.num_layers

    system_bytes = topo.system_overhead_gib * GIB

    return MemoryBreakdown(
        params_bytes=params_bytes,
        grads_bytes=grads_bytes,
        optimizer_bytes=optimizer_bytes,
        hpz_secondary_bytes=hpz_secondary_bytes,
        comm_buffer_bytes=comm_buffer_bytes,
        activation_bytes=activation_bytes,
        system_bytes=system_bytes,
        hbm_capacity_bytes=topo.hbm_capacity_bytes,
    )


def collective_alpha_beta(
    topo: ClusterTopology,
    collective: Literal["allgather", "reducescatter", "allreduce"],
    ranks: int,
    domain: Literal["intra", "inter", "global"],
    gpus_per_node: int = 8,
    quant_bits: int = 16,
) -> tuple[float, float]:
    """Return (alpha_sec, beta_sec_per_bf16_byte) for a collective operation.

    Note: beta is expressed per BF16-equivalent byte of model volume so that
    quant_bits=8 halves the wire volume relative to BF16 (16 bits).
    """
    if ranks <= 1:
        return 0.0, 0.0

    log_r = math.ceil(math.log2(ranks))
    scale_q = quant_bits / 16.0
    if collective == "allreduce":
        vol_factor = 2.0 * (ranks - 1) / ranks
    else:
        vol_factor = (ranks - 1) / ranks

    if domain == "intra":
        alpha = (topo.alpha_intra_base_us + topo.alpha_intra_step_us * log_r) * 1e-6
        bw_bps = topo.bw_intra_gbps * GB
    elif domain == "inter":
        alpha = (topo.alpha_inter_base_us + topo.alpha_inter_step_us * log_r) * 1e-6
        bw_bps = topo.bw_inter_gbps * GB
    else:
        # Global flat collective spanning intra + inter node: bottlenecked by inter-node IB BW
        num_nodes = max(1, ranks // gpus_per_node)
        log_intra = math.ceil(math.log2(min(ranks, gpus_per_node)))
        log_inter = math.ceil(math.log2(num_nodes)) if num_nodes > 1 else 0
        alpha = (
            topo.alpha_intra_base_us
            + topo.alpha_intra_step_us * log_intra
            + (topo.alpha_inter_base_us + topo.alpha_inter_step_us * log_inter if num_nodes > 1 else 0.0)
        ) * 1e-6
        bw_bps = (topo.bw_inter_gbps if num_nodes > 1 else topo.bw_intra_gbps) * GB

    # Small quantize/dequantize kernel overhead when quantizing (< 16 bits)
    if quant_bits < 16:
        alpha += 2.0e-6

    beta = (vol_factor * scale_q) / bw_bps
    return alpha, beta


def compute_collective_time(
    volume_bf16_bytes: float,
    alpha_sec: float,
    beta_sec_per_byte: float,
) -> float:
    """Exact alpha-beta collective latency for a single bucket of size volume_bf16_bytes."""
    if volume_bf16_bytes <= 0.0 or (alpha_sec == 0.0 and beta_sec_per_byte == 0.0):
        return 0.0
    return alpha_sec + beta_sec_per_byte * volume_bf16_bytes


def pipeline_overlap_time(
    t_compute: float,
    total_volume_bytes: float,
    bucket_bytes: float,
    alpha_sec: float,
    beta_sec_per_byte: float,
) -> tuple[float, float]:
    """Exact 2-stage pipeline time (compute stream -> comm stream) for K buckets.

    Returns (total_phase_time_sec, exposed_comm_stall_sec).

    Exact formula for K = ceil(M / B) equal-sized buckets of effective size B_eff = M / K:
      t_c = T_compute / K
      t_m = alpha + beta * B_eff
      T_pipe = max(K * t_c + t_m, t_c + K * t_m)
             = max(T_compute + alpha + beta * B_eff,
                   (T_compute / K) + K * alpha + beta * M)
    """
    if total_volume_bytes <= 0.0 or (alpha_sec == 0.0 and beta_sec_per_byte == 0.0):
        return t_compute, 0.0

    b_clamped = max(1.0, min(bucket_bytes, total_volume_bytes))
    k = max(1, math.ceil(total_volume_bytes / b_clamped))
    b_eff = total_volume_bytes / k

    t_c = t_compute / k
    t_m = alpha_sec + beta_sec_per_byte * b_eff

    # Exact 2-stage flow-shop makespan for K identical jobs (t_c, t_m):
    t_pipe = max(k * t_c + t_m, t_c + k * t_m)
    exposed = max(0.0, t_pipe - t_compute)
    return t_pipe, exposed


@dataclass(frozen=True)
class StepMetrics:
    """Complete deterministic step timing, communication volume, memory, and MFU."""

    strategy_name: str
    num_gpus: int
    micro_batch_size: int
    seq_len: int
    bucket_bytes: float
    num_buckets: int
    memory: MemoryBreakdown
    t_fwd_compute_s: float
    t_bwd_compute_s: float
    t_fwd_phase_s: float
    t_bwd_phase_s: float
    t_opt_comm_s: float
    t_step_s: float
    exposed_fwd_comm_s: float
    exposed_bwd_comm_s: float
    exposed_total_comm_s: float
    inter_node_volume_gb: float
    intra_node_volume_gb: float
    mfu: float
    oom: bool


def _effective_comm_params(
    model: LLMConfig,
    topo: ClusterTopology,
    strategy: StrategyConfig,
    num_gpus: int,
) -> dict[str, tuple[float, float, float]]:
    """Return per-phase effective (volume_bytes, alpha_sec, beta_sec_per_byte) for fwd_ag, bwd_ag, bwd_rs, opt_ag.

    Also returns exact intra-node and inter-node wire volumes (bytes) for accounting.
    """
    m_total = model.bf16_model_bytes
    g_node = min(num_gpus, topo.gpus_per_node)
    n_nodes = max(1, num_gpus // g_node)

    sp = strategy.resolved_param_shard()
    sg = strategy.resolved_grad_shard()
    so = strategy.s_opt_total

    # 1. Forward AllGather (only when params are sharded: sp > 1)
    if sp <= 1:
        fwd_ag = (0.0, 0.0, 0.0)
        fwd_intra_vol = 0.0
        fwd_inter_vol = 0.0
    elif strategy.s_inter == 1:
        # Pure intra-node param sharding (HSDP / HSDP-ZeRO1 / single-node ZeRO-3)
        a, b = collective_alpha_beta(topo, "allgather", strategy.s_intra, "intra", g_node, strategy.ag_bits)
        fwd_ag = (m_total, a, b)
        fwd_intra_vol = m_total * ((strategy.s_intra - 1) / strategy.s_intra) * (strategy.ag_bits / 16.0)
        fwd_inter_vol = 0.0
    elif strategy.s_intra == 1:
        # Pure inter-node param sharding
        a, b = collective_alpha_beta(topo, "allgather", strategy.s_inter, "inter", g_node, strategy.ag_bits)
        fwd_ag = (m_total, a, b)
        fwd_intra_vol = 0.0
        fwd_inter_vol = m_total * ((strategy.s_inter - 1) / strategy.s_inter) * (strategy.ag_bits / 16.0)
    else:
        # Global / 2D param sharding across s_intra * s_inter GPUs
        if strategy.s_inter == n_nodes and strategy.s_intra == g_node:
            a, b = collective_alpha_beta(topo, "allgather", num_gpus, "global", g_node, strategy.ag_bits)
            fwd_ag = (m_total, a, b)
            fwd_inter_vol = m_total * ((num_gpus - 1) / num_gpus) * (strategy.ag_bits / 16.0)
            fwd_intra_vol = m_total * ((g_node - 1) / g_node) * (strategy.ag_bits / 16.0)
        else:
            # Hierarchical 2D AllGather: inter-node on (m_total / s_intra) + intra-node on m_total
            a_in, b_in = collective_alpha_beta(topo, "allgather", strategy.s_intra, "intra", g_node, strategy.ag_bits)
            a_ex, b_ex = collective_alpha_beta(topo, "allgather", strategy.s_inter, "inter", g_node, strategy.ag_bits)
            # Combine into effective per-bucket (alpha, beta) for m_total
            a_comb = a_in + a_ex
            b_comb = b_in + b_ex / strategy.s_intra
            fwd_ag = (m_total, a_comb, b_comb)
            fwd_intra_vol = m_total * ((strategy.s_intra - 1) / strategy.s_intra) * (strategy.ag_bits / 16.0)
            fwd_inter_vol = (m_total / strategy.s_intra) * ((strategy.s_inter - 1) / strategy.s_inter) * (strategy.ag_bits / 16.0)

    # 2. Backward AllGather (only when sp > 1)
    if sp <= 1:
        bwd_ag = (0.0, 0.0, 0.0)
        bwd_ag_intra_vol = 0.0
        bwd_ag_inter_vol = 0.0
    elif strategy.hpz_secondary and strategy.s_inter > 1:
        # ZeRO++ hpZ eliminates inter-node backward AllGather: only intra-node AllGather needed!
        a, b = collective_alpha_beta(topo, "allgather", g_node, "intra", g_node, strategy.ag_bits)
        bwd_ag = (m_total, a, b)
        bwd_ag_intra_vol = m_total * ((g_node - 1) / g_node) * (strategy.ag_bits / 16.0)
        bwd_ag_inter_vol = 0.0
    else:
        bwd_ag = fwd_ag
        bwd_ag_intra_vol = fwd_intra_vol
        bwd_ag_inter_vol = fwd_inter_vol

    # 3. Backward Gradient Synchronization (AllReduce or ReduceScatter + inter-node AllReduce)
    bwd_rs_intra_vol = 0.0
    bwd_rs_inter_vol = 0.0
    if num_gpus <= 1:
        bwd_rs = (0.0, 0.0, 0.0)
    elif strategy.kind == "DDP" or (sg == 1 and so == 1):
        # Pure DDP AllReduce across all N GPUs (hierarchical: intra-RS + inter-AR on 1/G + intra-AG)
        if n_nodes == 1:
            a, b = collective_alpha_beta(topo, "allreduce", g_node, "intra", g_node, strategy.rs_bits)
            bwd_rs = (m_total, a, b)
            bwd_rs_intra_vol = m_total * 2.0 * ((g_node - 1) / g_node) * (strategy.rs_bits / 16.0)
        else:
            a_in_rs, b_in_rs = collective_alpha_beta(topo, "reducescatter", g_node, "intra", g_node, strategy.rs_bits)
            a_ex_ar, b_ex_ar = collective_alpha_beta(topo, "allreduce", n_nodes, "inter", g_node, strategy.rs_bits)
            a_in_ag, b_in_ag = collective_alpha_beta(topo, "allgather", g_node, "intra", g_node, strategy.rs_bits)
            bwd_rs = (m_total, a_in_rs + a_ex_ar + a_in_ag, b_in_rs + b_ex_ar / g_node + b_in_ag)
            bwd_rs_intra_vol = m_total * 2.0 * ((g_node - 1) / g_node) * (strategy.rs_bits / 16.0)
            bwd_rs_inter_vol = (m_total / g_node) * 2.0 * ((n_nodes - 1) / n_nodes) * (strategy.rs_bits / 16.0)
    elif strategy.kind == "ZeRO-1":
        # Grads are AllReduced (or RS+AG); optimizer states sharded across N -> post-step param AG
        if n_nodes == 1:
            a, b = collective_alpha_beta(topo, "reducescatter", g_node, "intra", g_node, strategy.rs_bits)
            bwd_rs = (m_total, a, b)
            bwd_rs_intra_vol = m_total * ((g_node - 1) / g_node) * (strategy.rs_bits / 16.0)
        else:
            a_in, b_in = collective_alpha_beta(topo, "reducescatter", g_node, "intra", g_node, strategy.rs_bits)
            a_ex, b_ex = collective_alpha_beta(topo, "reducescatter", n_nodes, "inter", g_node, strategy.rs_bits)
            bwd_rs = (m_total, a_in + a_ex, b_in + b_ex / g_node)
            bwd_rs_intra_vol = m_total * ((g_node - 1) / g_node) * (strategy.rs_bits / 16.0)
            bwd_rs_inter_vol = (m_total / g_node) * ((n_nodes - 1) / n_nodes) * (strategy.rs_bits / 16.0)
    elif strategy.kind == "ZeRO-2":
        # ReduceScatter across all N GPUs
        if n_nodes == 1:
            a, b = collective_alpha_beta(topo, "reducescatter", g_node, "intra", g_node, strategy.rs_bits)
            bwd_rs = (m_total, a, b)
            bwd_rs_intra_vol = m_total * ((g_node - 1) / g_node) * (strategy.rs_bits / 16.0)
        else:
            a_in, b_in = collective_alpha_beta(topo, "reducescatter", g_node, "intra", g_node, strategy.rs_bits)
            a_ex, b_ex = collective_alpha_beta(topo, "reducescatter", n_nodes, "inter", g_node, strategy.rs_bits)
            bwd_rs = (m_total, a_in + a_ex, b_in + b_ex / g_node)
            bwd_rs_intra_vol = m_total * ((g_node - 1) / g_node) * (strategy.rs_bits / 16.0)
            bwd_rs_inter_vol = (m_total / g_node) * ((n_nodes - 1) / n_nodes) * (strategy.rs_bits / 16.0)
    elif strategy.kind == "ZeRO-3":
        # Flat global ReduceScatter across N GPUs
        a, b = collective_alpha_beta(topo, "reducescatter", num_gpus, "global", g_node, strategy.rs_bits)
        bwd_rs = (m_total, a, b)
        bwd_rs_inter_vol = m_total * ((num_gpus - 1) / num_gpus) * (strategy.rs_bits / 16.0) if n_nodes > 1 else 0.0
        bwd_rs_intra_vol = m_total * ((g_node - 1) / g_node) * (strategy.rs_bits / 16.0)
    else:
        # Generalized HSDP / ZeRO++ / TopoHSDP-Q:
        # Step 1: ReduceScatter across sharding group (s_intra intra-node, s_inter inter-node)
        # Step 2: AllReduce across replica group (num_gpus // (s_intra * s_inter)) on the 1/(s_intra * s_inter) shard!
        s_total = strategy.s_intra * strategy.s_inter
        replica_nodes = max(1, n_nodes // strategy.s_inter)
        replica_intra = max(1, g_node // strategy.s_intra)

        a_rs_in, b_rs_in = collective_alpha_beta(topo, "reducescatter", strategy.s_intra, "intra", g_node, strategy.rs_bits)
        a_rs_ex, b_rs_ex = collective_alpha_beta(topo, "reducescatter", strategy.s_inter, "inter", g_node, strategy.rs_bits)
        a_ar_in, b_ar_in = collective_alpha_beta(topo, "allreduce", replica_intra, "intra", g_node, strategy.rs_bits)

        # If optimizer states are additionally sharded across replica_nodes (HSDP-ZeRO1), use RS instead of AR across replica_nodes
        opt_sharded_across_replicas = (so > s_total) and (replica_nodes > 1)
        rep_coll: Literal["reducescatter", "allreduce"] = "reducescatter" if opt_sharded_across_replicas else "allreduce"
        a_ar_ex, b_ar_ex = collective_alpha_beta(topo, rep_coll, replica_nodes, "inter", g_node, strategy.rs_bits)

        a_comb = a_rs_in + a_rs_ex + a_ar_in + a_ar_ex
        b_comb = (
            b_rs_in
            + b_rs_ex / strategy.s_intra
            + b_ar_in / strategy.s_intra
            + b_ar_ex / s_total
        )
        bwd_rs = (m_total, a_comb, b_comb)

        q_scale = strategy.rs_bits / 16.0
        if strategy.s_intra > 1:
            bwd_rs_intra_vol += m_total * ((strategy.s_intra - 1) / strategy.s_intra) * q_scale
        if replica_intra > 1:
            bwd_rs_intra_vol += (m_total / strategy.s_intra) * 2.0 * ((replica_intra - 1) / replica_intra) * q_scale
        if strategy.s_inter > 1:
            bwd_rs_inter_vol += (m_total / strategy.s_intra) * ((strategy.s_inter - 1) / strategy.s_inter) * q_scale
        if replica_nodes > 1:
            rep_mult = 1.0 if opt_sharded_across_replicas else 2.0
            bwd_rs_inter_vol += (m_total / s_total) * rep_mult * ((replica_nodes - 1) / replica_nodes) * q_scale

    # 4. Post-optimizer-step AllGather (only for ZeRO-1 / ZeRO-2 / HSDP-ZeRO1 where params are less sharded than optimizer states)
    opt_ag_intra_vol = 0.0
    opt_ag_inter_vol = 0.0
    if so > sp:
        if strategy.kind in ("ZeRO-1", "ZeRO-2"):
            if n_nodes == 1:
                a, b = collective_alpha_beta(topo, "allgather", g_node, "intra", g_node, strategy.ag_bits)
                opt_ag = (m_total, a, b)
                opt_ag_intra_vol = m_total * ((g_node - 1) / g_node) * (strategy.ag_bits / 16.0)
            else:
                a_ex, b_ex = collective_alpha_beta(topo, "allgather", n_nodes, "inter", g_node, strategy.ag_bits)
                a_in, b_in = collective_alpha_beta(topo, "allgather", g_node, "intra", g_node, strategy.ag_bits)
                opt_ag = (m_total, a_ex + a_in, b_ex / g_node + b_in)
                opt_ag_inter_vol = (m_total / g_node) * ((n_nodes - 1) / n_nodes) * (strategy.ag_bits / 16.0)
                opt_ag_intra_vol = m_total * ((g_node - 1) / g_node) * (strategy.ag_bits / 16.0)
        else:
            # HSDP-ZeRO1 / TopoHSDP-Q: AllGather updated params across replica_nodes on the (1 / s_total) shard
            s_total = strategy.s_intra * strategy.s_inter
            replica_nodes = max(1, so // s_total)
            a_ex, b_ex = collective_alpha_beta(topo, "allgather", replica_nodes, "inter", g_node, strategy.ag_bits)
            opt_ag = (m_total / s_total, a_ex, b_ex)
            opt_ag_inter_vol = (m_total / s_total) * ((replica_nodes - 1) / replica_nodes) * (strategy.ag_bits / 16.0)
    else:
        opt_ag = (0.0, 0.0, 0.0)

    return {
        "fwd_ag": fwd_ag,
        "bwd_ag": bwd_ag,
        "bwd_rs": bwd_rs,
        "opt_ag": opt_ag,
        "volumes": (
            fwd_intra_vol + bwd_ag_intra_vol + bwd_rs_intra_vol + opt_ag_intra_vol,
            fwd_inter_vol + bwd_ag_inter_vol + bwd_rs_inter_vol + opt_ag_inter_vol,
            0.0,
        ),
    }


def get_backward_comm_alpha_beta(
    model: LLMConfig,
    topo: ClusterTopology,
    strategy: StrategyConfig,
    num_gpus: int,
) -> tuple[float, float, float]:
    """Return combined backward-pass (total_volume_bytes, alpha_sec, beta_sec_per_byte)."""
    eff = _effective_comm_params(model, topo, strategy, num_gpus)
    v_ag, a_ag, b_ag = eff["bwd_ag"]
    v_rs, a_rs, b_rs = eff["bwd_rs"]
    m_total = model.bf16_model_bytes
    if v_ag == 0.0 and v_rs == 0.0:
        return 0.0, 0.0, 0.0
    return m_total, a_ag + a_rs, b_ag + b_rs


def simulate_step(
    model: LLMConfig,
    topo: ClusterTopology,
    strategy: StrategyConfig,
    num_gpus: int,
    micro_batch_size: int = 1,
    seq_len: int = 4096,
) -> StepMetrics:
    """Deterministically simulate one full training step (forward + backward + optimizer)."""
    mem = compute_memory_breakdown(model, topo, strategy, micro_batch_size, seq_len, num_gpus)

    # Useful training FLOPs per GPU per step (standard 6 * P * tokens)
    tokens_per_gpu = float(micro_batch_size * seq_len)
    useful_flops_per_gpu = 6.0 * float(model.total_params) * tokens_per_gpu

    # Forward compute = 2 * P * tokens; Backward compute = 4 * P * tokens (+ 2 * P * tokens if activation checkpointing)
    fwd_flops = 2.0 * float(model.total_params) * tokens_per_gpu
    bwd_flops = (6.0 if strategy.activation_checkpointing else 4.0) * float(model.total_params) * tokens_per_gpu

    t_fwd_comp = fwd_flops / topo.effective_flops
    t_bwd_comp = bwd_flops / topo.effective_flops

    eff = _effective_comm_params(model, topo, strategy, num_gpus)
    v_fwd, a_fwd, b_fwd = eff["fwd_ag"]
    _, a_bwd_ag, b_bwd_ag = eff["bwd_ag"]
    _, a_bwd_rs, b_bwd_rs = eff["bwd_rs"]
    v_opt, a_opt, b_opt = eff["opt_ag"]
    intra_vol_b, inter_vol_b, _ = eff["volumes"]

    # Forward pass overlap (prefetch next bucket AllGather during current bucket forward compute)
    t_fwd_phase, exposed_fwd = pipeline_overlap_time(
        t_compute=t_fwd_comp,
        total_volume_bytes=v_fwd,
        bucket_bytes=strategy.bucket_bytes,
        alpha_sec=a_fwd,
        beta_sec_per_byte=b_fwd,
    )

    # Backward pass overlap (bwd AllGather + bwd ReduceScatter/AllReduce overlapped with bwd compute)
    bwd_vol = model.bf16_model_bytes if (a_bwd_ag + a_bwd_rs > 0.0 or b_bwd_ag + b_bwd_rs > 0.0) else 0.0
    t_bwd_phase, exposed_bwd = pipeline_overlap_time(
        t_compute=t_bwd_comp,
        total_volume_bytes=bwd_vol,
        bucket_bytes=strategy.bucket_bytes,
        alpha_sec=a_bwd_ag + a_bwd_rs,
        beta_sec_per_byte=b_bwd_ag + b_bwd_rs,
    )

    # Post-optimizer AllGather (for ZeRO-1 / ZeRO-2 / HSDP-ZeRO1): exposed at end of step
    t_opt_comm = compute_collective_time(v_opt, a_opt, b_opt) if v_opt > 0.0 else 0.0

    t_step = t_fwd_phase + t_bwd_phase + t_opt_comm
    exposed_total = exposed_fwd + exposed_bwd + t_opt_comm

    # Standard MFU = useful_flops / (peak_flops * t_step)
    mfu = useful_flops_per_gpu / (topo.peak_flops * t_step) if t_step > 0.0 else 0.0

    b_clamped = max(1.0, min(strategy.bucket_bytes, model.bf16_model_bytes))
    num_buckets = max(1, math.ceil(model.bf16_model_bytes / b_clamped))

    return StepMetrics(
        strategy_name=strategy.name,
        num_gpus=num_gpus,
        micro_batch_size=micro_batch_size,
        seq_len=seq_len,
        bucket_bytes=strategy.bucket_bytes,
        num_buckets=num_buckets,
        memory=mem,
        t_fwd_compute_s=t_fwd_comp,
        t_bwd_compute_s=t_bwd_comp,
        t_fwd_phase_s=t_fwd_phase,
        t_bwd_phase_s=t_bwd_phase,
        t_opt_comm_s=t_opt_comm,
        t_step_s=t_step,
        exposed_fwd_comm_s=exposed_fwd,
        exposed_bwd_comm_s=exposed_bwd,
        exposed_total_comm_s=exposed_total,
        inter_node_volume_gb=inter_vol_b / GB,
        intra_node_volume_gb=intra_vol_b / GB,
        mfu=mfu,
        oom=mem.oom,
    )
