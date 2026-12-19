"""
Hardware tier specifications, interconnect topology, and Transformer layer cost
models for mixed-generation GPU clusters (B200 + H100 + A100).

All timings are in milliseconds (ms), memory in GiB (1024^3 bytes), and
bandwidth in GB/s. All computations are deterministic FP64.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class GPUTier:
    """Single GPU tier specification (representing one pipeline stage node/rank)."""

    name: str
    generation: int  # 3=A100, 4=H100, 5=B200
    bf16_tflops: float  # Effective sustained dense BF16 TFLOPS (MFU-adjusted)
    hbm_gb: float  # Physical HBM capacity (GiB)
    usable_hbm_fraction: float  # Fraction available after CUDA/NCCL context
    hbm_bw_gbs: float  # HBM bandwidth (GB/s)
    nvlink_bw_gbs: float  # Intra-node unidirectional NVLink bandwidth (GB/s)
    ib_bw_gbs: float  # Inter-node unidirectional InfiniBand bandwidth (GB/s)
    kernel_launch_overhead_ms: float  # Per-microbatch fixed stage overhead (ms)

    @property
    def usable_hbm_gb(self) -> float:
        return self.hbm_gb * self.usable_hbm_fraction


# Calibrated effective sustained specs (incorporating realistic ~48-52% MFU for
# large Transformer GEMMs on each generation, 1 GPU per stage or TP-matched node).
GPU_TIERS: Dict[str, GPUTier] = {
    "B200": GPUTier(
        name="B200",
        generation=5,
        bf16_tflops=1125.0,  # ~2250 dense BF16 peak @ 50% MFU
        hbm_gb=192.0,
        usable_hbm_fraction=0.92,  # 176.64 GiB usable
        hbm_bw_gbs=8000.0,
        nvlink_bw_gbs=900.0,  # 1800 GB/s bidir NVLink 5
        ib_bw_gbs=100.0,  # 800 Gbps NDR/XDR IB
        kernel_launch_overhead_ms=0.18,
    ),
    "H100": GPUTier(
        name="H100",
        generation=4,
        bf16_tflops=495.0,  # ~989 dense BF16 peak @ 50% MFU
        hbm_gb=80.0,
        usable_hbm_fraction=0.92,  # 73.60 GiB usable
        hbm_bw_gbs=3350.0,
        nvlink_bw_gbs=450.0,  # 900 GB/s bidir NVLink 4
        ib_bw_gbs=50.0,  # 400 Gbps NDR IB
        kernel_launch_overhead_ms=0.22,
    ),
    "A100_80GB": GPUTier(
        name="A100_80GB",
        generation=3,
        bf16_tflops=156.0,  # ~312 dense BF16 peak @ 50% MFU
        hbm_gb=80.0,
        usable_hbm_fraction=0.92,  # 73.60 GiB usable
        hbm_bw_gbs=2039.0,
        nvlink_bw_gbs=300.0,  # 600 GB/s bidir NVLink 3
        ib_bw_gbs=25.0,  # 200 Gbps HDR IB
        kernel_launch_overhead_ms=0.30,
    ),
    "A100_40GB": GPUTier(
        name="A100_40GB",
        generation=3,
        bf16_tflops=156.0,
        hbm_gb=40.0,
        usable_hbm_fraction=0.92,  # 36.80 GiB usable
        hbm_bw_gbs=1555.0,
        nvlink_bw_gbs=300.0,
        ib_bw_gbs=25.0,
        kernel_launch_overhead_ms=0.30,
    ),
}


@dataclass(frozen=True)
class LinkSpec:
    """Inter-stage P2P link between stage s and stage s+1."""

    bw_gbs: float  # Effective unidirectional bandwidth (GB/s)
    latency_ms: float  # Base P2P handshake/NIC latency (ms)
    is_cross_generation: bool


@dataclass(frozen=True)
class InterconnectConfig:
    """Interconnect parameters for intra-node NVLink vs inter-node/cross-gen IB."""

    same_tier_ib_efficiency: float = 0.85
    cross_gen_bw_penalty: float = 0.65  # Cross-generation NIC/fabric downgrade
    cross_gen_extra_latency_ms: float = 0.18  # Bridge/switch hop penalty
    nvlink_latency_ms: float = 0.015
    ib_latency_ms: float = 0.06
    overlap_efficiency: float = 0.50  # Fraction of P2P comm hidden behind compute
    same_tier_nvlink_stages: bool = False  # If True, adjacent same-tier stages share NVLink


def resolve_link(
    src: GPUTier,
    dst: GPUTier,
    fabric: InterconnectConfig,
) -> LinkSpec:
    """Compute effective P2P link bandwidth and latency between adjacent stages."""
    if src.name == dst.name and fabric.same_tier_nvlink_stages:
        return LinkSpec(
            bw_gbs=src.nvlink_bw_gbs * 0.88,
            latency_ms=fabric.nvlink_latency_ms,
            is_cross_generation=False,
        )
    min_ib = min(src.ib_bw_gbs, dst.ib_bw_gbs)
    if src.generation == dst.generation:
        return LinkSpec(
            bw_gbs=min_ib * fabric.same_tier_ib_efficiency,
            latency_ms=fabric.ib_latency_ms,
            is_cross_generation=False,
        )
    # Cross-generation boundary: limited by slower NIC + fabric bridge penalty
    return LinkSpec(
        bw_gbs=min_ib * fabric.same_tier_ib_efficiency * fabric.cross_gen_bw_penalty,
        latency_ms=fabric.ib_latency_ms + fabric.cross_gen_extra_latency_ms,
        is_cross_generation=True,
    )


@dataclass(frozen=True)
class ModelConfig:
    """Transformer workload specification for pipeline-parallel training."""

    name: str
    num_layers: int
    hidden_dim: int
    ffn_dim: int
    num_heads: int
    vocab_size: int
    seq_len: int
    microbatch_size: int
    tp_degree: int = 1  # Tensor parallelism degree per pipeline stage
    bytes_per_param_state: float = 16.0  # BF16 weight (2) + grad (2) + FP32 Adam (12)
    act_bytes_per_elem: float = 2.0  # BF16 activations

    @property
    def params_per_layer(self) -> float:
        """Approximate parameters per Transformer decoder layer (GQA/MHA + SwiGLU)."""
        # Attention projections (Q, K, V, O): ~4 * d^2; SwiGLU MLP: ~3 * d * ffn
        return float(4 * self.hidden_dim * self.hidden_dim + 3 * self.hidden_dim * self.ffn_dim)

    @property
    def embedding_params(self) -> float:
        return float(self.vocab_size * self.hidden_dim)

    def layer_param_memory_gb(self) -> float:
        """Static weight + grad + optimizer HBM per layer on each rank in stage."""
        bytes_total = (self.params_per_layer / self.tp_degree) * self.bytes_per_param_state
        return bytes_total / (1024.0 ** 3)

    def embedding_memory_gb(self) -> float:
        bytes_total = (self.embedding_params / self.tp_degree) * self.bytes_per_param_state
        return bytes_total / (1024.0 ** 3)

    def layer_activation_memory_gb(self, microbatch_size: int | None = None, checkpoint: str = "none") -> float:
        """
        Peak activation memory per layer per in-flight microbatch (GiB).
        Standard Megatron-LM formula: ~ (34 * b * s * h) bytes per layer uncheckpointed
        (covering QKV, attention softmax/dropout, MLP intermediates, layernorms),
        sharded by tp_degree.
        - checkpoint == 'none': full activations retained (1.0x mem, 1.0x compute)
        - checkpoint == 'selective': recompute attention/SwiGLU intermediates (0.35x mem, 1.15x compute)
        - checkpoint == 'full': store only layer input tensor (0.12x mem, 1.33x compute)
        """
        b = self.microbatch_size if microbatch_size is None else microbatch_size
        base_bytes = (34.0 * b * self.seq_len * self.hidden_dim) / self.tp_degree
        if checkpoint == "none":
            factor = 1.0
        elif checkpoint == "selective":
            factor = 0.35
        elif checkpoint == "full":
            factor = 0.12
        else:
            raise ValueError(f"Unknown checkpoint mode: {checkpoint}")
        return (base_bytes * factor) / (1024.0 ** 3)

    def layer_fwd_bwd_flops(self, microbatch_size: int | None = None, checkpoint: str = "none") -> float:
        """
        FLOPs for one forward + backward pass of a single Transformer layer per rank.
        Standard 6 * N_layer * tokens + attention 12 * b * s^2 * h (fwd+bwd).
        Checkpointing adds recomputation overhead (15% selective, 33% full).
        """
        b = self.microbatch_size if microbatch_size is None else microbatch_size
        tokens = float(b * self.seq_len)
        base_flops = (6.0 * self.params_per_layer * tokens + 12.0 * b * (self.seq_len ** 2) * self.hidden_dim) / self.tp_degree
        if checkpoint == "none":
            mult = 1.0
        elif checkpoint == "selective":
            mult = 1.15
        elif checkpoint == "full":
            mult = 1.33
        else:
            raise ValueError(f"Unknown checkpoint mode: {checkpoint}")
        return base_flops * mult

    def boundary_activation_bytes(self, microbatch_size: int | None = None) -> float:
        """Bytes transferred across a pipeline stage boundary per microbatch."""
        b = self.microbatch_size if microbatch_size is None else microbatch_size
        return float(b * self.seq_len * self.hidden_dim) * self.act_bytes_per_elem


# Canonical benchmark workloads
WORKLOADS: Dict[str, ModelConfig] = {
    "llama_70b_tp4": ModelConfig(
        name="llama_70b_tp4",
        num_layers=80,
        hidden_dim=8192,
        ffn_dim=28672,
        num_heads=64,
        vocab_size=128256,
        seq_len=4096,
        microbatch_size=2,
        tp_degree=4,
    ),
    "llama_32b_tp2": ModelConfig(
        name="llama_32b_tp2",
        num_layers=64,
        hidden_dim=6144,
        ffn_dim=20480,
        num_heads=48,
        vocab_size=128256,
        seq_len=4096,
        microbatch_size=2,
        tp_degree=2,
    ),
    "mini_16l_parity": ModelConfig(
        name="mini_16l_parity",
        num_layers=16,
        hidden_dim=4096,
        ffn_dim=14336,
        num_heads=32,
        vocab_size=32000,
        seq_len=2048,
        microbatch_size=2,
        tp_degree=1,
    ),
}


def make_cluster(tier_names: List[str]) -> List[GPUTier]:
    """Instantiate a list of GPUTier objects from tier names."""
    return [GPU_TIERS[name] for name in tier_names]


def cluster_stage_compute_ms(
    tier: GPUTier,
    model: ModelConfig,
    num_layers: int,
    stage_idx: int,
    num_stages: int,
    microbatch_size: int | None = None,
    checkpoint: str = "none",
) -> Tuple[float, float]:
    """
    Compute (forward_ms, backward_ms) for a stage on `tier` holding `num_layers`.
    Forward takes ~1/3 of base compute; backward takes ~2/3 + recomputation.
    """
    total_flops = num_layers * model.layer_fwd_bwd_flops(microbatch_size, checkpoint)
    # Embedding / LM-head overhead on first and last stages
    b = model.microbatch_size if microbatch_size is None else microbatch_size
    if stage_idx == 0 or stage_idx == num_stages - 1:
        emb_flops = (6.0 * model.embedding_params * b * model.seq_len) / model.tp_degree
        total_flops += 0.25 * emb_flops  # Sparse lookup on fwd, projection on last stage
    compute_ms = (total_flops / (tier.bf16_tflops * 1e12)) * 1e3 + tier.kernel_launch_overhead_ms
    # Forward fraction is 1/3 of uncheckpointed compute; checkpointing adds to backward
    base_flops = num_layers * model.layer_fwd_bwd_flops(microbatch_size, "none")
    if stage_idx == 0 or stage_idx == num_stages - 1:
        base_flops += 0.25 * (6.0 * model.embedding_params * b * model.seq_len) / model.tp_degree
    fwd_compute_ms = (base_flops / 3.0) / (tier.bf16_tflops * 1e12) * 1e3 + 0.4 * tier.kernel_launch_overhead_ms
    bwd_compute_ms = max(0.0, compute_ms - fwd_compute_ms)
    return fwd_compute_ms, bwd_compute_ms


def stage_p2p_comm_ms(
    src: GPUTier,
    dst: GPUTier,
    model: ModelConfig,
    fabric: InterconnectConfig,
    microbatch_size: int | None = None,
) -> float:
    """One-way P2P activation/gradient transfer time (ms) between stage s and s+1."""
    link = resolve_link(src, dst, fabric)
    payload_bytes = model.boundary_activation_bytes(microbatch_size)
    transfer_ms = (payload_bytes / (link.bw_gbs * 1e9)) * 1e3
    return link.latency_ms + transfer_ms
