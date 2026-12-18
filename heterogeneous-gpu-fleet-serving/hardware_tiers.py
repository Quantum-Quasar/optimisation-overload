"""Hardware tier specifications, LLM workload models, and roofline latency estimators
for heterogeneous GPU fleet serving (B200 + H100 + A100 + L40S).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class GPUTier:
    """Physical and economic parameters for a production GPU tier."""

    name: str
    fp8_tflops: float          # Peak dense compute for prefill (TFLOPS; BF16/W8A16 on A100)
    prefill_mfu: float         # Achievable prefill compute utilization
    hbm_bw_gb_s: float         # Peak memory bandwidth (GB/s)
    decode_bw_util: float      # Achievable decode memory bandwidth utilization
    vram_gb: float             # Total device memory (GB)
    cost_per_hr: float         # Amortized hourly cost ($/GPU-hr, reflecting 2026 depreciation)
    intra_node_bw_gb_s: float  # Intra-node NVLink / PCIe unidirectional BW (GB/s)
    inter_node_bw_gb_s: float  # Inter-node NIC BW (GB/s): 400G IB=45, 200G IB=22, 100G Eth=11.5
    kernel_overhead_ms: float  # Per-step launch/sync overhead (ms)

    @property
    def eff_tflops(self) -> float:
        return self.fp8_tflops * self.prefill_mfu

    @property
    def eff_bw_gb_s(self) -> float:
        return self.hbm_bw_gb_s * self.decode_bw_util

    @property
    def ridge_tokens(self) -> float:
        """Arithmetic intensity ridge point (tokens per step in FP8 weight regime)."""
        return (self.eff_tflops * 1e12) / (2.0 * self.eff_bw_gb_s * 1e9)

    @property
    def bw_per_dollar(self) -> float:
        return self.eff_bw_gb_s / self.cost_per_hr

    @property
    def tflops_per_dollar(self) -> float:
        return self.eff_tflops / self.cost_per_hr


@dataclass(frozen=True)
class ModelSpec:
    """Transformer architecture parameters (default: Llama-3.1-70B-FP8)."""

    name: str = "Llama-3.1-70B-FP8"
    num_layers: int = 80
    hidden_dim: int = 8192
    num_kv_heads: int = 8
    head_dim: int = 128
    params_b: float = 70.0
    weight_bytes: float = 1.0      # FP8 weights = 1 byte/param
    kv_bytes: float = 1.0          # FP8 KV cache = 1 byte/elem (2.0 for BF16 KV)
    activation_bytes: float = 2.0  # BF16 activations across PP stages

    @property
    def total_weight_gb(self) -> float:
        return self.params_b * self.weight_bytes

    @property
    def weight_gb_per_layer(self) -> float:
        return self.total_weight_gb / self.num_layers

    @property
    def flops_per_token_total(self) -> float:
        """Linear projection FLOPs per token (~2 * params)."""
        return 2.0 * self.params_b * 1e9

    @property
    def kv_bytes_per_token_per_layer(self) -> float:
        return 2.0 * self.num_kv_heads * self.head_dim * self.kv_bytes

    @property
    def kv_bytes_per_token(self) -> float:
        return self.kv_bytes_per_token_per_layer * self.num_layers

    @property
    def kv_gb_per_token(self) -> float:
        return self.kv_bytes_per_token / 1e9


@dataclass(frozen=True)
class WorkloadClass:
    """Request class specification with strict TTFT & TPOT SLOs."""

    name: str
    prompt_len: int
    output_len: int
    ttft_slo_ms: float
    tpot_slo_ms: float
    arrival_rps: float


# Production heterogeneous GPU tiers (2026 amortized cloud / TCO pricing)
GPU_TIERS: Dict[str, GPUTier] = {
    "B200": GPUTier(
        name="B200",
        fp8_tflops=4500.0,
        prefill_mfu=0.55,
        hbm_bw_gb_s=8000.0,
        decode_bw_util=0.75,
        vram_gb=192.0,
        cost_per_hr=8.50,          # Frontier Blackwell cloud/TCO
        intra_node_bw_gb_s=1800.0,
        inter_node_bw_gb_s=45.0,   # 400G InfiniBand
        kernel_overhead_ms=0.65,
    ),
    "H100": GPUTier(
        name="H100",
        fp8_tflops=1979.0,
        prefill_mfu=0.55,
        hbm_bw_gb_s=3350.0,
        decode_bw_util=0.75,
        vram_gb=80.0,
        cost_per_hr=3.80,          # Current Hopper cloud/TCO
        intra_node_bw_gb_s=900.0,
        inter_node_bw_gb_s=45.0,   # 400G InfiniBand
        kernel_overhead_ms=0.80,
    ),
    "A100": GPUTier(
        name="A100",
        fp8_tflops=312.0,          # BF16/W8A16 Tensor Core (no native FP8 TC)
        prefill_mfu=0.60,
        hbm_bw_gb_s=2039.0,
        decode_bw_util=0.75,
        vram_gb=80.0,
        cost_per_hr=1.10,          # Depreciated 4-yr-old fleet TCO (highest BW/$)
        intra_node_bw_gb_s=600.0,
        inter_node_bw_gb_s=22.0,   # 200G InfiniBand
        kernel_overhead_ms=1.10,
    ),
    "L40S": GPUTier(
        name="L40S",
        fp8_tflops=733.0,
        prefill_mfu=0.50,
        hbm_bw_gb_s=864.0,
        decode_bw_util=0.75,
        vram_gb=48.0,
        cost_per_hr=0.80,          # Depreciated PCIe tier (100G Eth)
        intra_node_bw_gb_s=24.0,   # PCIe Gen4 x16
        inter_node_bw_gb_s=11.5,   # 100G Ethernet
        kernel_overhead_ms=1.20,
    ),
}

DEFAULT_MODEL = ModelSpec()


def link_bandwidth_gb_s(src_tier: str, dst_tier: str) -> float:
    """Effective KV-cache transfer bandwidth (GB/s) between two tiers."""
    src = GPU_TIERS[src_tier]
    dst = GPU_TIERS[dst_tier]
    if src_tier == dst_tier:
        return src.inter_node_bw_gb_s
    return min(src.inter_node_bw_gb_s, dst.inter_node_bw_gb_s)


def min_tp_for_model(tier: GPUTier, model: ModelSpec = DEFAULT_MODEL, kv_reserve_gb: float = 10.0) -> int:
    """Minimum tensor-parallel degree so model weights + KV reserve fit in VRAM."""
    for tp in (1, 2, 4, 8):
        per_gpu_weights = model.total_weight_gb / tp
        if per_gpu_weights + kv_reserve_gb / tp <= tier.vram_gb * 0.92:
            return tp
    return 8


def prefill_latency_ms(
    tier: GPUTier,
    tp: int,
    prompt_len: int,
    model: ModelSpec = DEFAULT_MODEL,
) -> float:
    """Roofline prefill latency (ms) for a single prompt of length `prompt_len`."""
    # Linear projections + causal FlashAttention (lower triangle = 2 * L * S^2 * d_model)
    linear_flops = model.flops_per_token_total * prompt_len
    attn_flops = 2.0 * model.num_layers * (prompt_len ** 2) * model.hidden_dim
    total_flops = linear_flops + attn_flops

    tp_eff = 1.0 if tp == 1 else (0.94 if tp == 2 else 0.88)
    eff_flops_s = tier.eff_tflops * 1e12 * tp * tp_eff

    compute_ms = (total_flops / eff_flops_s) * 1000.0
    mem_ms = (model.total_weight_gb / (tier.eff_bw_gb_s * tp * tp_eff)) * 1000.0
    allreduce_ms = 0.0 if tp == 1 else (0.18 * model.num_layers * (tp - 1) / tp)
    return max(compute_ms, mem_ms) + tier.kernel_overhead_ms + allreduce_ms


def decode_step_latency_ms(
    tier: GPUTier,
    tp: int,
    batch_size: int,
    avg_context_len: int,
    model: ModelSpec = DEFAULT_MODEL,
) -> float:
    """Roofline decode step latency (ms) = TPOT for a batch of `batch_size` sequences."""
    tp_eff = 1.0 if tp == 1 else (0.93 if tp == 2 else 0.86)
    weight_bytes_gb = model.total_weight_gb
    kv_read_gb = batch_size * avg_context_len * model.kv_gb_per_token

    mem_ms = ((weight_bytes_gb + kv_read_gb) / (tier.eff_bw_gb_s * tp * tp_eff)) * 1000.0
    flops = batch_size * (
        model.flops_per_token_total
        + 4.0 * model.num_layers * avg_context_len * model.hidden_dim
    )
    compute_ms = (flops / (tier.eff_tflops * 1e12 * tp * tp_eff)) * 1000.0
    allreduce_ms = 0.0 if tp == 1 else (0.04 * model.num_layers * (tp - 1) / tp)
    return max(mem_ms, compute_ms) + tier.kernel_overhead_ms + allreduce_ms


def max_slo_decode_batch(
    tier: GPUTier,
    tp: int,
    avg_context_len: int,
    tpot_slo_ms: float,
    model: ModelSpec = DEFAULT_MODEL,
) -> Tuple[int, float]:
    """Find largest batch size satisfying both VRAM KV capacity and TPOT SLO."""
    free_vram_gb = tp * tier.vram_gb * 0.90 - model.total_weight_gb
    kv_per_seq_gb = max(1, avg_context_len) * model.kv_gb_per_token
    if free_vram_gb <= 0:
        return 0, float("inf")
    mem_cap_batch = int(free_vram_gb // kv_per_seq_gb)
    if mem_cap_batch < 1:
        return 0, float("inf")

    lo, hi = 1, min(mem_cap_batch, 512)
    best_b = 0
    best_tpot = float("inf")
    while lo <= hi:
        mid = (lo + hi) // 2
        tpot = decode_step_latency_ms(tier, tp, mid, avg_context_len, model)
        if tpot <= tpot_slo_ms:
            best_b = mid
            best_tpot = tpot
            lo = mid + 1
        else:
            hi = mid - 1
    return best_b, best_tpot


def kv_transfer_latency_ms(
    prompt_len: int,
    src_tier: str,
    dst_tier: str,
    model: ModelSpec = DEFAULT_MODEL,
    pipelined: bool = False,
    prefill_ms: float = 0.0,
) -> float:
    """Cross-tier KV-cache transfer latency (ms)."""
    kv_gb = prompt_len * model.kv_gb_per_token
    bw = link_bandwidth_gb_s(src_tier, dst_tier)
    setup_ms = 1.5 if bw >= 20.0 else 4.0
    raw_ms = (kv_gb / bw) * 1000.0 + setup_ms
    if not pipelined or prefill_ms <= 0.0:
        return raw_ms
    overlap_window = prefill_ms * ((model.num_layers - 1) / model.num_layers)
    tail_ms = max(0.0, raw_ms - overlap_window) + (raw_ms / model.num_layers)
    return min(raw_ms, tail_ms)

def role_tp_for_tier(
    tier: GPUTier,
    role: str,
    model: ModelSpec = DEFAULT_MODEL,
) -> int:
    """Select practical TP degree for (tier, role) to clear both VRAM and weight-read walls."""
    base_tp = min_tp_for_model(tier, model)
    if role == "decode" and tier.name in ("A100", "L40S"):
        # Double TP on lower-BW depreciated tiers to halve 70B weight-read latency floor
        return min(4, max(base_tp, 4))
    return base_tp
