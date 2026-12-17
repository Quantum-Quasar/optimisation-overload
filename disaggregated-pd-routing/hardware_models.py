"""Hardware, model, interconnect, and roofline execution-time primitives for
Prefill-Decode (PD) disaggregation vs. colocated chunked-prefill modeling.

All formulas are deterministic, closed-form, and grounded in standard H100/B200
Tensor Core and HBM specifications alongside Llama-3.1-70B (GQA) and
DeepSeek-V3 (MLA) architectures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class GPUSpec:
    name: str
    hbm_gb: float
    hbm_bw_gbps: float          # Effective HBM bandwidth (GB/s)
    tflops_fp8: float           # Effective sustained FP8 Tensor Core TFLOP/s
    tflops_bf16: float          # Effective sustained BF16 Tensor Core TFLOP/s
    kernel_overhead_ms: float   # Per-iteration launch/sync floor (ms)

    def effective_tflops(self, dtype: str) -> float:
        return self.tflops_fp8 if dtype == "fp8" else self.tflops_bf16

    def ridge_tokens(self, dtype: str, bytes_per_weight: float) -> float:
        """Arithmetic intensity ridge point expressed in batch tokens.

        For a dense linear layer with W weights (2 FLOPs per weight per token),
        compute time = 2*W*B / F_eff and weight-read time = W*b_w / BW_hbm.
        Compute overtakes HBM weight-bandwidth at B_ridge = (b_w * F_eff) / (2 * BW_hbm).
        """
        f_eff = self.effective_tflops(dtype) * 1e12
        bw = self.hbm_bw_gbps * 1e9
        return (bytes_per_weight * f_eff) / (2.0 * bw)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    arch: str                   # "GQA" or "MLA"
    num_layers: int
    d_model: int
    n_q_heads: int
    n_kv_heads: int             # Used for GQA
    head_dim: int
    mla_latent_dim: int         # d_c + d_R for MLA (0 for GQA)
    total_params_b: float       # Total parameters in billions
    active_params_b: float      # Active parameters per token in billions
    weight_bytes_per_param: float  # e.g., 1.0 for FP8, 2.0 for BF16
    kv_bytes_per_elem: float       # e.g., 1.0 for FP8 KV, 2.0 for BF16 KV
    compute_dtype: str          # "fp8" or "bf16"

    @property
    def kv_bytes_per_token(self) -> int:
        """Exact KV cache footprint per token across all layers (bytes)."""
        if self.arch == "GQA":
            # 2 tensors (K, V) * num_layers * n_kv_heads * head_dim * kv_bytes_per_elem
            return int(2 * self.num_layers * self.n_kv_heads * self.head_dim * self.kv_bytes_per_elem)
        if self.arch == "MLA":
            # Compressed latent c_KV + decoupled RoPE key k_R per layer
            return int(self.num_layers * self.mla_latent_dim * self.kv_bytes_per_elem)
        raise ValueError(f"Unknown arch: {self.arch}")

    @property
    def weight_bytes(self) -> float:
        return self.total_params_b * 1e9 * self.weight_bytes_per_param

    @property
    def active_weight_bytes(self) -> float:
        return self.active_params_b * 1e9 * self.weight_bytes_per_param

    @property
    def attn_dim(self) -> int:
        return self.n_q_heads * self.head_dim


@dataclass(frozen=True)
class InterconnectSpec:
    name: str
    nominal_gbps: float         # Unidirectional nominal bandwidth in GB/s
    efficiency: float           # Effective payload utilization (e.g. 0.88-0.90)
    setup_latency_ms: float     # Per-transfer handshake / RDMA MR setup (ms)

    @property
    def effective_gbps(self) -> float:
        return self.nominal_gbps * self.efficiency


# ---------------------------------------------------------------------------
# Standard Hardware, Model, and Interconnect Presets
# ---------------------------------------------------------------------------

GPUS: Dict[str, GPUSpec] = {
    # Sustained serving throughput (~65% of 1979 FP8 / 989 BF16 dense datasheet peak)
    "H100": GPUSpec(
        name="H100-SXM-80GB",
        hbm_gb=80.0,
        hbm_bw_gbps=2850.0,     # ~85% of 3.35 TB/s peak
        tflops_fp8=1280.0,      # ~65% of 1979 TFLOP/s peak
        tflops_bf16=640.0,      # ~65% of 989 TFLOP/s peak
        kernel_overhead_ms=0.65,
    ),
    # B200-SXM-192GB (~2.25x H100 compute, ~2.4x HBM bandwidth)
    "B200": GPUSpec(
        name="B200-SXM-192GB",
        hbm_gb=192.0,
        hbm_bw_gbps=6800.0,     # ~85% of 8.0 TB/s peak
        tflops_fp8=2900.0,      # ~65% of 4500 TFLOP/s peak
        tflops_bf16=1450.0,     # ~65% of 2250 TFLOP/s peak
        kernel_overhead_ms=0.55,
    ),
}

MODELS: Dict[str, ModelSpec] = {
    "llama3_70b_gqa_bf16": ModelSpec(
        name="Llama-3.1-70B (GQA, BF16 KV)",
        arch="GQA",
        num_layers=80,
        d_model=8192,
        n_q_heads=64,
        n_kv_heads=8,
        head_dim=128,
        mla_latent_dim=0,
        total_params_b=70.0,
        active_params_b=70.0,
        weight_bytes_per_param=2.0,
        kv_bytes_per_elem=2.0,
        compute_dtype="bf16",
    ),
    "llama3_70b_gqa_fp8": ModelSpec(
        name="Llama-3.1-70B (GQA, FP8)",
        arch="GQA",
        num_layers=80,
        d_model=8192,
        n_q_heads=64,
        n_kv_heads=8,
        head_dim=128,
        mla_latent_dim=0,
        total_params_b=70.0,
        active_params_b=70.0,
        weight_bytes_per_param=1.0,
        kv_bytes_per_elem=1.0,
        compute_dtype="fp8",
    ),
    "deepseek_v3_mla_bf16": ModelSpec(
        name="DeepSeek-V3 (MLA, BF16 KV)",
        arch="MLA",
        num_layers=61,
        d_model=7168,
        n_q_heads=128,
        n_kv_heads=128,
        head_dim=128,
        mla_latent_dim=576,     # d_c=512 + d_R=64
        total_params_b=671.0,
        active_params_b=37.0,
        weight_bytes_per_param=1.0,
        kv_bytes_per_elem=2.0,
        compute_dtype="fp8",
    ),
    "deepseek_v3_mla_fp8": ModelSpec(
        name="DeepSeek-V3 (MLA, FP8 KV)",
        arch="MLA",
        num_layers=61,
        d_model=7168,
        n_q_heads=128,
        n_kv_heads=128,
        head_dim=128,
        mla_latent_dim=576,
        total_params_b=671.0,
        active_params_b=37.0,
        weight_bytes_per_param=1.0,
        kv_bytes_per_elem=1.0,
        compute_dtype="fp8",
    ),
}

INTERCONNECTS: Dict[str, InterconnectSpec] = {
    "eth_100g": InterconnectSpec(
        name="100 Gbps Ethernet",
        nominal_gbps=12.5,      # 100 Gbps / 8
        efficiency=0.88,        # 11.0 GB/s effective
        setup_latency_ms=1.2,
    ),
    "ib_400g": InterconnectSpec(
        name="400 Gbps IB/RoCE",
        nominal_gbps=50.0,      # 400 Gbps / 8
        efficiency=0.90,        # 45.0 GB/s effective
        setup_latency_ms=0.35,
    ),
    "nvlink_900g": InterconnectSpec(
        name="900 GB/s NVLink",
        nominal_gbps=900.0,     # 900 GB/s NVLink 4.0 aggregate (450 unidir; 900 bidir / NVLink5)
        efficiency=0.88,        # 792.0 GB/s effective
        setup_latency_ms=0.05,
    ),
}


# ---------------------------------------------------------------------------
# Roofline Execution-Time Primitives
# ---------------------------------------------------------------------------

def replica_kv_capacity_tokens(gpu: GPUSpec, model: ModelSpec, tp: int, reserve_gb: float = 8.0) -> int:
    """Usable KV-cache token capacity per TP-sharded serving replica."""
    total_hbm_bytes = tp * gpu.hbm_gb * (1024 ** 3)
    usable_bytes = total_hbm_bytes - model.weight_bytes - tp * reserve_gb * (1024 ** 3)
    if usable_bytes <= 0:
        return 0
    return int(usable_bytes // model.kv_bytes_per_token)


def prefill_flops(model: ModelSpec, prompt_len: int, prefix_cached: int = 0) -> float:
    """Exact causal prefill FLOPs for computing (prompt_len - prefix_cached) new tokens
    attending over the full prefix up to prompt_len.

    GEMM FLOPs: 2 * P_act * L_new
    Causal Attention FLOPs (Q*K^T + A*V):
        For new tokens at positions [L_cached, L_in):
        avg attended keys = L_cached + L_new / 2
        FLOPs_attn = 4 * N_L * attn_dim * L_new * (L_cached + L_new / 2)
    """
    l_new = max(0, prompt_len - prefix_cached)
    if l_new == 0:
        return 0.0
    gemm = 2.0 * (model.active_params_b * 1e9) * l_new
    attn = 4.0 * model.num_layers * model.attn_dim * l_new * (prefix_cached + 0.5 * l_new)
    return gemm + attn


def prefill_time_s(
    gpu: GPUSpec,
    model: ModelSpec,
    tp: int,
    prompt_len: int,
    prefix_cached: int = 0,
    tp_eff: float = 0.92,
) -> float:
    """Single-request full prefill execution time (seconds) on a TP-sharded replica."""
    l_new = max(0, prompt_len - prefix_cached)
    if l_new == 0:
        return 0.0
    f_eff = tp * tp_eff * gpu.effective_tflops(model.compute_dtype) * 1e12
    bw_eff = tp * gpu.hbm_bw_gbps * 1e9

    t_comp = prefill_flops(model, prompt_len, prefix_cached) / f_eff
    # Memory traffic: model active weights + reading cached KV + writing new KV
    kv_bytes = (prefix_cached + l_new) * model.kv_bytes_per_token
    t_mem = (model.active_weight_bytes + kv_bytes) / bw_eff
    return max(t_comp, t_mem) + (gpu.kernel_overhead_ms * 1e-3)


def iteration_time_s(
    gpu: GPUSpec,
    model: ModelSpec,
    tp: int,
    decode_kv_tokens_sum: int,
    decode_batch_size: int,
    prefill_chunk_tokens: int,
    prefill_ctx_tokens_sum: int = 0,
    tp_eff: float = 0.92,
) -> float:
    """Roofline iteration time (seconds) for a continuous-batching step mixing:
      - `decode_batch_size` decode tokens (attending over `decode_kv_tokens_sum` total KV tokens)
      - `prefill_chunk_tokens` prefill tokens (attending over avg context `prefill_ctx_tokens_sum`)

    Captures both:
      1. Tensor-Core starvation when `decode_batch_size + prefill_chunk_tokens < B_ridge`
         (weight-read HBM bandwidth dominates; tiny chunks C <= 128 pay full weight read per chunk).
      2. Compute saturation / ITL inflation when `prefill_chunk_tokens` is large (e.g. C = 2048).
    """
    total_tokens = decode_batch_size + prefill_chunk_tokens
    if total_tokens == 0:
        return 0.0

    f_eff = tp * tp_eff * gpu.effective_tflops(model.compute_dtype) * 1e12
    bw_eff = tp * gpu.hbm_bw_gbps * 1e9

    # GEMM FLOPs for all active tokens in the ragged batch
    gemm_flops = 2.0 * (model.active_params_b * 1e9) * total_tokens
    # Attention FLOPs: decode (4 * N_L * attn_dim * sum_kv) + prefill chunk (4 * N_L * attn_dim * ctx_sum)
    attn_flops = 4.0 * model.num_layers * model.attn_dim * (decode_kv_tokens_sum + prefill_ctx_tokens_sum)
    t_comp = (gemm_flops + attn_flops) / f_eff

    # HBM traffic: read active weights once per iteration + read decode KV + read/write prefill KV
    kv_read_bytes = decode_kv_tokens_sum * model.kv_bytes_per_token
    # Prefill chunk reads its prefix KV (approximate as chunk + prefix read once per chunk)
    prefill_kv_bytes = prefill_chunk_tokens * model.kv_bytes_per_token
    t_mem = (model.active_weight_bytes + kv_read_bytes + prefill_kv_bytes) / bw_eff

    # TP AllReduce communication overhead scales mildly with tp > 1
    tp_comm_s = (0.00025 * (tp - 1)) if tp > 1 else 0.0
    return max(t_comp, t_mem) + (gpu.kernel_overhead_ms * 1e-3) + tp_comm_s
