"""Hardware rooflines, Llama-3 base model specs, LoRA adapter cost models, and Zipf traffic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class GPUProfile:
    name: str
    hbm_capacity_gb: float
    hbm_bw_gb_s: float
    bf16_tflops: float
    fp8_tflops: float
    pcie_bw_gb_s: float          # Effective unidirectional H2D PCIe Gen5 bandwidth
    kernel_launch_us: float      # Per-kernel launch overhead (microseconds)
    swap_fixed_us: float         # Fixed DMA setup overhead per adapter transfer (us)

    @property
    def ridge_bf16_flops_per_byte(self) -> float:
        return (self.bf16_tflops * 1e12) / (self.hbm_bw_gb_s * 1e9)

    @property
    def ridge_fp8_flops_per_byte(self) -> float:
        return (self.fp8_tflops * 1e12) / (self.hbm_bw_gb_s * 1e9)


H100_SXM5 = GPUProfile(
    name="H100-SXM5-80GB",
    hbm_capacity_gb=80.0,
    hbm_bw_gb_s=3350.0,
    bf16_tflops=989.0,
    fp8_tflops=1979.0,
    pcie_bw_gb_s=50.0,       # PCIe Gen5 x16 effective (~50 GB/s of 64 GB/s theoretical)
    kernel_launch_us=6.0,
    swap_fixed_us=45.0,
)

B200_SXM = GPUProfile(
    name="B200-SXM-192GB",
    hbm_capacity_gb=192.0,
    hbm_bw_gb_s=8000.0,
    bf16_tflops=2250.0,
    fp8_tflops=4500.0,
    pcie_bw_gb_s=64.0,       # Effective H2D transfer over PCIe5 / host link
    kernel_launch_us=5.0,
    swap_fixed_us=40.0,
)

GPU_PROFILES: Dict[str, GPUProfile] = {
    "H100": H100_SXM5,
    "B200": B200_SXM,
}


@dataclass(frozen=True)
class ModelProfile:
    name: str
    num_layers: int
    d_model: int
    d_ff: int
    num_heads: int
    num_kv_heads: int
    vocab_size: int
    base_params_billions: float

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    def base_weight_bytes(self, dtype_bytes: int = 2) -> int:
        return int(round(self.base_params_billions * 1e9)) * dtype_bytes

    def base_weight_gb(self, dtype_bytes: int = 2) -> float:
        return self.base_weight_bytes(dtype_bytes) / 1e9

    def lora_projection_shapes(self) -> List[Tuple[int, int]]:
        """All 7 linear projections per transformer layer: Q, K, V, O, Gate, Up, Down."""
        d = self.d_model
        dkv = self.kv_dim
        dff = self.d_ff
        return [
            (d, d),      # W_q
            (d, dkv),    # W_k
            (d, dkv),    # W_v
            (d, d),      # W_o
            (d, dff),    # W_gate
            (d, dff),    # W_up
            (dff, d),    # W_down
        ]

    def lora_params_per_layer(self, rank: int) -> int:
        return sum(rank * (d_in + d_out) for d_in, d_out in self.lora_projection_shapes())

    def lora_total_params(self, rank: int) -> int:
        return self.num_layers * self.lora_params_per_layer(rank)

    def lora_bytes(self, rank: int, dtype_bytes: int = 2) -> int:
        return self.lora_total_params(rank) * dtype_bytes

    def lora_mb(self, rank: int, dtype_bytes: int = 2) -> float:
        return self.lora_bytes(rank, dtype_bytes) / 1e6

    def lora_flops_per_token(self, rank: int) -> int:
        """Exact FLOPs (2 * MACs) for x -> (x A^T) B^T across all layers and 7 projections."""
        # For projection (d_in, d_out) with rank r:
        #   h = x A^T : 2 * d_in * r
        #   y = h B^T : 2 * r * d_out
        #   total     = 2 * r * (d_in + d_out)
        return 2 * self.lora_total_params(rank)

    def base_linear_flops_per_token(self) -> int:
        """Exact FLOPs for base linear projections per token across all layers."""
        per_layer = sum(2 * d_in * d_out for d_in, d_out in self.lora_projection_shapes())
        return self.num_layers * per_layer


LLAMA3_8B = ModelProfile(
    name="Llama-3-8B",
    num_layers=32,
    d_model=4096,
    d_ff=14336,
    num_heads=32,
    num_kv_heads=8,
    vocab_size=128256,
    base_params_billions=8.03,
)

LLAMA3_70B = ModelProfile(
    name="Llama-3-70B",
    num_layers=80,
    d_model=8192,
    d_ff=28672,
    num_heads=64,
    num_kv_heads=8,
    vocab_size=128256,
    base_params_billions=70.55,
)

MODEL_PROFILES: Dict[str, ModelProfile] = {
    "Llama-3-8B": LLAMA3_8B,
    "Llama-3-70B": LLAMA3_70B,
}


def lora_arithmetic_intensity(
    model: ModelProfile,
    rank: int,
    adapter_batch_size: int,
    dtype_bytes: int = 2,
) -> float:
    """Exact arithmetic intensity (FLOPs / byte) of a batched LoRA BGMV/MBGMM step.

    For a single adapter serving `B` tokens:
      FLOPs = 2 * B * P_lora
      Bytes = P_lora * dtype_bytes  (weights read once)
            + B * sum_layers(sum_proj(d_in + 2*r + d_out)) * dtype_bytes (activations)
    """
    b = max(1, adapter_batch_size)
    p_lora = model.lora_total_params(rank)
    flops = 2.0 * b * p_lora
    weight_bytes = float(p_lora * dtype_bytes)
    act_elems_per_layer = sum(d_in + 2 * rank + d_out for d_in, d_out in model.lora_projection_shapes())
    act_bytes = float(b * model.num_layers * act_elems_per_layer * dtype_bytes)
    return flops / (weight_bytes + act_bytes)


def lora_step_time_ms(
    gpu: GPUProfile,
    model: ModelProfile,
    rank: int,
    adapter_batch_size: int,
    dtype_bytes: int = 2,
    launch_count: int = 1,
) -> float:
    """Roofline execution time (ms) for one adapter's LoRA computation across all layers."""
    b = max(1, adapter_batch_size)
    p_lora = model.lora_total_params(rank)
    flops = 2.0 * b * p_lora
    weight_bytes = float(p_lora * dtype_bytes)
    act_elems_per_layer = sum(d_in + 2 * rank + d_out for d_in, d_out in model.lora_projection_shapes())
    act_bytes = float(b * model.num_layers * act_elems_per_layer * dtype_bytes)

    peak_flops_s = (gpu.bf16_tflops if dtype_bytes >= 2 else gpu.fp8_tflops) * 1e12
    mem_time_s = (weight_bytes + act_bytes) / (gpu.hbm_bw_gb_s * 1e9)
    compute_time_s = flops / peak_flops_s
    launch_time_s = launch_count * gpu.kernel_launch_us * 1e-6
    return (max(mem_time_s, compute_time_s) + launch_time_s) * 1e3


def base_step_time_ms(
    gpu: GPUProfile,
    model: ModelProfile,
    total_batch_size: int,
    dtype_bytes: int = 2,
) -> float:
    """Roofline execution time (ms) for the shared base model forward pass."""
    b = max(1, total_batch_size)
    flops = float(b * model.base_linear_flops_per_token())
    weight_bytes = float(model.base_weight_bytes(dtype_bytes))
    peak_flops_s = (gpu.bf16_tflops if dtype_bytes >= 2 else gpu.fp8_tflops) * 1e12
    mem_time_s = weight_bytes / (gpu.hbm_bw_gb_s * 1e9)
    compute_time_s = flops / peak_flops_s
    return max(mem_time_s, compute_time_s) * 1e3


def adapter_swap_time_ms(
    gpu: GPUProfile,
    model: ModelProfile,
    rank: int,
    dtype_bytes: int = 2,
) -> float:
    """PCIe H2D transfer latency (ms) to load one LoRA adapter from host DRAM to HBM."""
    size_bytes = model.lora_bytes(rank, dtype_bytes)
    transfer_s = size_bytes / (gpu.pcie_bw_gb_s * 1e9)
    return (transfer_s + gpu.swap_fixed_us * 1e-6) * 1e3


def zipf_probabilities(num_adapters: int, skew: float) -> np.ndarray:
    """Exact discrete Zipfian PMF over 0..A-1 with exponent s >= 0."""
    if num_adapters <= 0:
        raise ValueError("num_adapters must be positive")
    ranks = np.arange(1, num_adapters + 1, dtype=np.float64)
    if skew == 0.0:
        weights = np.ones(num_adapters, dtype=np.float64)
    else:
        weights = np.power(ranks, -skew)
    return weights / weights.sum()


def generate_heterogeneous_ranks(
    num_adapters: int,
    rank_choices: Sequence[int] = (8, 16, 32, 64),
    rank_probs: Sequence[float] = (0.45, 0.30, 0.15, 0.10),
    seed: int = 42,
) -> np.ndarray:
    """Deterministically assign heterogeneous LoRA ranks to A adapters."""
    rng = np.random.default_rng(seed)
    probs = np.asarray(rank_probs, dtype=np.float64)
    probs = probs / probs.sum()
    return rng.choice(np.asarray(rank_choices, dtype=np.int64), size=num_adapters, p=probs)


def merged_hbm_oom_threshold(
    gpu: GPUProfile,
    model: ModelProfile,
    dtype_bytes: int = 2,
    kv_reserve_gb: float = 8.0,
) -> Tuple[int, float]:
    """Return (max_adapters_before_oom, single_copy_gb) for weight-merged static LoRA."""
    usable_gb = max(0.0, gpu.hbm_capacity_gb - kv_reserve_gb)
    copy_gb = model.base_weight_gb(dtype_bytes)
    max_fit = int(usable_gb // copy_gb)
    return max_fit, copy_gb


def padding_waste_ratio(ranks: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Exact ratio of uniform-r_max zero-padded LoRA FLOPs/bytes to true unpadded cost."""
    r_max = float(np.max(ranks))
    if weights is None:
        mean_r = float(np.mean(ranks))
    else:
        mean_r = float(np.sum(ranks * weights) / np.sum(weights))
    return r_max / mean_r
