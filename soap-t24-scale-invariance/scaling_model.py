"""70B+ and 405B Hardware Memory, FLOP, and Wall-Clock Scaling Model for SOAP x T24."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ModelConfig:
    name: str
    num_layers: int
    d_model: int
    d_ff: int
    num_kv_heads: int
    num_q_heads: int
    param_billions: float

    @property
    def d_kv(self) -> int:
        return (self.d_model // self.num_q_heads) * self.num_kv_heads

    def linear_layer_shapes(self) -> list[tuple[int, int]]:
        """Return (out_dim, in_dim) for all 7 SwiGLU + GQA linear layers per block."""
        d = self.d_model
        df = self.d_ff
        dkv = self.d_kv
        return [
            (d, d),      # W_q
            (dkv, d),    # W_k
            (dkv, d),    # W_v
            (d, d),      # W_o
            (df, d),     # W_gate
            (df, d),     # W_up
            (d, df),     # W_down
        ]


@dataclass(frozen=True)
class GPUSpec:
    name: str
    hbm_gib: float
    dense_fp16_tflops: float
    sparse_24_fp16_tflops: float
    hbm_bw_tb_s: float
    fp32_tflops: float
    dense_mfu: float = 0.54
    sparse_24_mfu: float = 0.495  # slightly lower utilization on 2:4 Sparse TC


LLAMA3_70B = ModelConfig(
    name="Llama-3-70B",
    num_layers=80,
    d_model=8192,
    d_ff=28672,
    num_kv_heads=8,
    num_q_heads=64,
    param_billions=70.6,
)

LLAMA3_405B = ModelConfig(
    name="Llama-3-405B",
    num_layers=126,
    d_model=16384,
    d_ff=53248,
    num_kv_heads=8,
    num_q_heads=128,
    param_billions=405.0,
)

H100_SXM5 = GPUSpec(
    name="H100-SXM5-80GB",
    hbm_gib=80.0,
    dense_fp16_tflops=989.0,
    sparse_24_fp16_tflops=1979.0,
    hbm_bw_tb_s=3.35,
    fp32_tflops=67.0,
)

B200_SXM = GPUSpec(
    name="B200-SXM-192GB",
    hbm_gib=192.0,
    dense_fp16_tflops=2250.0,
    sparse_24_fp16_tflops=4500.0,
    hbm_bw_tb_s=8.0,
    fp32_tflops=90.0,
)


def kronecker_state_bytes(
    model: ModelConfig,
    block_size: int | None = 1024,
    bytes_per_elem: int = 4,
) -> int:
    """Total FP32 bytes for SOAP Kronecker factors (L, R, Q_L, Q_R) across all layers.

    Each factor side of dim D uses 2 matrices (covariance + eigenbasis):
      - Unblocked (`block_size=None`): 2 * D^2 elements
      - Blocked (`block_size=b`): 2 * ceil(D/b) * b^2 elements (exact O(D * b))
    """
    per_layer_elems = 0
    for m, n in model.linear_layer_shapes():
        for dim in (m, n):
            if block_size is None or dim <= block_size:
                per_layer_elems += 2 * dim * dim
            else:
                k = math.ceil(dim / block_size)
                per_layer_elems += 2 * k * block_size * block_size
    return model.num_layers * per_layer_elems * bytes_per_elem


def kronecker_eigh_flops(
    model: ModelConfig,
    block_size: int | None = 1024,
    eigh_const: float = 10.0,
) -> float:
    """Total FP32 FLOPs for one full-model SOAP eigendecomposition refresh.

    Symmetric tridiagonal + divide-and-conquer `eigh` costs ~10 * d^3 FLOPs per d x d matrix.
    """
    per_layer_flops = 0.0
    for m, n in model.linear_layer_shapes():
        for dim in (m, n):
            if block_size is None or dim <= block_size:
                per_layer_flops += eigh_const * (dim ** 3)
            else:
                k = math.ceil(dim / block_size)
                per_layer_flops += eigh_const * k * (block_size ** 3)
    return model.num_layers * per_layer_flops


def base_adamw_state_bytes(model: ModelConfig) -> int:
    """Standard mixed-precision AdamW memory: BF16 weights (2B) + BF16 grads (2B)
    + FP32 master weights (4B) + FP32 m (4B) + FP32 v (4B) = 16 B/param."""
    return int(model.param_billions * 1e9 * 16)


def memory_per_gpu_gib(
    model: ModelConfig,
    dp_sharding: int,
    block_size: int | None = 1024,
    activation_gib: float = 14.0,
) -> dict[str, float]:
    """Compute per-GPU HBM usage (GiB) under ZeRO-3 / FSDP sharding."""
    gib = 1024.0 ** 3
    base_total_gib = base_adamw_state_bytes(model) / gib
    kron_total_gib = kronecker_state_bytes(model, block_size=block_size) / gib
    base_per_gpu = base_total_gib / dp_sharding
    kron_per_gpu = kron_total_gib / dp_sharding
    total_per_gpu = base_per_gpu + kron_per_gpu + activation_gib
    return {
        "model": model.name,
        "block_size": float(block_size) if block_size is not None else -1.0,
        "dp_sharding": float(dp_sharding),
        "kron_total_gib": kron_total_gib,
        "base_per_gpu_gib": base_per_gpu,
        "kron_per_gpu_gib": kron_per_gpu,
        "activation_gib": activation_gib,
        "total_per_gpu_gib": total_per_gpu,
    }


def step_wallclock_and_speedup(
    model: ModelConfig,
    gpu: GPUSpec,
    num_gpus: int,
    global_batch_tokens: int,
    t_eff_refresh: float,
    block_size: int | None = 1024,
    sparse_mode: str = "dd_t24",
    dense_warmup_frac: float = 0.20,
    repack_fraction: float = 0.002,
    non_gemm_frac: float = 0.12,
    soap_conv_speedup: float = 1.65,
) -> dict[str, float]:
    """Compute per-step wall-clock, amortized eigh overhead, and joint speedup.

    3-GEMM split in Transformer training: Fprop (1/3), Dgrad (1/3), Wgrad (1/3).
      - dense: all 3 GEMMs dense -> 1.00x GEMM speedup
      - fwd_only_24: Fprop 2:4 sparse, Dgrad+Wgrad dense -> 6/5 = 1.20x ideal ceiling
      - exact_t24: Fprop + Dgrad 2:4 sparse, Wgrad dense -> 3/2 = 1.50x ideal ceiling
      - dd_t24: dense_warmup_frac dense + (1 - dense_warmup_frac) exact_t24
    """
    # 6 * N * T FLOPs per dense training step
    dense_gemm_flops = 6.0 * (model.param_billions * 1e9) * global_batch_tokens
    cluster_dense_tflops = num_gpus * gpu.dense_fp16_tflops * gpu.dense_mfu
    cluster_sparse_tflops = num_gpus * gpu.sparse_24_fp16_tflops * gpu.sparse_24_mfu

    t_dense_gemm = dense_gemm_flops / (cluster_dense_tflops * 1e12)
    t_non_gemm = t_dense_gemm * (non_gemm_frac / (1.0 - non_gemm_frac))
    t_dense_step = t_dense_gemm + t_non_gemm

    # Sparse GEMM time
    if sparse_mode == "dense":
        t_sparse_gemm = t_dense_gemm
        repack_tax = 0.0
    elif sparse_mode == "fwd_only_24":
        # 1/3 sparse, 2/3 dense
        t_sparse_gemm = (1.0 / 3.0) * (dense_gemm_flops / (cluster_sparse_tflops * 1e12)) + (2.0 / 3.0) * t_dense_gemm
        repack_tax = 0.035 * t_dense_step  # per-step un-damped repack overhead
    elif sparse_mode == "exact_t24":
        # 2/3 sparse (Fprop + Dgrad), 1/3 dense (Wgrad)
        t_sparse_gemm = (2.0 / 3.0) * (dense_gemm_flops / (cluster_sparse_tflops * 1e12)) + (1.0 / 3.0) * t_dense_gemm
        repack_tax = repack_fraction * t_dense_step
    elif sparse_mode == "dd_t24":
        t_t24_gemm = (2.0 / 3.0) * (dense_gemm_flops / (cluster_sparse_tflops * 1e12)) + (1.0 / 3.0) * t_dense_gemm
        t_sparse_gemm = dense_warmup_frac * t_dense_gemm + (1.0 - dense_warmup_frac) * t_t24_gemm
        repack_tax = (1.0 - dense_warmup_frac) * repack_fraction * t_dense_step
    else:
        raise ValueError(f"Unknown sparse_mode: {sparse_mode}")

    # Amortized eigh refresh time (distributed across DP/FSDP ranks)
    eigh_flops = kronecker_eigh_flops(model, block_size=block_size)
    # Conservative 40% efficiency on FP32 symmetric eigh across cluster
    cluster_fp32_tflops = num_gpus * gpu.fp32_tflops * 0.40
    t_single_refresh = eigh_flops / (cluster_fp32_tflops * 1e12)
    t_amortized_refresh = t_single_refresh / max(t_eff_refresh, 1.0)

    t_step_total = t_sparse_gemm + t_non_gemm + repack_tax + t_amortized_refresh
    hw_step_speedup = t_dense_step / t_step_total
    refresh_overhead_pct = 100.0 * t_amortized_refresh / t_step_total
    joint_wallclock_speedup = hw_step_speedup * soap_conv_speedup

    return {
        "t_dense_step_s": t_dense_step,
        "t_step_total_s": t_step_total,
        "t_single_refresh_s": t_single_refresh,
        "t_amortized_refresh_s": t_amortized_refresh,
        "refresh_overhead_pct": refresh_overhead_pct,
        "hw_step_speedup": hw_step_speedup,
        "soap_conv_speedup": soap_conv_speedup,
        "joint_wallclock_speedup": joint_wallclock_speedup,
    }
