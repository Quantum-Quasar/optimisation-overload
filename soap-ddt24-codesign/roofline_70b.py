"""70B+ Horizon Analytical Memory & Wall-Clock Roofline Model (H100-SXM5 & B200-SXM)
for Novel Algorithm 2: Block1024-CoDesign-70B (Block-1024 SparsityAware-AdaSOAP-T24).

Models Llama-3-70B (L=80, d=8192, d_ff=28672, GQA 64/8) as well as 8B and 405B horizons.
Computes:
1. Exact weight & 2:4 compressed storage (exact 9/16 BF16 factor for active 2:4 copy).
2. Optimizer state memory: AdamW vs Block-1024 SOAP vs Unblocked SOAP.
3. Per-step 3-GEMM + amortized eigh + repack wall-clock time on H100-SXM5 & B200-SXM.
4. Multiplicative convergence x hardware throughput composition:
     S_total = (S_opt * S_hw) / (1 + eps_eigh * S_hw).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: int
    d_model: int
    d_ff: int
    n_heads: int
    n_kv_heads: int

    @property
    def d_kv(self) -> int:
        return (self.d_model // self.n_heads) * self.n_kv_heads

    def linear_shapes_per_layer(self) -> list[tuple[int, int]]:
        """Return (out_dim, in_dim) for all 7 SwiGLU+GQA Transformer linear projections."""
        d = self.d_model
        dkv = self.d_kv
        dff = self.d_ff
        return [
            (d, d),        # W_Q
            (dkv, d),      # W_K
            (dkv, d),      # W_V
            (d, d),        # W_O
            (dff, d),      # W_gate
            (dff, d),      # W_up
            (d, dff),      # W_down
        ]

    def total_linear_params(self) -> int:
        per_layer = sum(m * n for m, n in self.linear_shapes_per_layer())
        return self.layers * per_layer


@dataclass(frozen=True)
class GPUSpec:
    name: str
    dense_bf16_tflops: float      # Peak dense BF16 Tensor Core TFLOP/s
    sparse_24_bf16_tflops: float  # Peak 2:4 Sparse BF16 Tensor Core TFLOP/s
    fp32_tflops: float            # Peak FP32 TFLOP/s (used for eigh)
    hbm_bw_tb_s: float            # HBM bandwidth TB/s
    hbm_cap_gb: float             # HBM capacity GB (decimal / GiB nominal)
    dense_util: float = 0.72      # Sustained GEMM utilization (dense)
    sparse_util: float = 0.66     # Sustained GEMM utilization (2:4 sparse)
    eigh_util: float = 0.35       # Sustained FP32 eigh utilization


LLAMA_8B = ModelSpec("Llama-3-8B", layers=32, d_model=4096, d_ff=14336, n_heads=32, n_kv_heads=8)
LLAMA_70B = ModelSpec("Llama-3-70B", layers=80, d_model=8192, d_ff=28672, n_heads=64, n_kv_heads=8)
LLAMA_405B = ModelSpec("Llama-3-405B", layers=126, d_model=16384, d_ff=53248, n_heads=128, n_kv_heads=8)

H100_SXM5 = GPUSpec(
    name="H100-SXM5-80GB",
    dense_bf16_tflops=989.0,
    sparse_24_bf16_tflops=1979.0,
    fp32_tflops=67.0,
    hbm_bw_tb_s=3.35,
    hbm_cap_gb=80.0,
)

B200_SXM = GPUSpec(
    name="B200-SXM-192GB",
    dense_bf16_tflops=2250.0,
    sparse_24_bf16_tflops=4500.0,
    fp32_tflops=90.0,
    hbm_bw_tb_s=8.0,
    hbm_cap_gb=192.0,
)


def kronecker_state_and_eigh_flops(
    model: ModelSpec,
    max_precond_dim: int | None = 1024,
) -> dict:
    """Compute exact Kronecker preconditioner state (L, R, Q_L, Q_R in FP32 = 4B each)
    and full-model eigh FLOPs (using 26/3 * b^3 FLOPs per symmetric bxb eigh).
    """
    total_elems_kronecker = 0
    total_eigh_flops = 0.0

    for m, n in model.linear_shapes_per_layer():
        for dim in (m, n):
            if max_precond_dim is None or dim <= max_precond_dim:
                k_blocks = 1
                b = dim
            else:
                # Partition dim into k = ceil(dim / max_precond_dim) blocks of size <= b
                k_blocks = (dim + max_precond_dim - 1) // max_precond_dim
                b = max_precond_dim
            # Store both covariance (L or R) and eigenbasis (Q_L or Q_R) in FP32 -> 2 * k * b^2 elements
            total_elems_kronecker += 2 * k_blocks * (b * b)
            # Symmetric eigendecomposition ~ (26/3) * b^3 FLOPs per block
            total_eigh_flops += k_blocks * (26.0 / 3.0) * (b ** 3)

    total_elems_kronecker *= model.layers
    total_eigh_flops *= model.layers
    kronecker_gb = total_elems_kronecker * 4.0 / 1e9  # FP32 = 4 bytes

    return {
        "kronecker_elements": int(total_elems_kronecker),
        "kronecker_gb": float(kronecker_gb),
        "eigh_tflops": float(total_eigh_flops / 1e12),
    }


def analyze_horizon(
    model: ModelSpec,
    gpu: GPUSpec,
    tokens_per_step: int = 4_194_304,  # 4M tokens global batch
    n_gpus: int = 64,
    warmup_frac: float = 0.20,
    t_eff_adafreq: float = 60.0,
    s_opt_soap_vs_adamw_t24: float = 2.0,
    non_gemm_frac: float = 0.12,
) -> dict:
    """Compute analytical memory and wall-clock comparison for a model horizon."""
    P = model.total_linear_params()
    # Standard mixed-precision AdamW memory:
    # FP32 master weights (4B) + FP32 m (4B) + FP32 v (4B) + BF16 grads (2B) + BF16 active weights (2B) = 16 B/param
    adamw_base_gb = (P * 14.0) / 1e9  # master + m + v + grads
    dense_active_w_gb = (P * 2.0) / 1e9
    # Exact 9/16 compression for 2:4 BF16 active weights (values + 2-bit indices)
    t24_active_w_gb = dense_active_w_gb * (9.0 / 16.0)

    unblocked = kronecker_state_and_eigh_flops(model, max_precond_dim=None)
    blocked = kronecker_state_and_eigh_flops(model, max_precond_dim=1024)

    # Total cluster training state (GB)
    mem_adamw_dense_gb = adamw_base_gb + dense_active_w_gb
    mem_adamw_t24_gb = adamw_base_gb + t24_active_w_gb
    mem_unblocked_soap_gb = adamw_base_gb + dense_active_w_gb + unblocked["kronecker_gb"]
    mem_block1024_soap_t24_gb = adamw_base_gb + t24_active_w_gb + blocked["kronecker_gb"]

    # Per-step 3-GEMM FLOPs: 6 * P * tokens_per_step (2*P*T each for Fprop, Dgrad, Wgrad)
    gemm_tflops_each = 2.0 * P * tokens_per_step / 1e12
    eff_dense_tflops = gpu.dense_bf16_tflops * gpu.dense_util * n_gpus
    eff_sparse_tflops = gpu.sparse_24_bf16_tflops * gpu.sparse_util * n_gpus

    t_gemm_dense = (3.0 * gemm_tflops_each) / eff_dense_tflops
    # Transposable 2:4 accelerates Fprop + Dgrad (2 of 3 GEMMs); Wgrad remains dense
    t_gemm_t24 = (2.0 * gemm_tflops_each) / eff_sparse_tflops + gemm_tflops_each / eff_dense_tflops

    # Non-GEMM time (attention, norms, comms) held constant as fraction of dense step
    t_non_gemm = t_gemm_dense * (non_gemm_frac / (1.0 - non_gemm_frac))

    # 2:4 mask repack HBM traffic (amortized by hysteresis: ~2% steps repack full weights)
    t_repack_naive = (2.0 * dense_active_w_gb) / (gpu.hbm_bw_tb_s * 1e3 * n_gpus)
    t_repack_hyst = 0.05 * t_repack_naive

    # eigh refresh time (distributed across n_gpus via ZeRO-1/DP sharding of layers/blocks)
    eff_fp32_tflops = gpu.fp32_tflops * gpu.eigh_util * n_gpus
    t_eigh_unblocked = unblocked["eigh_tflops"] / eff_fp32_tflops
    t_eigh_blocked = blocked["eigh_tflops"] / eff_fp32_tflops

    # Total step times (seconds)
    t_step_adamw_dense = t_gemm_dense + t_non_gemm
    t_step_t24_sparse = t_gemm_t24 + t_non_gemm + t_repack_hyst
    # DD-T24 curriculum: warmup_frac dense + (1 - warmup_frac) sparse
    t_step_adamw_ddt24 = warmup_frac * t_step_adamw_dense + (1.0 - warmup_frac) * t_step_t24_sparse

    # SparsityAware-AdaSOAP-T24 (Block-1024, amortized over T_eff_adafreq steps)
    t_eigh_amort_blocked = t_eigh_blocked / t_eff_adafreq
    t_step_codesign = t_step_adamw_ddt24 + t_eigh_amort_blocked

    # Unamortized T=1 Block-1024 SOAP + T24
    t_step_soap_t1 = t_step_adamw_ddt24 + t_eigh_blocked

    # Hardware step speedups vs AdamW-Dense
    s_hw_ddt24 = t_step_adamw_dense / t_step_adamw_ddt24
    s_hw_codesign = t_step_adamw_dense / t_step_codesign
    s_hw_soap_t1 = t_step_adamw_dense / t_step_soap_t1
    eps_eigh = t_eigh_amort_blocked / t_step_adamw_ddt24

    # Multiplicative time-to-quality speedup over AdamW-Dense & AdamW-T24
    s_total_vs_adamw_t24 = s_opt_soap_vs_adamw_t24 * (t_step_adamw_ddt24 / t_step_codesign)
    s_total_vs_adamw_dense = s_opt_soap_vs_adamw_t24 * s_hw_codesign

    return {
        "model": model.name,
        "gpu": gpu.name,
        "n_gpus": n_gpus,
        "linear_params_b": round(P / 1e9, 3),
        "memory_gb": {
            "adamw_dense": round(mem_adamw_dense_gb, 2),
            "adamw_t24": round(mem_adamw_t24_gb, 2),
            "unblocked_soap_kronecker_only": round(unblocked["kronecker_gb"], 2),
            "block1024_soap_kronecker_only": round(blocked["kronecker_gb"], 2),
            "unblocked_soap_total": round(mem_unblocked_soap_gb, 2),
            "block1024_codesign_total": round(mem_block1024_soap_t24_gb, 2),
            "kronecker_mem_reduction_x": round(unblocked["kronecker_gb"] / blocked["kronecker_gb"], 2),
            "kronecker_overhead_pct_of_adamw": round(100.0 * blocked["kronecker_gb"] / mem_adamw_dense_gb, 2),
            "per_gpu_codesign_gb": round(mem_block1024_soap_t24_gb / n_gpus, 2),
            "per_gpu_unblocked_gb": round(mem_unblocked_soap_gb / n_gpus, 2),
        },
        "eigh_compute": {
            "unblocked_eigh_tflops": round(unblocked["eigh_tflops"], 2),
            "block1024_eigh_tflops": round(blocked["eigh_tflops"], 4),
            "eigh_flop_reduction_x": round(unblocked["eigh_tflops"] / blocked["eigh_tflops"], 2),
            "t_eigh_unblocked_s": round(t_eigh_unblocked, 4),
            "t_eigh_blocked_s": round(t_eigh_blocked, 5),
            "amortized_eigh_overhead_pct": round(100.0 * eps_eigh, 4),
        },
        "step_wallclock_s": {
            "adamw_dense": round(t_step_adamw_dense, 4),
            "adamw_ddt24": round(t_step_adamw_ddt24, 4),
            "codesign_block1024": round(t_step_codesign, 4),
            "soap_t1_block1024": round(t_step_soap_t1, 4),
            "hw_speedup_ddt24_vs_dense": round(s_hw_ddt24, 4),
            "hw_speedup_codesign_vs_dense": round(s_hw_codesign, 4),
            "hw_speedup_soap_t1_vs_dense": round(s_hw_soap_t1, 4),
        },
        "composition": {
            "assumed_s_opt_vs_adamw_t24": s_opt_soap_vs_adamw_t24,
            "net_ttq_speedup_vs_adamw_t24": round(s_total_vs_adamw_t24, 4),
            "net_ttq_speedup_vs_adamw_dense": round(s_total_vs_adamw_dense, 4),
        },
    }


def run_70b_roofline_suite() -> dict:
    """Run full analytical roofline across 8B, 70B, 405B on H100-SXM5 and B200-SXM."""
    return {
        "llama_70b_h100_64gpu": analyze_horizon(LLAMA_70B, H100_SXM5, tokens_per_step=4_194_304, n_gpus=64),
        "llama_70b_b200_64gpu": analyze_horizon(LLAMA_70B, B200_SXM, tokens_per_step=4_194_304, n_gpus=64),
        "llama_8b_h100_8gpu": analyze_horizon(LLAMA_8B, H100_SXM5, tokens_per_step=1_048_576, n_gpus=8),
        "llama_405b_b200_256gpu": analyze_horizon(LLAMA_405B, B200_SXM, tokens_per_step=8_388_608, n_gpus=256),
    }
