"""Hardware roofline and exact 3-GEMM Amdahl model for H100-SXM5 & B200-SXM.

Models:
- Dense FP16/BF16 Tensor Core baseline (Fprop + Dgrad + Wgrad)
- Forward-only 2:4 SR-STE (1/3 GEMMs sparse, <= 1.20x ideal ceiling)
- Transposable 2:4 (Fprop + Dgrad = 2/3 GEMMs sparse, <= 1.50x ideal ceiling)
- ExactT24-HystSTE & Delayed-Dense-to-T24 (amortized mask/repack tax via low flip rate)
- Full 3-GEMM 2:4 (Fprop + Dgrad + 2:4-sparse Wgrad, <= 2.00x ideal ceiling)
- Unstructured RigL (CSR/COO SpMM on H100/B200 vs dense Tensor Cores; crossover s* > 85%)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class GPUSpec:
    name: str
    dense_tc_tflops: float      # FP16/BF16 dense Tensor Core peak (TFLOP/s)
    sparse_24_tc_tflops: float  # FP16/BF16 2:4 Sparse Tensor Core peak (TFLOP/s)
    hbm_bw_tb_s: float          # HBM3 / HBM3e peak bandwidth (TB/s)
    simt_spmm_tflops: float     # Effective unstructured CSR/COO SpMM peak (TFLOP/s)
    tc_util_dense: float = 0.72 # Sustained cuBLAS GEMM utilization on large LLM shapes
    tc_util_24: float = 0.66    # Sustained cuSPARSELt 2:4 utilization (metadata + scheduling)


H100_SXM5 = GPUSpec(
    name="H100-SXM5",
    dense_tc_tflops=989.0,
    sparse_24_tc_tflops=1979.0,
    hbm_bw_tb_s=3.35,
    simt_spmm_tflops=67.0,
)

B200_SXM = GPUSpec(
    name="B200-SXM",
    dense_tc_tflops=2250.0,
    sparse_24_tc_tflops=4500.0,
    hbm_bw_tb_s=8.00,
    simt_spmm_tflops=135.0,
)


def ideal_amdahl_3gemm_speedup(num_sparse_gemms: int) -> float:
    """Exact zero-overhead Amdahl speedup for accelerating k in {0, 1, 2, 3} of 3 equal GEMMs by 2x."""
    if num_sparse_gemms not in (0, 1, 2, 3):
        raise ValueError("num_sparse_gemms must be in {0, 1, 2, 3}")
    time_frac = (num_sparse_gemms * 0.5 + (3 - num_sparse_gemms) * 1.0) / 3.0
    return 1.0 / time_frac


def gemm_time_ms(
    M: int,
    N: int,
    K: int,
    gpu: GPUSpec,
    mode: str = "dense",
    bytes_per_elem: int = 2,
    sparsity: float = 0.0,
) -> float:
    """Roofline time (ms) for a single (M, K) x (K, N) GEMM.

    Modes:
      - 'dense': Dense FP16/BF16 Tensor Core GEMM
      - 'sparse_24': 2:4 Sparse Tensor Core GEMM (2:4 weight is 9/16 bytes of dense: 8/16 vals + 1/16 meta)
      - 'unstructured_csr': Unstructured CSR SpMM (2B val + 4B col_idx = 6B/nz, indirect gather penalty)
    """
    flops = 2.0 * M * N * K
    if mode == "dense":
        eff_tflops = gpu.dense_tc_tflops * gpu.tc_util_dense
        bytes_moved = bytes_per_elem * (M * K + K * N + M * N)
        t_compute = flops / (eff_tflops * 1e12)
        t_mem = bytes_moved / (gpu.hbm_bw_tb_s * 1e12)
        return max(t_compute, t_mem) * 1e3

    if mode == "sparse_24":
        eff_tflops = gpu.sparse_24_tc_tflops * gpu.tc_util_24
        # Sparse weight tensor (K x N) uses 0.5 * bytes_per_elem for values + 0.125 bytes (1 bit/elem) metadata
        # For FP16 (2 bytes/elem): (1.0 + 0.125) / 2.0 = 9/16 = 0.5625x of dense weight bytes
        sparse_w_bytes = (0.5 * bytes_per_elem + 0.125) * (K * N)
        bytes_moved = bytes_per_elem * (M * K + M * N) + sparse_w_bytes
        t_compute = flops / (eff_tflops * 1e12)
        t_mem = bytes_moved / (gpu.hbm_bw_tb_s * 1e12)
        return max(t_compute, t_mem) * 1e3

    if mode == "unstructured_csr":
        density = max(1e-6, 1.0 - sparsity)
        eff_flops = flops * density
        # Unstructured CSR SpMM cannot use dense Tensor Cores efficiently; executes on SIMT / sparse MMA
        # with ~2.2x indirect activation gather bandwidth amplification + 6 bytes/nnz (FP16 val + INT32 col)
        nnz_w = density * K * N
        bytes_moved = (
            6.0 * nnz_w
            + 4.0 * (N + 1)  # row pointers
            + 2.2 * bytes_per_elem * M * K * min(1.0, density * 4.0)
            + bytes_per_elem * M * N
        )
        # Sustained unstructured SpMM efficiency is ~55% of SIMT peak due to warp divergence & coalescing loss
        t_compute = eff_flops / (gpu.simt_spmm_tflops * 0.55 * 1e12)
        t_mem = bytes_moved / (gpu.hbm_bw_tb_s * 0.70 * 1e12)
        return max(t_compute, t_mem) * 1e3

    raise ValueError(f"Unknown GEMM mode: {mode}")


def mask_repack_overhead_ms(
    N: int,
    K: int,
    gpu: GPUSpec,
    repack_interval: int = 1,
    bidirectional: bool = False,
) -> float:
    """HBM-bound time (ms) to compute 2:4 mask and pack values + 2-bit metadata.

    Reads FP32 master weights (4B) + writes packed 2:4 FP16+meta (1.125B); if bidirectional
    (transposable 2:4), packs both row-major W_24 and transposed W_24^T (2 * 1.125B).
    Amortized by `repack_interval` when hysteresis/delayed mask updates skip repacking.
    """
    write_factor = 2.25 if bidirectional else 1.125
    bytes_moved = (4.0 + write_factor) * (N * K)
    # Elementwise/blockwise kernel achieves ~75% of HBM bandwidth
    t_ms = (bytes_moved / (gpu.hbm_bw_tb_s * 0.75 * 1e12)) * 1e3
    return t_ms / max(1, repack_interval)


def training_step_roofline(
    B_tokens: int,
    D_in: int,
    D_out: int,
    gpu: GPUSpec,
    non_gemm_frac: float = 0.12,
    rigl_delta_t: int = 20,
) -> Dict[str, Dict[str, float]]:
    """Compute realistic 3-GEMM training step times and net speedups on `gpu`.

    Linear layer Y = X W^T with X: (B_tokens, D_in), W: (D_out, D_in), Y: (B_tokens, D_out).
    - Fprop: (B_tokens, D_in) x (D_in, D_out)
    - Dgrad: (B_tokens, D_out) x (D_out, D_in)
    - Wgrad: (D_out, B_tokens) x (B_tokens, D_in)
    """
    t_fprop_dense = gemm_time_ms(B_tokens, D_out, D_in, gpu, "dense")
    t_dgrad_dense = gemm_time_ms(B_tokens, D_in, D_out, gpu, "dense")
    t_wgrad_dense = gemm_time_ms(D_out, D_in, B_tokens, gpu, "dense")
    t_gemm_dense = t_fprop_dense + t_dgrad_dense + t_wgrad_dense
    t_other = t_gemm_dense * (non_gemm_frac / (1.0 - non_gemm_frac))
    t_dense_total = t_gemm_dense + t_other

    t_fprop_24 = gemm_time_ms(B_tokens, D_out, D_in, gpu, "sparse_24")
    t_dgrad_24 = gemm_time_ms(B_tokens, D_in, D_out, gpu, "sparse_24")
    t_wgrad_24 = gemm_time_ms(D_out, D_in, B_tokens, gpu, "sparse_24")

    # 1. Forward-only 2:4 SR-STE (repack every step)
    t_fwd24_repack = mask_repack_overhead_ms(D_out, D_in, gpu, repack_interval=1, bidirectional=False)
    t_fwd24 = t_fprop_24 + t_dgrad_dense + t_wgrad_dense + t_fwd24_repack + t_other

    # 2. Naive Transposable 2:4 (repack every step due to high mask thrashing)
    t_t24_repack_1 = mask_repack_overhead_ms(D_out, D_in, gpu, repack_interval=1, bidirectional=True)
    t_t24_naive = t_fprop_24 + t_dgrad_24 + t_wgrad_dense + t_t24_repack_1 + t_other

    # 3. ExactT24-HystSTE (hysteresis stabilizes mask -> repack amortized every 8 steps)
    t_t24_repack_hyst = mask_repack_overhead_ms(D_out, D_in, gpu, repack_interval=8, bidirectional=True)
    t_t24_hyst = t_fprop_24 + t_dgrad_24 + t_wgrad_dense + t_t24_repack_hyst + t_other

    # 4. Delayed-Dense-to-T24 Curriculum (20% dense warmup + 80% ExactT24-HystSTE)
    t_dd_t24 = 0.20 * t_dense_total + 0.80 * t_t24_hyst

    # 5. Full 3-GEMM 2:4 (if Wgrad activations/grads also 2:4 sparse; upper bound reference)
    t_3gemm_24 = t_fprop_24 + t_dgrad_24 + t_wgrad_24 + t_t24_repack_hyst + t_other

    results: Dict[str, Dict[str, float]] = {
        "dense_fp16": {
            "step_ms": t_dense_total,
            "speedup": 1.0,
            "ideal_amdahl_ceiling": 1.0,
        },
        "fwd_only_24_srste": {
            "step_ms": t_fwd24,
            "speedup": t_dense_total / t_fwd24,
            "ideal_amdahl_ceiling": ideal_amdahl_3gemm_speedup(1),
        },
        "transposable_24_naive": {
            "step_ms": t_t24_naive,
            "speedup": t_dense_total / t_t24_naive,
            "ideal_amdahl_ceiling": ideal_amdahl_3gemm_speedup(2),
        },
        "exact_t24_hyst_ste": {
            "step_ms": t_t24_hyst,
            "speedup": t_dense_total / t_t24_hyst,
            "ideal_amdahl_ceiling": ideal_amdahl_3gemm_speedup(2),
        },
        "delayed_dense_to_t24": {
            "step_ms": t_dd_t24,
            "speedup": t_dense_total / t_dd_t24,
            "ideal_amdahl_ceiling": 1.0 / (0.20 * 1.0 + 0.80 * (2.0 / 3.0)),
        },
        "full_3gemm_24_upper_bound": {
            "step_ms": t_3gemm_24,
            "speedup": t_dense_total / t_3gemm_24,
            "ideal_amdahl_ceiling": ideal_amdahl_3gemm_speedup(3),
        },
    }

    # 6. Unstructured RigL at 50%, 75%, 90%, 95% sparsity
    # Note: RigL requires dense gradient computation for regrow every `rigl_delta_t` steps!
    for sp in (0.50, 0.75, 0.90, 0.95):
        t_fp_sp = gemm_time_ms(B_tokens, D_out, D_in, gpu, "unstructured_csr", sparsity=sp)
        t_dg_sp = gemm_time_ms(B_tokens, D_in, D_out, gpu, "unstructured_csr", sparsity=sp)
        # Wgrad only computes active entries (sparse output SDDMM) except dense Wgrad every delta_t steps
        t_wg_sp = gemm_time_ms(D_out, D_in, B_tokens, gpu, "unstructured_csr", sparsity=sp)
        t_wg_eff = ((rigl_delta_t - 1) * t_wg_sp + t_wgrad_dense) / rigl_delta_t
        t_rigl = t_fp_sp + t_dg_sp + t_wg_eff + t_other
        key = f"rigl_unstructured_{int(round(sp * 100))}"
        results[key] = {
            "step_ms": t_rigl,
            "speedup": t_dense_total / t_rigl,
            "ideal_amdahl_ceiling": 1.0 / (1.0 - sp),
        }

    return results


def unstructured_rigl_crossover_sparsity(
    B_tokens: int,
    D_in: int,
    D_out: int,
    gpu: GPUSpec,
    non_gemm_frac: float = 0.12,
    rigl_delta_t: int = 20,
) -> float:
    """Binary-search the exact sparsity s* where unstructured RigL reaches 1.0x vs dense Tensor Cores."""
    lo, hi = 0.50, 0.999
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        t_fp_d = gemm_time_ms(B_tokens, D_out, D_in, gpu, "dense")
        t_dg_d = gemm_time_ms(B_tokens, D_in, D_out, gpu, "dense")
        t_wg_d = gemm_time_ms(D_out, D_in, B_tokens, gpu, "dense")
        t_dense = t_fp_d + t_dg_d + t_wg_d

        t_fp_s = gemm_time_ms(B_tokens, D_out, D_in, gpu, "unstructured_csr", sparsity=mid)
        t_dg_s = gemm_time_ms(B_tokens, D_in, D_out, gpu, "unstructured_csr", sparsity=mid)
        t_wg_s = gemm_time_ms(D_out, D_in, B_tokens, gpu, "unstructured_csr", sparsity=mid)
        t_wg_eff = ((rigl_delta_t - 1) * t_wg_s + t_wg_d) / rigl_delta_t
        t_sp = t_fp_s + t_dg_s + t_wg_eff

        if t_sp <= t_dense:
            hi = mid
        else:
            lo = mid
    return hi


def roofline_sweep_summary(
    B_tokens: int = 4096, D_in: int = 4096, D_out: int = 4096
) -> Dict[str, Dict]:
    """Return full roofline results for H100-SXM5 and B200-SXM."""
    out: Dict[str, Dict] = {}
    for gpu in (H100_SXM5, B200_SXM):
        table = training_step_roofline(B_tokens, D_in, D_out, gpu)
        s_star = unstructured_rigl_crossover_sparsity(B_tokens, D_in, D_out, gpu)
        out[gpu.name] = {
            "shape": {"B_tokens": B_tokens, "D_in": D_in, "D_out": D_out},
            "rigl_crossover_sparsity": s_star,
            "regimes": table,
        }
    return out
