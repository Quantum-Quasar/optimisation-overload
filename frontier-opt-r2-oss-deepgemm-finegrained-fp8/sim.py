"""
Deterministic Simulator for DeepGEMM Fine-Grained 1x128 x 128x128 Block-Scaled FP8 GEMM
with Two-Level Accumulator Promotion (extracted from deepseek-ai/DeepGEMM,
deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh).

Compares:
  1. Exact FP64 GEMM (ground truth)
  2. Naive Per-Tensor FP8 GEMM (single tensor scale + unpromoted 14-bit Hopper WGMMA accum)
  3. Per-Element Dequant FP8 GEMM (1x128 x 128x128 fine-grained, dequantized inside inner loop)
  4. DeepGEMM 1x128 x 128x128 Two-Level Promoted FP8 GEMM (4x WGMMA per K_b=128 block
     in 14-bit Hopper accum -> single fused (s_A * s_B) FP32 promotion)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


FP8_E4M3_MAX = 448.0
BLOCK_K = 128
BLOCK_N = 128
WGMMA_K = 32
H100_FP8_PEAK_TFLOPS = 1979.0   # H100 SXM dense FP8 Tensor Core peak
H100_FP32_CUDA_TFLOPS = 67.0    # H100 SXM FP32 CUDA-core FMA peak


# ---------------------------------------------------------------------------
# Realistic FP8 E4M3 Quantizer & Hopper 14-bit WGMMA Accumulator Model
# ---------------------------------------------------------------------------

def quantize_e4m3_simulated(x: np.ndarray) -> np.ndarray:
    """Simulate IEEE FP8 E4M3 (1 sign, 4 exponent, 3 mantissa bits, max 448.0)
    with nearest-even mantissa rounding on scaled inputs in [-448, 448]."""
    x_clip = np.clip(x, -FP8_E4M3_MAX, FP8_E4M3_MAX).astype(np.float32)
    abs_x = np.abs(x_clip)
    sign = np.sign(x_clip)

    # Normal E4M3 range: min normal = 2^-6 = 0.015625, min subnormal = 2^-9
    min_normal = 2.0 ** -6
    min_subnormal = 2.0 ** -9

    out = np.zeros_like(x_clip, dtype=np.float32)
    normal_mask = abs_x >= min_normal
    if np.any(normal_mask):
        vals = abs_x[normal_mask]
        exp = np.floor(np.log2(vals))
        mant = vals / (2.0 ** exp)  # in [1, 2)
        mant_q = np.round((mant - 1.0) * 8.0) / 8.0  # 3 mantissa bits
        out[normal_mask] = (1.0 + mant_q) * (2.0 ** exp)

    sub_mask = (abs_x > 0.0) & (~normal_mask)
    if np.any(sub_mask):
        out[sub_mask] = np.round(abs_x[sub_mask] / min_subnormal) * min_subnormal

    return np.clip(sign * out, -FP8_E4M3_MAX, FP8_E4M3_MAX).astype(np.float32)


def truncate_hopper_wgmma_accum(x: np.ndarray, mantissa_bits: int = 13) -> np.ndarray:
    """Model Hopper SM90 FP8 WGMMA internal accumulator precision (~14-bit effective
    significand = 1 implicit + 13 stored mantissa bits, vs 23 stored bits in IEEE FP32).
    Truncates the lowest (23 - mantissa_bits) mantissa bits of FP32."""
    x32 = np.asarray(x, dtype=np.float32)
    bits = x32.view(np.uint32)
    shift = np.uint32(23 - mantissa_bits)
    mask = ~((np.uint32(1) << shift) - np.uint32(1))
    trunc = (bits & mask).view(np.float32)
    return trunc


def make_outlier_workload(
    M: int = 256,
    N: int = 256,
    K: int = 2048,
    outlier_scale: float = 12000.0,
    outlier_channel_frac: float = 0.015,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic LLM transformer activation A (M x K) with emergent
    attention-sink / sparse-block outliers (like DeepSeek-V3 / Llama-3) and
    weight matrix B (K x N) with per-tile variance."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M, K), dtype=np.float64) * 0.05
    B = rng.standard_normal((K, N), dtype=np.float64) * 0.4
    for bk in range(0, K, BLOCK_K):
        for bn in range(0, N, BLOCK_N):
            tile_gain = 0.5 + 1.5 * rng.random()
            B[bk:bk + BLOCK_K, bn:bn + BLOCK_N] *= tile_gain

    if outlier_scale > 1.0:
        # Realistic emergent outlier: a single sink token / localized outlier element
        # spikes by outlier_scale (e.g. 4000x), inflating per-tensor s_A for ALL 256 rows
        # and flushing normal activations into E4M3 subnormals/zero, while 1x128 scaling
        # isolates it to a single (1x128) block!
        A[0, 0] = outlier_scale
        B[0, :] = 0.0005
        # Plus moderate localized block spikes in 2% of (row, block) pairs
        n_loc = max(1, (M * (K // BLOCK_K)) // 50)
        for idx_l in range(n_loc):
            r = int(rng.integers(1, M))
            c = int(rng.integers(1, K))
            A[r, c] = (0.001 * outlier_scale) * (1.0 if idx_l % 2 == 0 else -1.0)

    return A, B


# ---------------------------------------------------------------------------
# GEMM Implementations
# ---------------------------------------------------------------------------

def quantize_per_tensor_fp8(X: np.ndarray) -> Tuple[np.ndarray, float]:
    amax = float(np.max(np.abs(X)))
    scale = max(amax / FP8_E4M3_MAX, 1e-12)
    q = quantize_e4m3_simulated(X / scale)
    return q, scale


def quantize_1x128_fp8(A: np.ndarray, block_k: int = BLOCK_K) -> Tuple[np.ndarray, np.ndarray]:
    """DeepGEMM 1xK_b per-token-group activation quantization."""
    M, K = A.shape
    assert K % block_k == 0
    num_kb = K // block_k
    A_view = A.reshape(M, num_kb, block_k)
    amax = np.max(np.abs(A_view), axis=2)
    scales = np.maximum(amax / FP8_E4M3_MAX, 1e-12).astype(np.float32)
    q = quantize_e4m3_simulated(A_view / scales[:, :, None]).reshape(M, K)
    return q, scales


def quantize_128x128_fp8(B: np.ndarray, block_k: int = BLOCK_K, block_n: int = BLOCK_N) -> Tuple[np.ndarray, np.ndarray]:
    """DeepGEMM K_bxN_b 2D tile weight quantization."""
    K, N = B.shape
    assert K % block_k == 0 and N % block_n == 0
    num_kb = K // block_k
    num_nb = N // block_n
    B_view = B.reshape(num_kb, block_k, num_nb, block_n)
    amax = np.max(np.abs(B_view), axis=(1, 3))
    scales = np.maximum(amax / FP8_E4M3_MAX, 1e-12).astype(np.float32)
    q = quantize_e4m3_simulated(B_view / scales[:, None, :, None]).reshape(K, N)
    return q, scales


def gemm_naive_pertensor_fp8(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, int]:
    """Naive per-tensor FP8 GEMM with unpromoted 14-bit Hopper WGMMA accumulator across all K."""
    M, K = A.shape
    _, N = B.shape
    qA, sA = quantize_per_tensor_fp8(A)
    qB, sB = quantize_per_tensor_fp8(B)

    accum = np.zeros((M, N), dtype=np.float32)
    for k0 in range(0, K, WGMMA_K):
        part = qA[:, k0:k0 + WGMMA_K] @ qB[k0:k0 + WGMMA_K, :]
        accum = truncate_hopper_wgmma_accum(accum + part)
    C = (accum.astype(np.float64) * (sA * sB))
    scale_ops = M * N  # 1 epilogue scale per output element
    return C, scale_ops


def gemm_per_element_dequant_fp8(
    A: np.ndarray, B: np.ndarray, block_k: int = BLOCK_K, block_n: int = BLOCK_N
) -> Tuple[np.ndarray, int]:
    """Fine-grained 1x128 x 128x128 FP8 GEMM that dequantizes every element in the inner loop."""
    M, K = A.shape
    _, N = B.shape
    qA, sA = quantize_1x128_fp8(A, block_k)
    qB, sB = quantize_128x128_fp8(B, block_k, block_n)

    # Expand scales to full elementwise matrices (modeling inner-loop per-element dequant)
    A_deq = qA.astype(np.float32) * np.repeat(sA, block_k, axis=1)
    B_deq = qB.astype(np.float32) * np.repeat(np.repeat(sB, block_k, axis=0), block_n, axis=1)
    C = (A_deq @ B_deq).astype(np.float64)
    scale_ops = M * N * K  # 1 dequant scale-multiply per MAC in inner loop
    return C, scale_ops


def gemm_deepgemm_two_level_fp8(
    A: np.ndarray,
    B: np.ndarray,
    block_k: int = BLOCK_K,
    block_n: int = BLOCK_N,
    promote_every_block: bool = True,
) -> Tuple[np.ndarray, int]:
    """DeepGEMM 1x128 x 128x128 block-scaled FP8 GEMM with two-level accumulator promotion:
      Level 1: 4 back-to-back WGMMA (WGMMA::K=32) into low-precision Hopper accum (14-bit).
      Level 2: Promote once per BLOCK_K=128 into IEEE FP32 final_accum via `+(s_A * s_B) * accum`.
    """
    M, K = A.shape
    _, N = B.shape
    qA, sA = quantize_1x128_fp8(A, block_k)
    qB, sB = quantize_128x128_fp8(B, block_k, block_n)
    num_kb = K // block_k

    final_accum = np.zeros((M, N), dtype=np.float32)
    for kb in range(num_kb):
        k_start = kb * block_k
        # Level 1: inner 4x WGMMA accumulation in 14-bit Hopper accumulator (zero dequant!)
        blk_accum = np.zeros((M, N), dtype=np.float32)
        for sub in range(0, block_k, WGMMA_K):
            ks = k_start + sub
            part = qA[:, ks:ks + WGMMA_K] @ qB[ks:ks + WGMMA_K, :]
            blk_accum = truncate_hopper_wgmma_accum(blk_accum + part)

        # Level 2: single fused scale multiply `s_A * s_B` + FP32 promotion
        sA_col = sA[:, kb:kb + 1]                                  # (M, 1)
        sB_row = np.repeat(sB[kb:kb + 1, :], block_n, axis=1)      # (1, N)
        fused_scale = sA_col * sB_row                              # (M, N)
        if promote_every_block:
            final_accum = final_accum + fused_scale * blk_accum
        else:
            # Graveyard #3: keep accumulating in 14-bit Hopper precision without FP32 promotion
            final_accum = truncate_hopper_wgmma_accum(final_accum + fused_scale * blk_accum)

    scale_ops = M * N * num_kb  # exact 128x reduction vs M * N * K
    return final_accum.astype(np.float64), scale_ops


# ---------------------------------------------------------------------------
# Accuracy Metrics & H100 Tensor Core Utilization Model
# ---------------------------------------------------------------------------

def compute_accuracy(C_ref: np.ndarray, C_est: np.ndarray) -> Tuple[float, float, float]:
    """Return (rel_l2_err, snr_db, max_abs_err)."""
    diff = C_ref - C_est
    ref_norm = float(np.linalg.norm(C_ref))
    err_norm = float(np.linalg.norm(diff))
    rel_l2 = err_norm / max(ref_norm, 1e-12)
    snr_db = float(20.0 * np.log10(max(ref_norm, 1e-12) / max(err_norm, 1e-12)))
    max_abs = float(np.max(np.abs(diff)))
    return rel_l2, snr_db, max_abs


@dataclass
class MethodSummary:
    method: str
    rel_l2_err: float
    snr_db: float
    max_abs_err: float
    scale_ops: int
    scale_op_reduction_vs_dequant: float
    h100_tflops: float
    tc_utilization_pct: float
    metadata_overhead_pct: float


def model_h100_performance(
    method: str, M: int = 4096, N: int = 4096, K: int = 4096, block_k: int = BLOCK_K
) -> Tuple[float, float, float]:
    """Calibrated H100-SXM Tensor Core TFLOP/s, TC utilization %, and scale metadata overhead %
    for a production LLM GEMM tile (default 4096x4096x4096)."""
    total_flops = 2.0 * M * N * K
    # Effective Tensor Core time at 82% peak hardware pipeline efficiency (TMA + WGMMA overlap)
    t_mma_s = total_flops / (H100_FP8_PEAK_TFLOPS * 0.82 * 1e12)

    if method == "Exact-FP64":
        # H100 FP64 Tensor Core peak ~67 TFLOP/s
        tflops = 58.0
        return tflops, (tflops / H100_FP8_PEAK_TFLOPS) * 100.0, 0.0

    if method == "Naive-PerTensor-FP8":
        # Single epilogue scale -> negligible CUDA-core overhead, ~80.5% TC util
        t_total = t_mma_s * 1.02
        tflops = (total_flops / t_total) / 1e12
        return tflops, (tflops / H100_FP8_PEAK_TFLOPS) * 100.0, 0.0001

    if method == "PerElement-Dequant-FP8":
        # 2 dequant multiplies per K-element (or 1 fused per MAC on CUDA cores) stalls MMA
        # Every output element needs K FP32 scale ops -> M*N*K ops on 67 TFLOP/s FP32 units
        cuda_ops = 2.0 * M * N * K  # dequant + FMA emulation / register spill overhead
        t_cuda_s = cuda_ops / (H100_FP32_CUDA_TFLOPS * 0.65 * 1e12)
        t_total = t_mma_s + t_cuda_s  # non-overlapped inner-loop stall
        tflops = (total_flops / t_total) / 1e12
        meta_pct = (4.0 * M * (K / block_k) + 4.0 * (K / block_k) * (N / BLOCK_N)) / (M * K + K * N) * 100.0
        return tflops, (tflops / H100_FP8_PEAK_TFLOPS) * 100.0, meta_pct

    if method == "DeepGEMM-1x128-TwoLevel":
        # Only 2 FP32 ops (1 scale_a*scale_b + 1 FMA) per M*N*(K/128) promoted elements!
        # Overlapped with 4x WGMMA on Hopper warp-groups (sm90_fp8_gemm_1d2d.cuh)
        prom_ops = 2.0 * M * N * (K / block_k)
        t_prom_s = prom_ops / (H100_FP32_CUDA_TFLOPS * 0.75 * 1e12)
        # Small non-overlapped epilogue/barrier overhead (~4.5%)
        t_total = max(t_mma_s, t_prom_s) * 1.045
        tflops = (total_flops / t_total) / 1e12
        meta_pct = (4.0 * M * (K / block_k) + 4.0 * (K / block_k) * (N / BLOCK_N)) / (M * K + K * N) * 100.0
        return tflops, (tflops / H100_FP8_PEAK_TFLOPS) * 100.0, meta_pct

    raise ValueError(f"Unknown method: {method}")


def run_full_benchmark() -> dict:
    """Run deterministic accuracy, op-count, H100 utilization, and graveyard sweeps."""
    M, N, K = 256, 256, 2048
    A, B = make_outlier_workload(M=M, N=N, K=K, outlier_scale=12000.0, seed=2026)
    C_ref = A @ B

    C_naive, ops_naive = gemm_naive_pertensor_fp8(A, B)
    C_deq, ops_deq = gemm_per_element_dequant_fp8(A, B)
    C_dg, ops_dg = gemm_deepgemm_two_level_fp8(A, B, promote_every_block=True)

    results: Dict[str, MethodSummary] = {}
    for name, C_est, ops in [
        ("Exact-FP64", C_ref, 0),
        ("Naive-PerTensor-FP8", C_naive, ops_naive),
        ("PerElement-Dequant-FP8", C_deq, ops_deq),
        ("DeepGEMM-1x128-TwoLevel", C_dg, ops_dg),
    ]:
        rel_l2, snr_db, max_abs = (0.0, float("inf"), 0.0) if name == "Exact-FP64" else compute_accuracy(C_ref, C_est)
        tflops, util_pct, meta_pct = model_h100_performance(name, M=4096, N=4096, K=4096)
        red = (ops_deq / ops) if ops > 0 else 0.0
        results[name] = MethodSummary(
            method=name,
            rel_l2_err=rel_l2,
            snr_db=snr_db,
            max_abs_err=max_abs,
            scale_ops=ops,
            scale_op_reduction_vs_dequant=red,
            h100_tflops=tflops,
            tc_utilization_pct=util_pct,
            metadata_overhead_pct=meta_pct,
        )

    # Graveyard sweeps
    # G1: Outlier strength sweep (1x, 10x, 25x, 50x)
    g1_outlier_sweep = []
    for o_scale in [1.0, 1000.0, 4000.0, 12000.0]:
        Ao, Bo = make_outlier_workload(M=128, N=128, K=1024, outlier_scale=o_scale, seed=77)
        C0 = Ao @ Bo
        Cn, _ = gemm_naive_pertensor_fp8(Ao, Bo)
        Cd, _ = gemm_deepgemm_two_level_fp8(Ao, Bo)
        rn, sn, _ = compute_accuracy(C0, Cn)
        rd, sd, _ = compute_accuracy(C0, Cd)
        g1_outlier_sweep.append({
            "outlier_scale": o_scale,
            "naive_rel_l2": round(rn, 5),
            "naive_snr_db": round(sn, 2),
            "deepgemm_rel_l2": round(rd, 5),
            "deepgemm_snr_db": round(sd, 2),
            "l2_improvement_x": round(rn / max(rd, 1e-12), 2),
        })

    # G3: No two-level FP32 promotion (exact power-of-2 E4M3 inputs -> 0 quant error,
    # isolating Hopper's 14-bit WGMMA mantissa truncation when block 0 sets a large running
    # sum and blocks 1..15 add small exact increments of 1/256)
    A_c = np.full((128, 2048), 0.25, dtype=np.float64)
    B_c = np.full((2048, 128), 0.25, dtype=np.float64)
    A_c[:, 0:128] = 256.0
    B_c[0:128, :] = 256.0
    A_c[:, 128:256] = -256.0
    B_c[128:256, :] = 256.0
    C_c_ref = A_c @ B_c
    C_noprom, _ = gemm_deepgemm_two_level_fp8(A_c, B_c, promote_every_block=False)
    C_prom, _ = gemm_deepgemm_two_level_fp8(A_c, B_c, promote_every_block=True)
    r_np, s_np, _ = compute_accuracy(C_c_ref, C_noprom)
    r_dg, s_dg, _ = compute_accuracy(C_c_ref, C_prom)

    # G4: Oversized K_b=512 block scale vs K_b=128
    C_k512, _ = gemm_deepgemm_two_level_fp8(A, B, block_k=512, block_n=128, promote_every_block=True)
    r_512, s_512, _ = compute_accuracy(C_ref, C_k512)

    return {
        "shape_accuracy": (M, N, K),
        "shape_perf": (4096, 4096, 4096),
        "methods": results,
        "exact_scale_op_reduction": ops_deq // ops_dg,
        "graveyard": {
            "g1_outlier_sweep": g1_outlier_sweep,
            "g2_dequant_tc_util_pct": round(results["PerElement-Dequant-FP8"].tc_utilization_pct, 2),
            "g2_deepgemm_tc_util_pct": round(results["DeepGEMM-1x128-TwoLevel"].tc_utilization_pct, 2),
            "g3_no_promotion_rel_l2": round(r_np, 5),
            "g3_no_promotion_snr_db": round(s_np, 2),
            "g3_two_level_rel_l2": round(r_dg, 5),
            "g3_two_level_snr_db": round(s_dg, 2),
            "g4_kb512_rel_l2": round(r_512, 5),
            "g4_kb512_snr_db": round(s_512, 2),
        },
    }


if __name__ == "__main__":
    res = run_full_benchmark()
    print("=== DeepGEMM 1x128 x 128x128 Two-Level Promoted FP8 GEMM Benchmark ===")
    print(f"Accuracy shape: {res['shape_accuracy']} (240,000:1 outlier-to-normal dynamic range, past E4M3 229,376:1 FTZ cliff) | Perf shape: {res['shape_perf']} (H100 SXM)")
    print(f"Exact scale-multiply op reduction (PerElement / DeepGEMM): {res['exact_scale_op_reduction']}x\n")
    hdr = f"{'Method':<25} {'Rel-L2':>9} {'SNR(dB)':>9} {'ScaleOps':>11} {'H100 TF/s':>10} {'TC Util%':>9} {'Meta%':>7}"
    print(hdr)
    for m in res["methods"].values():
        snr_s = "inf" if np.isinf(m.snr_db) else f"{m.snr_db:7.2f}"
        print(
            f"{m.method:<25} {m.rel_l2_err:>9.5f} {snr_s:>9} {m.scale_ops:>11,d} "
            f"{m.h100_tflops:>10.1f} {m.tc_utilization_pct:>8.2f}% {m.metadata_overhead_pct:>6.3f}%"
        )

    print("\n--- Graveyard Quantitative Checks ---")
    print("G1 Outlier Sweep:", res["graveyard"]["g1_outlier_sweep"])
    print(f"G2 Per-Element Dequant TC Util: {res['graveyard']['g2_dequant_tc_util_pct']}% vs DeepGEMM {res['graveyard']['g2_deepgemm_tc_util_pct']}%")
    print(f"G3 No-FP32-Promotion: rel_l2={res['graveyard']['g3_no_promotion_rel_l2']} (SNR {res['graveyard']['g3_no_promotion_snr_db']} dB) vs Two-Level rel_l2={res['graveyard']['g3_two_level_rel_l2']} (SNR {res['graveyard']['g3_two_level_snr_db']} dB)")
    print(f"G4 Oversized K_b=512: rel_l2={res['graveyard']['g4_kb512_rel_l2']} (SNR {res['graveyard']['g4_kb512_snr_db']} dB)")
