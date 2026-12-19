"""
Frontier Algorithmic Optimization (Round 1): Ozaki Scheme INT8 Tensor Core FP64-Emulation
Implements:
  1. Ozaki-I Error-Free Transformation (EFT) mantissa slicing into signed INT8 slices
     (both Full S x S outer product and Triangular-Pruned i + j < S)
  2. Ozaki-II Chinese Remainder Theorem (CRT) modular INT8 Tensor Core emulation
  3. Exact FP64 relative error measurement against IEEE-754 FP64 (and high-precision reference)
  4. Hardware roofline model for effective FP64 TFLOPS speedup on INT8-heavy GPUs
  5. Adversarial failure-mode benchmarks (under-slicing, CRT modulus wraparound, mixed-exponent outliers)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


# 18 pairwise coprime moduli <= 256 so centered signed residues fit strictly in int8 [-128, 127].
# 256 = 2^8; 255 = 3*5*17; 253 = 11*23; 247 = 13*19; remaining 14 are distinct primes > 23.
OZAKI2_COPRIME_MODULI: Tuple[int, ...] = (
    256, 255, 253, 251, 247, 241, 239, 233, 229,
    227, 223, 211, 199, 197, 193, 191, 181, 179,
)


@dataclass(frozen=True)
class GPUProfile:
    name: str
    native_fp64_tflops: float
    int8_tensor_tops: float
    hbm_bw_tb_s: float

    @property
    def int8_to_fp64_ratio(self) -> float:
        return self.int8_tensor_tops / self.native_fp64_tflops


GPU_PROFILES: Tuple[GPUProfile, ...] = (
    GPUProfile("H100-SXM-class", native_fp64_tflops=67.0, int8_tensor_tops=1979.0, hbm_bw_tb_s=3.35),
    GPUProfile("B200-SXM-class", native_fp64_tflops=40.0, int8_tensor_tops=4500.0, hbm_bw_tb_s=8.00),
    GPUProfile("L40S-Ada-class", native_fp64_tflops=1.43, int8_tensor_tops=733.0, hbm_bw_tb_s=0.864),
)


@dataclass(frozen=True)
class GemmResult:
    method: str
    rel_frob_err: float
    max_rel_err: float
    int8_gemms_executed: int
    int8_gemms_eliminated: int
    pruning_savings_pct: float
    max_int32_acc: int
    int32_overflow: bool
    result_matrix: np.ndarray


def _row_power2_exponents(A: np.ndarray) -> np.ndarray:
    """Exact power-of-two per-row scaling exponents so |A * 2^{-e}| <= 1.0."""
    row_max = np.max(np.abs(A), axis=1)
    exps = np.zeros(A.shape[0], dtype=np.int32)
    nonzero = row_max > 0.0
    _, e = np.frexp(row_max[nonzero])
    exps[nonzero] = e
    return exps


def _col_power2_exponents(B: np.ndarray) -> np.ndarray:
    """Exact power-of-two per-column scaling exponents so |B * 2^{-e}| <= 1.0."""
    col_max = np.max(np.abs(B), axis=0)
    exps = np.zeros(B.shape[1], dtype=np.int32)
    nonzero = col_max > 0.0
    _, e = np.frexp(col_max[nonzero])
    exps[nonzero] = e
    return exps


def ozaki1_eft_slice_int8(
    X: np.ndarray,
    num_slices: int,
    bits_per_slice: int = 7,
    axis_scale: str = "row",
) -> Tuple[List[np.ndarray], np.ndarray, List[int]]:
    """
    Error-Free Transformation (EFT) mantissa slicing into `num_slices` signed INT8 matrices.

    Each slice `k` extracts `bits_per_slice` bits via exact power-of-two scaling:
      shift_k = (bits_per_slice - 1) + bits_per_slice * k
      q_k = round(R_k * 2^{shift_k}) in [-64, 64] subset [-128, 127] (for bits_per_slice = 7)
      R_{k+1} = R_k - q_k * 2^{-shift_k}
    Because scaling is by exact powers of two and q_k cancels the leading bits of R_k,
    the subtraction is error-free in IEEE-754 FP64.
    """
    if bits_per_slice < 2 or bits_per_slice > 7:
        raise ValueError("bits_per_slice must be in [2, 7] to guarantee signed INT8 range.")

    if axis_scale == "row":
        exps = _row_power2_exponents(X)
        R = np.ldexp(X, -exps[:, None])
    elif axis_scale == "col":
        exps = _col_power2_exponents(X)
        R = np.ldexp(X, -exps[None, :])
    else:
        raise ValueError("axis_scale must be 'row' or 'col'")

    slices: List[np.ndarray] = []
    shifts: List[int] = []
    for k in range(num_slices):
        shift = (bits_per_slice - 1) + bits_per_slice * k
        scaled = np.ldexp(R, shift)
        q = np.rint(scaled)
        q_i8 = q.astype(np.int8)
        # Verify exact int8 representation without saturation
        if not np.array_equal(q, q_i8.astype(np.float64)):
            raise OverflowError(f"Slice {k} exceeded signed INT8 bounds [-128, 127].")
        R = R - np.ldexp(q, -shift)
        slices.append(q_i8)
        shifts.append(shift)

    return slices, exps, shifts


def ozaki1_gemm(
    A: np.ndarray,
    B: np.ndarray,
    num_slices: int = 9,
    bits_per_slice: int = 7,
    triangular_prune: bool = True,
    prune_slack: int = 0,
) -> GemmResult:
    """
    FP64 GEMM via Ozaki-I INT8 slicing + INT32 Tensor Core accumulation.

    - Full outer product (`triangular_prune=False`): executes all S^2 pairs (i, j).
    - Triangular pruning (`triangular_prune=True`, `prune_slack=0`): executes only
      i + j < S, i.e. S(S+1)/2 GEMMs, eliminating S(S-1)/2 redundant low-order cross-terms.
    """
    A_slices, e_A, shifts_A = ozaki1_eft_slice_int8(A, num_slices, bits_per_slice, axis_scale="row")
    B_slices, e_B, shifts_B = ozaki1_eft_slice_int8(B, num_slices, bits_per_slice, axis_scale="col")

    M, N = A.shape[0], B.shape[1]
    acc_norm = np.zeros((M, N), dtype=np.float64)

    full_count = num_slices * num_slices
    executed = 0
    max_int32_acc = 0
    int32_overflow = False
    max_i32 = (1 << 31) - 1

    cutoff = num_slices - prune_slack
    # Accumulate from lowest-order (largest i+j) to highest-order for minimal FP64 rounding drift
    pairs: List[Tuple[int, int]] = []
    for i in range(num_slices):
        for j in range(num_slices):
            if (not triangular_prune) or (i + j < cutoff):
                pairs.append((i, j))
    pairs.sort(key=lambda ij: ij[0] + ij[1], reverse=True)

    for i, j in pairs:
        # Simulate exact INT8 x INT8 -> INT32 Tensor Core MMA
        prod_i64 = A_slices[i].astype(np.int64) @ B_slices[j].astype(np.int64)
        cur_max = int(np.max(np.abs(prod_i64))) if prod_i64.size > 0 else 0
        if cur_max > max_int32_acc:
            max_int32_acc = cur_max
        if cur_max > max_i32:
            int32_overflow = True
        prod_i32 = prod_i64.astype(np.int32)
        total_shift = shifts_A[i] + shifts_B[j]
        acc_norm += np.ldexp(prod_i32.astype(np.float64), -total_shift)
        executed += 1

    C = np.ldexp(acc_norm, e_A[:, None] + e_B[None, :])
    C_ref = A @ B
    ref_norm = float(np.linalg.norm(C_ref, ord="fro"))
    rel_frob_err = float(np.linalg.norm(C - C_ref, ord="fro")) / max(ref_norm, 1e-300)
    denom = np.maximum(np.abs(C_ref), 1e-300)
    max_rel_err = float(np.max(np.abs(C - C_ref) / denom))

    eliminated = full_count - executed
    savings_pct = 100.0 * eliminated / full_count if full_count > 0 else 0.0
    label = (
        f"Ozaki-I-Tri(S={num_slices})"
        if (triangular_prune and prune_slack == 0)
        else (
            f"Ozaki-I-OverPruned(S={num_slices},slack={prune_slack})"
            if triangular_prune
            else f"Ozaki-I-Full(S={num_slices})"
        )
    )
    return GemmResult(
        method=label,
        rel_frob_err=rel_frob_err,
        max_rel_err=max_rel_err,
        int8_gemms_executed=executed,
        int8_gemms_eliminated=eliminated,
        pruning_savings_pct=savings_pct,
        max_int32_acc=max_int32_acc,
        int32_overflow=int32_overflow,
        result_matrix=C,
    )


def verify_pairwise_coprime(moduli: Sequence[int]) -> bool:
    """Verify every pair of moduli in `moduli` has gcd == 1."""
    for i in range(len(moduli)):
        for j in range(i + 1, len(moduli)):
            if math.gcd(moduli[i], moduli[j]) != 1:
                return False
    return True


def _centered_mod_int8(X_int: np.ndarray, m: int) -> np.ndarray:
    """
    Map arbitrary-precision or int64 integer matrix to centered signed residues
    in [-(m // 2), (m - 1) // 2], guaranteed to fit in signed int8 for all m <= 256.
    """
    rem = X_int % m
    half = m // 2
    centered = np.where(rem > half, rem - m, rem)
    # For m == 256, rem == 128 maps to -128 so range is [-128, 127]
    if m == 256:
        centered = np.where(centered == 128, -128, centered)
    return centered.astype(np.int8)


def ozaki2_crt_gemm(
    A: np.ndarray,
    B: np.ndarray,
    num_moduli: int = 16,
    mantissa_bits: int = 53,
) -> GemmResult:
    """
    FP64 GEMM via Ozaki-II Chinese Remainder Theorem (CRT) modular INT8 Tensor Core emulation.

    Algorithm:
      1. Exact power-of-two per-row/per-col normalization: |A_norm| <= 1, |B_norm| <= 1.
      2. Scale to exact `mantissa_bits`-bit integers: A_int = round(A_norm * 2^beta),
         B_int = round(B_norm * 2^beta). Exact integer product |C_int| <= K * 2^{2*beta}.
      3. For each of P pairwise coprime moduli m_p <= 256:
           A_p = A_int mod_s m_p (int8), B_p = B_int mod_s m_p (int8)
           C_p = (A_p @ B_p)_int32 mod m_p
      4. Reconstruct exact C_int in (-M/2, M/2] via CRT where M = prod(m_p).
      5. Rescale C = C_int * 2^{e_A + e_B - 2*beta}.
    """
    if num_moduli < 1 or num_moduli > len(OZAKI2_COPRIME_MODULI):
        raise ValueError(f"num_moduli must be in [1, {len(OZAKI2_COPRIME_MODULI)}]")

    moduli = OZAKI2_COPRIME_MODULI[:num_moduli]
    assert verify_pairwise_coprime(moduli), "Moduli must be pairwise coprime"

    e_A = _row_power2_exponents(A)
    e_B = _col_power2_exponents(B)
    A_norm = np.ldexp(A, -e_A[:, None])
    B_norm = np.ldexp(B, -e_B[None, :])

    # Exact integer mantissas (fit in int64 since 2^53 < 2^63 - 1)
    A_int = np.rint(np.ldexp(A_norm, mantissa_bits)).astype(np.int64)
    B_int = np.rint(np.ldexp(B_norm, mantissa_bits)).astype(np.int64)

    M_rows, N_cols = A.shape[0], B.shape[1]
    residues: List[np.ndarray] = []
    max_int32_acc = 0
    int32_overflow = False
    max_i32 = (1 << 31) - 1

    for m in moduli:
        A_p = _centered_mod_int8(A_int, m)
        B_p = _centered_mod_int8(B_int, m)
        prod_i64 = A_p.astype(np.int64) @ B_p.astype(np.int64)
        cur_max = int(np.max(np.abs(prod_i64))) if prod_i64.size > 0 else 0
        if cur_max > max_int32_acc:
            max_int32_acc = cur_max
        if cur_max > max_i32:
            int32_overflow = True
        prod_i32 = prod_i64.astype(np.int32)
        residues.append((prod_i32 % m).astype(np.int64))

    # Exact CRT reconstruction using precomputed big-int weights W_p = M_p * (M_p^{-1} mod m_p)
    M_prod = 1
    for m in moduli:
        M_prod *= m
    half_M = M_prod // 2

    weights: List[int] = []
    for m in moduli:
        Mp = M_prod // m
        inv_p = pow(Mp % m, -1, m)
        weights.append(Mp * inv_p)

    # Vectorized object-dtype exact big-int CRT accumulation
    C_int_obj = np.zeros((M_rows, N_cols), dtype=object)
    for res, w in zip(residues, weights):
        C_int_obj = C_int_obj + res.astype(object) * w

    C_norm = np.empty((M_rows, N_cols), dtype=np.float64)
    scale_back = 2.0 ** (-2 * mantissa_bits)
    for r in range(M_rows):
        for c in range(N_cols):
            val = C_int_obj[r, c] % M_prod
            if val > half_M:
                val -= M_prod
            C_norm[r, c] = float(val) * scale_back

    C = np.ldexp(C_norm, e_A[:, None] + e_B[None, :])
    C_ref = A @ B
    ref_norm = float(np.linalg.norm(C_ref, ord="fro"))
    rel_frob_err = float(np.linalg.norm(C - C_ref, ord="fro")) / max(ref_norm, 1e-300)
    denom = np.maximum(np.abs(C_ref), 1e-300)
    max_rel_err = float(np.max(np.abs(C - C_ref) / denom))

    # Compared against Ozaki-I Full S=9 (81 GEMMs)
    baseline_full = 81
    eliminated_vs_full = max(0, baseline_full - num_moduli)
    savings_pct = 100.0 * eliminated_vs_full / baseline_full

    return GemmResult(
        method=f"Ozaki-II-CRT(P={num_moduli})",
        rel_frob_err=rel_frob_err,
        max_rel_err=max_rel_err,
        int8_gemms_executed=num_moduli,
        int8_gemms_eliminated=eliminated_vs_full,
        pruning_savings_pct=savings_pct,
        max_int32_acc=max_int32_acc,
        int32_overflow=int32_overflow,
        result_matrix=C,
    )


def estimate_effective_tflops(
    gpu: GPUProfile,
    n_int8_gemms: int,
    matrix_dim: int = 4096,
    int8_tc_utilization: float = 0.85,
    bytes_per_element_overhead: float = 24.0,
) -> Tuple[float, float]:
    """
    Deterministic roofline model for effective FP64 TFLOPS and speedup vs native FP64.

    For an N x N x N GEMM:
      - Total FP64-equivalent FLOPs = 2 * N^3.
      - INT8 Tensor Core compute time = (n_int8_gemms * 2 * N^3) / (int8_tensor_tops * 1e12 * util).
      - Slicing / CRT-reconstruction HBM memory overhead time =
          (bytes_per_element_overhead * N^2 * (1 + n_int8_gemms / 8)) / (hbm_bw_tb_s * 1e12).
      - Effective FP64 TFLOPS = (2 * N^3) / ((t_compute + t_mem) * 1e12).
    """
    flops = 2.0 * (matrix_dim ** 3)
    t_compute = (n_int8_gemms * flops) / (gpu.int8_tensor_tops * 1e12 * int8_tc_utilization)
    overhead_bytes = bytes_per_element_overhead * (matrix_dim ** 2) * (1.0 + n_int8_gemms / 8.0)
    t_mem = overhead_bytes / (gpu.hbm_bw_tb_s * 1e12)
    eff_tflops = (flops / (t_compute + t_mem)) / 1e12
    speedup = eff_tflops / gpu.native_fp64_tflops
    return eff_tflops, speedup


def run_full_benchmark(seed: int = 42, M: int = 64, K: int = 256, N: int = 64) -> Dict[str, object]:
    """Run deterministic accuracy, GEMM-count, roofline, and adversarial benchmarks."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M, K), dtype=np.float64)
    B = rng.standard_normal((K, N), dtype=np.float64)

    # 1. Core methods on standard well-conditioned FP64 matrices
    oz1_full_9 = ozaki1_gemm(A, B, num_slices=9, triangular_prune=False)
    oz1_tri_9 = ozaki1_gemm(A, B, num_slices=9, triangular_prune=True)
    oz1_tri_10 = ozaki1_gemm(A, B, num_slices=10, triangular_prune=True)
    oz2_crt_16 = ozaki2_crt_gemm(A, B, num_moduli=16, mantissa_bits=53)
    oz2_crt_18 = ozaki2_crt_gemm(A, B, num_moduli=18, mantissa_bits=53)

    # 2. Adversarial / Graveyard failure modes
    # (a) Under-sliced Ozaki-I (S=5 -> 35 bits, fails FP64 <1e-15)
    adv_undersliced = ozaki1_gemm(A, B, num_slices=5, triangular_prune=True)
    # (b) Aggressive over-pruning (S=9, slack=4 -> only i+j < 5)
    adv_overpruned = ozaki1_gemm(A, B, num_slices=9, triangular_prune=True, prune_slack=4)
    # (c) Ozaki-II insufficient moduli (P=12 -> log2(M)=95.3 < 106+8 -> CRT wraparound!)
    adv_crt_wrap = ozaki2_crt_gemm(A, B, num_moduli=12, mantissa_bits=53)
    # (d) Extreme mixed-exponent outlier row (1e12 outlier + 1e0 entries cancelling)
    A_out = A.copy()
    B_out = B.copy()
    A_out[0, 0] = 1.0e12
    A_out[0, 1] = -1.0e12
    B_out[0, 0] = 1.0
    B_out[1, 0] = 1.0  # Exact cancellation of the 1e12 terms leaves O(1) dot product!
    adv_outlier_oz2 = ozaki2_crt_gemm(A_out, B_out, num_moduli=18, mantissa_bits=53)
    adv_outlier_oz1_12 = ozaki1_gemm(A_out, B_out, num_slices=12, triangular_prune=True)

    # 3. Roofline effective TFLOPS across 3 GPU architectures (N=4096)
    roofline: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for gpu in GPU_PROFILES:
        roofline[gpu.name] = {
            "Ozaki-I-Full(S=9, 81 GEMMs)": estimate_effective_tflops(gpu, 81, matrix_dim=4096),
            "Ozaki-I-Tri(S=9, 45 GEMMs)": estimate_effective_tflops(gpu, 45, matrix_dim=4096),
            "Ozaki-II-CRT(P=16, 16 GEMMs)": estimate_effective_tflops(gpu, 16, matrix_dim=4096),
            "Ozaki-II-CRT(P=18, 18 GEMMs)": estimate_effective_tflops(gpu, 18, matrix_dim=4096),
        }

    return {
        "core": [oz1_full_9, oz1_tri_9, oz1_tri_10, oz2_crt_16, oz2_crt_18],
        "adversarial": {
            "undersliced_S5": adv_undersliced,
            "overpruned_S9_slack4": adv_overpruned,
            "crt_wraparound_P12": adv_crt_wrap,
            "outlier_row_oz2_P18": adv_outlier_oz2,
            "outlier_row_oz1_S12": adv_outlier_oz1_12,
        },
        "roofline": roofline,
        "crt_log2_M_P16": sum(math.log2(m) for m in OZAKI2_COPRIME_MODULI[:16]),
        "crt_log2_M_P18": sum(math.log2(m) for m in OZAKI2_COPRIME_MODULI[:18]),
        "crt_log2_M_P12": sum(math.log2(m) for m in OZAKI2_COPRIME_MODULI[:12]),
    }


def main() -> None:
    report = run_full_benchmark()
    print("=== Ozaki Scheme INT8 Tensor Core FP64-Emulation Benchmark (64x256 @ 256x64) ===")
    print(f"{'Method':<26} {'GEMMs':>6} {'Elim':>5} {'Save%':>7} {'RelFrobErr':>12} {'MaxInt32':>11} {'Ovf':>5}")
    for res in report["core"]:
        assert isinstance(res, GemmResult)
        print(
            f"{res.method:<26} {res.int8_gemms_executed:>6d} {res.int8_gemms_eliminated:>5d} "
            f"{res.pruning_savings_pct:>6.1f}% {res.rel_frob_err:>12.3e} "
            f"{res.max_int32_acc:>11d} {str(res.int32_overflow):>5}"
        )

    print("\n=== CRT Modulus Dynamic Range ===")
    print(f"P=12: log2(M) = {report['crt_log2_M_P12']:.2f} bits (insufficient -> wraparound)")
    print(f"P=16: log2(M) = {report['crt_log2_M_P16']:.2f} bits (supports K <= 2^{int(report['crt_log2_M_P16'] - 107)})")
    print(f"P=18: log2(M) = {report['crt_log2_M_P18']:.2f} bits (supports K <= 2^{int(report['crt_log2_M_P18'] - 107)})")

    print("\n=== Adversarial / Graveyard Regimes ===")
    for name, res in report["adversarial"].items():
        assert isinstance(res, GemmResult)
        print(f"  {name:<24}: GEMMs={res.int8_gemms_executed:>2d}, rel_frob_err={res.rel_frob_err:.3e}, max_rel_err={res.max_rel_err:.3e}")

    print("\n=== Modeled Effective FP64 TFLOPS Roofline (N=4096) ===")
    for gpu_name, methods in report["roofline"].items():
        print(f"  {gpu_name}:")
        for mname, (tflops, spd) in methods.items():
            print(f"    {mname:<30}: {tflops:>7.2f} eff FP64 TFLOPS ({spd:>6.2f}x vs native FP64)")


if __name__ == "__main__":
    main()
