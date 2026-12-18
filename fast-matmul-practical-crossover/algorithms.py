"""
Exact Bilinear Matrix Multiplication Algorithms, Low-Precision Tensor-Core Simulation,
and Novel Scale-Stabilized / Low-Workspace Winograd-Strassen Implementations.

Lab: fast-matmul-practical-crossover (Wave 12, Loop 8)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# IEEE-Accurate Low-Precision Quantization (BF16 / FP16) & TC-GEMM Primitive
# ---------------------------------------------------------------------------

def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 array to IEEE bfloat16 (1 sign, 8 exp, 7 mantissa) using RNE."""
    x32 = np.asarray(x, dtype=np.float32)
    u = x32.view(np.uint32)
    # Round-to-nearest-even on bit 16
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaN/Inf untouched
    is_nan_or_inf = (u & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    rounded = (u + rounding_bias) & np.uint32(0xFFFF0000)
    out_u = np.where(is_nan_or_inf, u, rounded)
    return out_u.view(np.float32)


def cast_precision(x: np.ndarray, precision: str) -> np.ndarray:
    """Cast array to target storage precision."""
    if precision == "fp64":
        return np.asarray(x, dtype=np.float64)
    if precision == "fp32":
        return np.asarray(x, dtype=np.float32)
    if precision == "fp16_tc":
        return np.asarray(x, dtype=np.float16).astype(np.float32)
    if precision == "bf16_tc":
        return to_bf16(x)
    if precision == "fp16_pure":
        return np.asarray(x, dtype=np.float16)
    raise ValueError(f"Unsupported precision: {precision}")


def tc_gemm(A: np.ndarray, B: np.ndarray, precision: str = "fp64") -> np.ndarray:
    """Standard dense GEMM modeling hardware precision & Tensor Core FP32 accumulation."""
    if precision == "fp64":
        return np.asarray(A, dtype=np.float64) @ np.asarray(B, dtype=np.float64)
    if precision == "fp32":
        return np.asarray(A, dtype=np.float32) @ np.asarray(B, dtype=np.float32)
    if precision == "fp16_tc":
        # Hopper/Blackwell FP16 Tensor Core: FP16 inputs, FP32 accumulation
        a16 = np.asarray(A, dtype=np.float16).astype(np.float32)
        b16 = np.asarray(B, dtype=np.float16).astype(np.float32)
        return a16 @ b16
    if precision == "bf16_tc":
        # Hopper/Blackwell BF16 Tensor Core: BF16 inputs, FP32 accumulation
        a_bf = to_bf16(A)
        b_bf = to_bf16(B)
        return a_bf @ b_bf
    if precision == "fp16_pure":
        return (np.asarray(A, dtype=np.float16) @ np.asarray(B, dtype=np.float16)).astype(np.float32)
    raise ValueError(f"Unsupported precision: {precision}")


def _add_sub(x: np.ndarray, y: np.ndarray, op: str, precision: str) -> np.ndarray:
    """Elementwise add/sub in the active storage precision."""
    res = (x + y) if op == "+" else (x - y)
    return cast_precision(res, precision)


# ---------------------------------------------------------------------------
# 1. Classic Strassen (2x2, 7 mults, 18 adds)
# ---------------------------------------------------------------------------

def strassen_classic(
    A: np.ndarray,
    B: np.ndarray,
    depth: int = 1,
    precision: str = "fp64",
    add_precision: str | None = None,
) -> np.ndarray:
    """Classic 7-multiplication, 18-addition Strassen recursive matmul."""
    add_prec = add_precision or precision
    A_w = cast_precision(A, add_prec)
    B_w = cast_precision(B, add_prec)
    n = A_w.shape[0]
    if depth <= 0 or n % 2 != 0:
        return tc_gemm(A_w, B_w, precision)

    h = n // 2
    A11, A12 = A_w[:h, :h], A_w[:h, h:]
    A21, A22 = A_w[h:, :h], A_w[h:, h:]
    B11, B12 = B_w[:h, :h], B_w[:h, h:]
    B21, B22 = B_w[h:, :h], B_w[h:, h:]

    M1 = strassen_classic(_add_sub(A11, A22, "+", add_prec), _add_sub(B11, B22, "+", add_prec), depth - 1, precision, add_prec)
    M2 = strassen_classic(_add_sub(A21, A22, "+", add_prec), B11, depth - 1, precision, add_prec)
    M3 = strassen_classic(A11, _add_sub(B12, B22, "-", add_prec), depth - 1, precision, add_prec)
    M4 = strassen_classic(A22, _add_sub(B21, B11, "-", add_prec), depth - 1, precision, add_prec)
    M5 = strassen_classic(_add_sub(A11, A12, "+", add_prec), B22, depth - 1, precision, add_prec)
    M6 = strassen_classic(_add_sub(A21, A11, "-", add_prec), _add_sub(B11, B12, "+", add_prec), depth - 1, precision, add_prec)
    M7 = strassen_classic(_add_sub(A12, A22, "-", add_prec), _add_sub(B21, B22, "+", add_prec), depth - 1, precision, add_prec)

    C11 = _add_sub(_add_sub(_add_sub(M1, M4, "+", add_prec), M5, "-", add_prec), M7, "+", add_prec)
    C12 = _add_sub(M3, M5, "+", add_prec)
    C21 = _add_sub(M2, M4, "+", add_prec)
    C22 = _add_sub(_add_sub(_add_sub(M1, M2, "-", add_prec), M3, "+", add_prec), M6, "+", add_prec)

    out_dtype = np.float64 if precision == "fp64" else np.float32
    C = np.empty((n, n), dtype=out_dtype)
    C[:h, :h] = C11
    C[:h, h:] = C12
    C[h:, :h] = C21
    C[h:, h:] = C22
    return C


# ---------------------------------------------------------------------------
# 2. Winograd-Strassen (2x2, 7 mults, 15 adds)
# ---------------------------------------------------------------------------

def winograd_strassen(
    A: np.ndarray,
    B: np.ndarray,
    depth: int = 1,
    precision: str = "fp64",
    add_precision: str | None = None,
) -> np.ndarray:
    """7-multiplication, 15-addition Winograd-Strassen recursive matmul."""
    add_prec = add_precision or precision
    A_w = cast_precision(A, add_prec)
    B_w = cast_precision(B, add_prec)
    n = A_w.shape[0]
    if depth <= 0 or n % 2 != 0:
        return tc_gemm(A_w, B_w, precision)

    h = n // 2
    A11, A12 = A_w[:h, :h], A_w[:h, h:]
    A21, A22 = A_w[h:, :h], A_w[h:, h:]
    B11, B12 = B_w[:h, :h], B_w[:h, h:]
    B21, B22 = B_w[h:, :h], B_w[h:, h:]

    S1 = _add_sub(A21, A22, "+", add_prec)
    S2 = _add_sub(S1, A11, "-", add_prec)
    S3 = _add_sub(A11, A21, "-", add_prec)
    S4 = _add_sub(A12, S2, "-", add_prec)

    T1 = _add_sub(B12, B11, "-", add_prec)
    T2 = _add_sub(B22, T1, "-", add_prec)
    T3 = _add_sub(B22, B12, "-", add_prec)
    T4 = _add_sub(T2, B21, "-", add_prec)

    M1 = winograd_strassen(A11, B11, depth - 1, precision, add_prec)
    M2 = winograd_strassen(A12, B21, depth - 1, precision, add_prec)
    M3 = winograd_strassen(S4, B22, depth - 1, precision, add_prec)
    M4 = winograd_strassen(A22, T4, depth - 1, precision, add_prec)
    M5 = winograd_strassen(S1, T1, depth - 1, precision, add_prec)
    M6 = winograd_strassen(S2, T2, depth - 1, precision, add_prec)
    M7 = winograd_strassen(S3, T3, depth - 1, precision, add_prec)

    U1 = _add_sub(M1, M2, "+", add_prec)  # C11
    U2 = _add_sub(M1, M6, "+", add_prec)
    U3 = _add_sub(U2, M7, "+", add_prec)
    U4 = _add_sub(U2, M5, "+", add_prec)
    U5 = _add_sub(U4, M3, "+", add_prec)  # C12
    U6 = _add_sub(U3, M4, "-", add_prec)  # C21
    U7 = _add_sub(U3, M5, "+", add_prec)  # C22

    out_dtype = np.float64 if precision == "fp64" else np.float32
    C = np.empty((n, n), dtype=out_dtype)
    C[:h, :h] = U1
    C[:h, h:] = U5
    C[h:, :h] = U6
    C[h:, h:] = U7
    return C


# ---------------------------------------------------------------------------
# 3. Novel Algorithm: LW-Winograd-TC (In-Place 2-Buffer Winograd-Strassen)
# ---------------------------------------------------------------------------

@dataclass
class WorkspaceTracker:
    current_elems: int = 0
    peak_elems: int = 0

    def alloc(self, elems: int) -> None:
        self.current_elems += elems
        if self.current_elems > self.peak_elems:
            self.peak_elems = self.current_elems

    def free(self, elems: int) -> None:
        self.current_elems -= elems


def _lw_winograd_recursive(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    depth: int,
    precision: str,
    add_prec: str,
    tracker: WorkspaceTracker,
) -> None:
    """
    In-place 2-temporary-buffer Winograd-Strassen schedule (Boyer-Dumas-Pernet-Zhou
    adapted for Tensor Core epilogue accumulation).

    Uses ONLY 2 quadrant temporaries (X, Y) per recursion level, writing directly
    into C11, C12, C21, C22 as live accumulators. Total peak workspace across all
    depths k is strictly:
        W_LW(N, k) = (2/3) * N^2 * (1 - 4^(-k)) < (2/3) * N^2
    compared to naive 7-buffer Strassen's (7/3) * N^2 * (1 - 4^(-k)) (3.5x larger).
    """
    n = A.shape[0]
    if depth <= 0 or n % 2 != 0:
        C[...] = tc_gemm(A, B, precision)
        return

    h = n // 2
    A11, A12 = A[:h, :h], A[:h, h:]
    A21, A22 = A[h:, :h], A[h:, h:]
    B11, B12 = B[:h, :h], B[:h, h:]
    B21, B22 = B[h:, :h], B[h:, h:]
    C11, C12 = C[:h, :h], C[:h, h:]
    C21, C22 = C[h:, :h], C[h:, h:]

    dtype = np.float64 if precision == "fp64" else np.float32
    # Allocate ONLY 2 quadrant buffers at this level
    tracker.alloc(2 * h * h)
    X = np.empty((h, h), dtype=dtype)
    Y = np.empty((h, h), dtype=dtype)

    # Step 1: X = A11 - A21 (S3), Y = B22 - B12 (T3) -> C21 = M7 = S3 * T3
    X[...] = _add_sub(A11, A21, "-", add_prec)
    Y[...] = _add_sub(B22, B12, "-", add_prec)
    _lw_winograd_recursive(X, Y, C21, depth - 1, precision, add_prec, tracker)

    # Step 2: X = A21 + A22 (S1), Y = B12 - B11 (T1) -> C22 = M5 = S1 * T1
    X[...] = _add_sub(A21, A22, "+", add_prec)
    Y[...] = _add_sub(B12, B11, "-", add_prec)
    _lw_winograd_recursive(X, Y, C22, depth - 1, precision, add_prec, tracker)

    # Step 3: X = X - A11 (S2), Y = B22 - Y (T2) -> C12 = M6 = S2 * T2
    X[...] = _add_sub(X, A11, "-", add_prec)
    Y[...] = _add_sub(B22, Y, "-", add_prec)
    _lw_winograd_recursive(X, Y, C12, depth - 1, precision, add_prec, tracker)

    # Step 4: X = A12 - X (S4) -> C11 = M3 = S4 * B22 (temp in C11)
    X[...] = _add_sub(A12, X, "-", add_prec)
    _lw_winograd_recursive(X, B22, C11, depth - 1, precision, add_prec, tracker)

    # Step 5: Compute M1 = A11 * B11 into X, update live accumulators:
    #   U2 = M1 + M6 -> C12 = M1 + C12
    #   U3 = U2 + M7 -> C21 = C12 + C21
    #   U4 = U2 + M5 -> C12 = C12 + C22
    #   U5 = U4 + M3 -> C12 = C12 + C11   (C12 DONE!)
    #   U7 = U3 + M5 -> C22 = C21 + C22   (C22 DONE!)
    # Note: Y still holds T2!
    _lw_winograd_recursive(A11, B11, X, depth - 1, precision, add_prec, tracker)
    C12[...] = _add_sub(X, C12, "+", add_prec)      # U2
    C21[...] = _add_sub(C12, C21, "+", add_prec)    # U3
    C12[...] = _add_sub(C12, C22, "+", add_prec)    # U4
    C12[...] = _add_sub(C12, C11, "+", add_prec)    # U5 = C12 final!
    C22[...] = _add_sub(C21, C22, "+", add_prec)    # U7 = C22 final!

    # Step 6: Y = Y - B21 (T4) -> C11 = M4 = A22 * T4 -> C21 = U3 - M4 (C21 DONE!)
    Y[...] = _add_sub(Y, B21, "-", add_prec)
    _lw_winograd_recursive(A22, Y, C11, depth - 1, precision, add_prec, tracker)
    C21[...] = _add_sub(C21, C11, "-", add_prec)    # U6 = C21 final!

    # Step 7: M2 = A12 * B21 into Y -> C11 = M1 + M2 = X + Y (C11 DONE!)
    _lw_winograd_recursive(A12, B21, Y, depth - 1, precision, add_prec, tracker)
    C11[...] = _add_sub(X, Y, "+", add_prec)        # U1 = C11 final!

    tracker.free(2 * h * h)


def lw_winograd_strassen(
    A: np.ndarray,
    B: np.ndarray,
    depth: int = 1,
    precision: str = "fp64",
    add_precision: str | None = None,
) -> Tuple[np.ndarray, int]:
    """Run LW-Winograd-TC and return (C, peak_workspace_elements)."""
    add_prec = add_precision or precision
    A_w = cast_precision(A, add_prec)
    B_w = cast_precision(B, add_prec)
    out_dtype = np.float64 if precision == "fp64" else np.float32
    C = np.empty((A_w.shape[0], B_w.shape[1]), dtype=out_dtype)
    tracker = WorkspaceTracker()
    _lw_winograd_recursive(A_w, B_w, C, depth, precision, add_prec, tracker)
    return C, tracker.peak_elems


# ---------------------------------------------------------------------------
# 4. Novel Algorithm: SS-Strassen-TC (Scale-Stabilized Hybrid-Precision TC)
# ---------------------------------------------------------------------------

def _scaled_tc_leaf(A: np.ndarray, B: np.ndarray, precision: str) -> np.ndarray:
    """
    Dynamic per-leaf absmax rescaling before Tensor Core quantization.
    Prevents FP16/BF16 overflow (>65504 in FP16) and underflow on sub-blocks
    while keeping the Tensor Core GEMM in native FP16/BF16 with FP32 accumulation.
    """
    if precision in ("fp64", "fp32"):
        return tc_gemm(A, B, precision)
    # Use a safe dynamic target (e.g. 1.0) so FP16 never overflows and stays in peak mantissa range
    max_a = float(np.max(np.abs(A)))
    max_b = float(np.max(np.abs(B)))
    if max_a == 0.0 or max_b == 0.0:
        return np.zeros((A.shape[0], B.shape[1]), dtype=np.float32)
    a_scaled = (A / max_a).astype(np.float32)
    b_scaled = (B / max_b).astype(np.float32)
    prod = tc_gemm(a_scaled, b_scaled, precision)
    return prod * np.float32(max_a * max_b)


def _ss_winograd_recursive(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    depth: int,
    leaf_precision: str,
) -> None:
    """In-place 2-buffer Winograd-Strassen with FP32 addition trees and dynamic leaf scaling."""
    n = A.shape[0]
    if depth <= 0 or n % 2 != 0:
        C[...] = _scaled_tc_leaf(A, B, leaf_precision)
        return

    h = n // 2
    A11, A12 = A[:h, :h], A[:h, h:]
    A21, A22 = A[h:, :h], A[h:, h:]
    B11, B12 = B[:h, :h], B[:h, h:]
    B21, B22 = B[h:, :h], B[h:, h:]
    C11, C12 = C[:h, :h], C[:h, h:]
    C21, C22 = C[h:, :h], C[h:, h:]

    acc_dtype = np.float64 if leaf_precision == "fp64" else np.float32
    X = np.empty((h, h), dtype=acc_dtype)
    Y = np.empty((h, h), dtype=acc_dtype)

    # All additions/subtractions remain in FP32 (or FP64 if leaf is FP64)
    np.subtract(A11, A21, out=X)
    np.subtract(B22, B12, out=Y)
    _ss_winograd_recursive(X, Y, C21, depth - 1, leaf_precision)

    np.add(A21, A22, out=X)
    np.subtract(B12, B11, out=Y)
    _ss_winograd_recursive(X, Y, C22, depth - 1, leaf_precision)

    np.subtract(X, A11, out=X)
    np.subtract(B22, Y, out=Y)
    _ss_winograd_recursive(X, Y, C12, depth - 1, leaf_precision)

    np.subtract(A12, X, out=X)
    _ss_winograd_recursive(X, B22, C11, depth - 1, leaf_precision)

    _ss_winograd_recursive(A11, B11, X, depth - 1, leaf_precision)
    C12 += X
    C21 += C12
    C12 += C22
    C12 += C11
    C22 += C21

    np.subtract(Y, B21, out=Y)
    _ss_winograd_recursive(A22, Y, C11, depth - 1, leaf_precision)
    C21 -= C11

    _ss_winograd_recursive(A12, B21, Y, depth - 1, leaf_precision)
    np.add(X, Y, out=C11)


def block_scale_ratio(M: np.ndarray) -> float:
    """Compute quadrant max-norm imbalance ratio max_q ||M_q||_inf / min_q ||M_q||_inf."""
    n = M.shape[0]
    if n < 2 or n % 2 != 0:
        return 1.0
    h = n // 2
    norms = [
        float(np.max(np.abs(M[:h, :h]))),
        float(np.max(np.abs(M[:h, h:]))),
        float(np.max(np.abs(M[h:, :h]))),
        float(np.max(np.abs(M[h:, h:]))),
    ]
    pos = [v for v in norms if v > 0.0]
    if not pos:
        return 1.0
    return max(pos) / min(pos)


def ss_strassen_tc(
    A: np.ndarray,
    B: np.ndarray,
    depth: int = 1,
    precision: str = "bf16_tc",
    equilibrate: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Scale-Stabilized Hybrid-Precision Winograd-Strassen (`SS-Strassen-TC`).

    Combines:
      1. O(N^2) exact diagonal equilibration: A = D_A * A_tilde, B = B_tilde * D_B
         (neutralizes channel-wise LLM +/-12sigma outliers and row/col scale skew).
      2. FP32 addition-tree accumulation with 2-buffer in-place `LW-Winograd-TC` schedule.
      3. Per-leaf dynamic absmax rescaling before Tensor Core BF16/FP16 leaf GEMMs.
    """
    acc_dtype = np.float64 if precision == "fp64" else np.float32
    A_f = np.asarray(A, dtype=acc_dtype)
    B_f = np.asarray(B, dtype=acc_dtype)

    raw_ratio_a = block_scale_ratio(A_f)
    raw_ratio_b = block_scale_ratio(B_f)

    if equilibrate:
        # Row max-norm equilibration for A, column max-norm equilibration for B
        d_a = np.max(np.abs(A_f), axis=1, keepdims=True)
        d_a = np.where(d_a == 0.0, acc_dtype(1.0), d_a)
        d_b = np.max(np.abs(B_f), axis=0, keepdims=True)
        d_b = np.where(d_b == 0.0, acc_dtype(1.0), d_b)
        A_eq = A_f / d_a
        B_eq = B_f / d_b
    else:
        d_a = np.ones((A_f.shape[0], 1), dtype=acc_dtype)
        d_b = np.ones((1, B_f.shape[1]), dtype=acc_dtype)
        A_eq = A_f
        B_eq = B_f

    eq_ratio_a = block_scale_ratio(A_eq)
    eq_ratio_b = block_scale_ratio(B_eq)

    C_eq = np.empty((A_f.shape[0], B_f.shape[1]), dtype=acc_dtype)
    _ss_winograd_recursive(A_eq, B_eq, C_eq, depth, precision)

    C = (C_eq * d_a) * d_b
    stats = {
        "raw_block_ratio": max(raw_ratio_a, raw_ratio_b),
        "eq_block_ratio": max(eq_ratio_a, eq_ratio_b),
    }
    return C, stats


def adaptive_depth_ss_strassen(
    N: int,
    M: int,
    K: int,
    crossover_n1: float,
    eq_block_ratio: float,
    max_depth: int = 3,
    tol_ratio: float = 1.5,
) -> int:
    """
    Adaptive recursion depth selector k*(N, M, K, rho_eq) for SS-Strassen-TC.
    Returns k = 0 (standard TC-GEMM) when:
      - shape is rectangular decode-like (min(M, N, K) < crossover_n1 / 4), or
      - N < crossover_n1, or
      - post-equilibration block imbalance would violate error budget.
    """
    if min(M, N, K) < max(512, int(crossover_n1 // 4)):
        return 0
    if N < crossover_n1:
        return 0
    # Each recursion level adds modest growth (~1.18x post-equilibration empirical factor)
    # and requires leaf size >= crossover_n1 / 2 to avoid wave-quantization drop.
    k = 0
    while k < max_depth:
        next_k = k + 1
        leaf_n = N // (2 ** next_k)
        if leaf_n < max(1024, int(crossover_n1 // 3)):
            break
        # Stability budget check
        est_err_mult = (1.18 ** next_k) * min(eq_block_ratio ** 0.25, 2.0)
        if est_err_mult > tol_ratio:
            break
        k = next_k
    return k


# ---------------------------------------------------------------------------
# 5. Additional Bilinear Algorithms: 4x4 Rank-49, Laderman 3x3 Rank-23, Z_2 Mod-2
# ---------------------------------------------------------------------------

def alphatensor_4x4_49_real(A: np.ndarray, B: np.ndarray, precision: str = "fp64") -> np.ndarray:
    """Exact 4x4 rank-49 real bilinear algorithm (2-level Winograd-Strassen)."""
    assert A.shape[0] % 4 == 0 and B.shape[0] % 4 == 0
    return winograd_strassen(A, B, depth=2, precision=precision)


def laderman_3x3(A: np.ndarray, B: np.ndarray, precision: str = "fp64") -> np.ndarray:
    """
    Exact Laderman (1976) 23-multiplication 3x3 block matrix multiplication over R.
    Demonstrates non-power-of-2 bilinear rank (23 vs 27 naive, omega = log_3(23) ~ 2.854).
    """
    A_w = cast_precision(A, precision)
    B_w = cast_precision(B, precision)
    n = A_w.shape[0]
    assert n % 3 == 0 and A_w.shape == (n, n) and B_w.shape == (n, n)
    b = n // 3

    def blk(M: np.ndarray, r: int, c: int) -> np.ndarray:
        return M[r * b : (r + 1) * b, c * b : (c + 1) * b]

    a11, a12, a13 = blk(A_w, 0, 0), blk(A_w, 0, 1), blk(A_w, 0, 2)
    a21, a22, a23 = blk(A_w, 1, 0), blk(A_w, 1, 1), blk(A_w, 1, 2)
    a31, a32, a33 = blk(A_w, 2, 0), blk(A_w, 2, 1), blk(A_w, 2, 2)

    b11, b12, b13 = blk(B_w, 0, 0), blk(B_w, 0, 1), blk(B_w, 0, 2)
    b21, b22, b23 = blk(B_w, 1, 0), blk(B_w, 1, 1), blk(B_w, 1, 2)
    b31, b32, b33 = blk(B_w, 2, 0), blk(B_w, 2, 1), blk(B_w, 2, 2)

    def mul(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return tc_gemm(X, Y, precision)

    m1 = mul(a11 + a12 + a13 - a21 - a22 - a32 - a33, b22)
    m2 = mul(a11 - a21, -b12 + b22)
    m3 = mul(a22, -b11 + b12 + b21 - b22 - b23 - b31 + b33)
    m4 = mul(-a11 + a21 + a22, b11 - b12 + b22)
    m5 = mul(a21 + a22, -b11 + b12)
    m6 = mul(a11, b11)
    m7 = mul(-a11 + a31 + a32, b11 - b13 + b23)
    m8 = mul(-a11 + a31, b13 - b23)
    m9 = mul(a31 + a32, -b11 + b13)
    m10 = mul(a11 + a12 + a13 - a22 - a23 - a31 - a32, b23)
    m11 = mul(a32, -b11 + b13 + b21 - b22 - b23 - b31 + b32)
    m12 = mul(-a13 + a32 + a33, b22 + b31 - b32)
    m13 = mul(a13 - a33, b22 - b32)
    m14 = mul(a13, b31)
    m15 = mul(a32 + a33, -b31 + b32)
    m16 = mul(-a13 + a22 + a23, b23 + b31 - b33)
    m17 = mul(a13 - a23, b23 - b33)
    m18 = mul(a22 + a23, -b31 + b33)
    m19 = mul(a12, b21)
    m20 = mul(a23, b32)
    m21 = mul(a21, b13)
    m22 = mul(a31, b12)
    m23 = mul(a33, b33)

    c11 = m6 + m14 + m19
    c12 = m1 + m4 + m5 + m6 + m12 + m14 + m15
    c13 = m6 + m7 + m9 + m10 + m14 + m16 + m18
    c21 = m2 + m3 + m4 + m6 + m14 + m16 + m17
    c22 = m2 + m4 + m5 + m6 + m20
    c23 = m14 + m16 + m17 + m18 + m21
    c31 = m6 + m7 + m8 + m11 + m12 + m13 + m14
    c32 = m12 + m13 + m14 + m15 + m22
    c33 = m6 + m7 + m8 + m9 + m23

    out_dtype = np.float64 if precision == "fp64" else np.float32
    C = np.empty((n, n), dtype=out_dtype)
    C[0:b, 0:b], C[0:b, b : 2 * b], C[0:b, 2 * b : 3 * b] = c11, c12, c13
    C[b : 2 * b, 0:b], C[b : 2 * b, b : 2 * b], C[b : 2 * b, 2 * b : 3 * b] = c21, c22, c23
    C[2 * b : 3 * b, 0:b], C[2 * b : 3 * b, b : 2 * b], C[2 * b : 3 * b, 2 * b : 3 * b] = c31, c32, c33
    return C


def strassen_mod2_f2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Exact mod-2 (F_2) Strassen where all -1 coefficients are replaced by +1 (since -1 == 1 mod 2).
    Demonstrates the exact algebraic mechanism of Z_2 bilinear algorithms (such as AlphaTensor
    <4,4,4; 47>_Z2): 100% exact over F_2, but catastrophically invalid when lifted to R/FP.
    """
    n = A.shape[0]
    h = n // 2
    A11, A12, A21, A22 = A[:h, :h], A[:h, h:], A[h:, :h], A[h:, h:]
    B11, B12, B21, B22 = B[:h, :h], B[:h, h:], B[h:, :h], B[h:, h:]

    M1 = (A11 + A22) @ (B11 + B22)
    M2 = (A21 + A22) @ B11
    M3 = A11 @ (B12 + B22)
    M4 = A22 @ (B21 + B11)
    M5 = (A11 + A12) @ B22
    M6 = (A21 + A11) @ (B11 + B12)
    M7 = (A12 + A22) @ (B21 + B22)

    C = np.empty_like(A)
    C[:h, :h] = M1 + M4 + M5 + M7
    C[:h, h:] = M3 + M5
    C[h:, :h] = M2 + M4
    C[h:, h:] = M1 + M2 + M3 + M6
    return C


# ---------------------------------------------------------------------------
# 6. Deterministic Test Matrix Suite (Well-Cond, Ill-Cond, LLM +/-12sigma)
# ---------------------------------------------------------------------------

def make_test_matrices(n: int, regime: str, seed: int = 42, kappa: float = 1e4) -> Tuple[np.ndarray, np.ndarray]:
    """Generate deterministic (A, B) matrices in FP64 for numerical stability benchmarking."""
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(n)

    if regime == "well_conditioned":
        A = rng.standard_normal((n, n)) * scale
        B = rng.standard_normal((n, n)) * scale
        return A, B

    if regime == "ill_conditioned":
        # Construct matrices with controlled condition number kappa via QR orthogonal factors
        G1 = rng.standard_normal((n, n))
        G2 = rng.standard_normal((n, n))
        U1, _ = np.linalg.qr(G1)
        V1, _ = np.linalg.qr(G2)
        s = np.geomspace(1.0, 1.0 / kappa, n)
        A = (U1 * s) @ V1.T
        G3 = rng.standard_normal((n, n))
        G4 = rng.standard_normal((n, n))
        U2, _ = np.linalg.qr(G3)
        V2, _ = np.linalg.qr(G4)
        B = (U2 * s) @ V2.T
        return A, B

    if regime == "llm_outlier_12sigma":
        # Realistic LLM activation/weight regime: background N(0, 1/sqrt(N)) + 2% +/-12sigma outlier channels
        A = rng.standard_normal((n, n)) * scale
        B = rng.standard_normal((n, n)) * scale
        n_out = max(1, n // 50)
        out_rows = rng.choice(n, size=n_out, replace=False)
        out_cols = rng.choice(n, size=n_out, replace=False)
        # Systematic channel-wise +/-12sigma outliers (e.g. Llama/GPT activation spikes)
        A[out_rows, :] *= 12.0
        B[:, out_cols] *= 12.0
        # Plus a small subset of attenuated rows/cols (0.01x) mimicking sparse/low-norm tokens
        low_rows = np.setdiff1d(np.arange(n), out_rows)[: n // 4]
        A[low_rows, :] *= 0.02
        return A, B

    if regime == "block_scale_imbalance":
        # Worst-case Bini-Lotti / Higham adversarial block imbalance (1000x across quadrants)
        A = rng.standard_normal((n, n)) * scale
        B = rng.standard_normal((n, n)) * scale
        h = n // 2
        A[:h, :] *= 100.0
        A[h:, :] *= 0.01
        B[:, :h] *= 100.0
        B[:, h:] *= 0.01
        return A, B

    raise ValueError(f"Unknown regime: {regime}")


def error_metrics(C_approx: np.ndarray, C_ref: np.ndarray) -> Dict[str, float]:
    """Compute Frobenius relative error, max-norm relative error, and entrywise 99th-pct rel error."""
    diff = np.asarray(C_approx, dtype=np.float64) - np.asarray(C_ref, dtype=np.float64)
    ref_frob = float(np.linalg.norm(C_ref, ord="fro"))
    ref_max = float(np.max(np.abs(C_ref)))
    frob_rel = float(np.linalg.norm(diff, ord="fro") / max(ref_frob, 1e-30))
    max_rel = float(np.max(np.abs(diff)) / max(ref_max, 1e-30))
    # Componentwise relative error on non-tiny entries (|C_ref| > 1e-6 * max)
    mask = np.abs(C_ref) > (1e-6 * ref_max)
    if np.any(mask):
        comp_rel = np.abs(diff[mask]) / np.abs(C_ref[mask])
        p99_comp = float(np.percentile(comp_rel, 99))
        median_comp = float(np.median(comp_rel))
    else:
        p99_comp = 0.0
        median_comp = 0.0
    return {
        "frob_rel": frob_rel,
        "max_rel": max_rel,
        "median_comp_rel": median_comp,
        "p99_comp_rel": p99_comp,
    }
