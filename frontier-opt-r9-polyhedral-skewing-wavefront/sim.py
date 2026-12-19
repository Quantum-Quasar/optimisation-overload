"""Polyhedral Loop Skewing & Wavefront Hyperplane Parallelization Simulator (Round 9, Agent 5).

Applies the unimodular affine schedule T(i, j) = i + j (skewing matrix [[1, 1], [0, 1]], det = 1)
to unlock O(min(M, N))-way parallelism along anti-diagonals in strictly sequential 2D recurrences:
  (a) Smith-Waterman 2D DP (naive sequential vs strided wavefront vs contiguous diagonal-packed wavefront)
  (b) 2D Gauss-Seidel 5-point PDE stencil (512 x 512, bit-exact 0.0 diff vs sequential)
  (c) 3D hyperplane skewing T(i, j, k) = i + j + k verification

Also includes a dependence-legality checker and broken naive inner-j parallelization (for graveyard.md).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class WavefrontBenchResult:
    """Benchmark metrics comparing sequential vs polyhedral wavefront execution."""

    workload: str
    shape: Tuple[int, int]
    seq_ms: float
    wavefront_ms: float
    packed_ms: float | None
    max_diff: float
    packed_max_diff: float | None
    seq_depth: int
    wavefront_depth: int
    theoretical_parallelism: float
    wall_speedup: float
    packed_wall_speedup: float | None


def skew_2d(i: int, j: int) -> Tuple[int, int]:
    """Unimodular polyhedral skewing transform (i, j) -> (t = i + j, p = j)."""
    return (i + j, j)


def unskew_2d(t: int, p: int) -> Tuple[int, int]:
    """Exact integer inverse of skew_2d: (t, p) -> (t - p, p)."""
    return (t - p, p)


def check_dependence_legality(
    M: int,
    N: int,
    deps: Tuple[Tuple[int, int], ...] = ((1, 0), (0, 1), (1, 1)),
) -> Tuple[bool, int, int]:
    """Exhaustively verify T(i+di, j+dj) > T(i, j) and zero intra-wavefront hazards on M x N grid.

    Returns (is_legal, total_edges_checked, hazard_count).
    """
    edges = 0
    hazards = 0
    for i in range(M):
        for j in range(N):
            t_src = i + j
            for di, dj in deps:
                ni, nj = i + di, j + dj
                if 0 <= ni < M and 0 <= nj < N:
                    edges += 1
                    t_dst = ni + nj
                    if t_dst <= t_src:
                        hazards += 1
    return (hazards == 0, edges, hazards)


# ============================================================================
# Workload A: Smith-Waterman Local Alignment 2D DP
# ============================================================================

def smith_waterman_seq(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    match: int = 2,
    mismatch: int = -1,
    gap: int = 2,
) -> np.ndarray:
    """Naive strictly sequential nested Python loops for Smith-Waterman 2D DP."""
    M, N = len(seq_a), len(seq_b)
    dp = np.zeros((M + 1, N + 1), dtype=np.int32)
    a_list = seq_a.tolist()
    b_list = seq_b.tolist()
    dp_list = dp.tolist()
    for i in range(1, M + 1):
        ai = a_list[i - 1]
        row_cur = dp_list[i]
        row_prev = dp_list[i - 1]
        for j in range(1, N + 1):
            score = match if ai == b_list[j - 1] else mismatch
            diag = row_prev[j - 1] + score
            up = row_prev[j] - gap
            left = row_cur[j - 1] - gap
            best = diag if diag > up else up
            if left > best:
                best = left
            row_cur[j] = best if best > 0 else 0
    return np.asarray(dp_list, dtype=np.int32)


def smith_waterman_wavefront_strided(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    match: int = 2,
    mismatch: int = -1,
    gap: int = 2,
) -> np.ndarray:
    """Polyhedral anti-diagonal wavefront DP using vectorized NumPy strided anti-diagonal slices."""
    M, N = len(seq_a), len(seq_b)
    dp = np.zeros((M + 1, N + 1), dtype=np.int32)
    # Reverse seq_b once so anti-diagonal slice pairs align with contiguous slices of seq_b_rev
    b_rev = seq_b[::-1]

    # Wavefront index t = (i - 1) + (j - 1) in [0, M + N - 2]
    for t in range(M + N - 1):
        i_lo = max(0, t - (N - 1))
        i_hi = min(M - 1, t)
        k = i_hi - i_lo + 1
        i_idx = np.arange(i_lo + 1, i_hi + 2, dtype=np.intp)
        j_idx = (t + 2) - i_idx  # since (i-1)+(j-1)=t => i+j = t+2

        a_slice = seq_a[i_lo : i_hi + 1]
        # j goes from (t - i_lo) down to (t - i_hi), which is contiguous in b_rev!
        b_start = (N - 1) - (t - i_lo)
        b_slice = b_rev[b_start : b_start + k]

        scores = np.where(a_slice == b_slice, match, mismatch)
        diag = dp[i_idx - 1, j_idx - 1] + scores
        up = dp[i_idx - 1, j_idx] - gap
        left = dp[i_idx, j_idx - 1] - gap
        val = np.maximum(0, np.maximum(diag, np.maximum(up, left)))
        dp[i_idx, j_idx] = val
    return dp


def smith_waterman_wavefront_packed(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    match: int = 2,
    mismatch: int = -1,
    gap: int = 2,
) -> Tuple[int, np.ndarray]:
    """Contiguous diagonal-packed wavefront DP (O(min(M, N)) working memory, zero 2D strided gather).

    Maintains 1D contiguous anti-diagonal rings `d_prev2`, `d_prev1`, `d_curr` indexed by row `i`,
    eliminating 2D gather/scatter stride overhead while returning exact max alignment score + last row.
    """
    M, N = len(seq_a), len(seq_b)
    b_rev = seq_b[::-1]
    # Store anti-diagonals indexed by row i in [0..M]: prev2[i] = dp[i, t-2-i], prev1[i] = dp[i, t-1-i]
    d_prev2 = np.zeros(M + 1, dtype=np.int32)
    d_prev1 = np.zeros(M + 1, dtype=np.int32)
    d_curr = np.zeros(M + 1, dtype=np.int32)
    max_score = 0
    last_row = np.zeros(N + 1, dtype=np.int32)

    for t in range(M + N - 1):
        i_lo = max(0, t - (N - 1))
        i_hi = min(M - 1, t)
        k = i_hi - i_lo + 1
        r0, r1 = i_lo + 1, i_hi + 2

        a_slice = seq_a[i_lo : i_hi + 1]
        b_start = (N - 1) - (t - i_lo)
        b_slice = b_rev[b_start : b_start + k]
        scores = np.where(a_slice == b_slice, match, mismatch)

        # Contiguous 1D SIMD reads:
        # dp[i-1, j-1] is at prev2[i-1]; dp[i-1, j] is at prev1[i-1]; dp[i, j-1] is at prev1[i]
        diag = d_prev2[r0 - 1 : r1 - 1] + scores
        up = d_prev1[r0 - 1 : r1 - 1] - gap
        left = d_prev1[r0:r1] - gap
        val = np.maximum(0, np.maximum(diag, np.maximum(up, left)))

        d_curr[r0:r1] = val
        # Boundary zeroing for next step if needed
        if r0 == 1:
            d_curr[0] = 0
        if i_hi == M - 1:
            j_last = t - (M - 1) + 1
            last_row[j_last] = val[-1]
        cur_max = int(val.max())
        if cur_max > max_score:
            max_score = cur_max

        d_prev2, d_prev1, d_curr = d_prev1, d_curr, d_prev2
        d_curr.fill(0)

    return max_score, last_row


# ============================================================================
# Workload B: 2D Gauss-Seidel 5-Point PDE Stencil (512 x 512)
# ============================================================================

def gauss_seidel_seq(U0: np.ndarray, F: np.ndarray, h2: float = 1.0) -> np.ndarray:
    """Naive strictly sequential in-place 2D Gauss-Seidel sweep."""
    M, N = U0.shape
    U = U0.copy().tolist()
    F_list = F.tolist()
    for i in range(1, M - 1):
        u_cur = U[i]
        u_up = U[i - 1]
        u_dn = U[i + 1]
        f_cur = F_list[i]
        for j in range(1, N - 1):
            u_cur[j] = 0.25 * (u_up[j] + u_dn[j] + u_cur[j - 1] + u_cur[j + 1] - h2 * f_cur[j])
    return np.asarray(U, dtype=np.float64)


def gauss_seidel_wavefront(U0: np.ndarray, F: np.ndarray, h2: float = 1.0) -> np.ndarray:
    """Polyhedral anti-diagonal wavefront 2D Gauss-Seidel sweep (bit-exact 0.0 diff vs sequential)."""
    M, N = U0.shape
    U = U0.copy()
    mi, nj = M - 2, N - 2  # interior grid dimensions (1..M-2, 1..N-2)
    # Use flat stride-based slicing along anti-diagonals: step in flat array from (i, j) to (i+1, j-1) is (N - 1)!
    U_flat = U.ravel()
    F_flat = F.ravel()
    anti_stride = N - 1

    for t in range(mi + nj - 1):
        i_lo = max(0, t - (nj - 1))
        i_hi = min(mi - 1, t)
        k = i_hi - i_lo + 1
        # Starting interior cell: (i_lo + 1, (t - i_lo) + 1)
        start = (i_lo + 1) * N + (t - i_lo + 1)
        end = start + k * anti_stride

        # Exact same addition order as sequential: ((up + down) + left) + right - h2 * f
        up = U_flat[start - N : end - N : anti_stride]
        dn = U_flat[start + N : end + N : anti_stride]
        lt = U_flat[start - 1 : end - 1 : anti_stride]
        rt = U_flat[start + 1 : end + 1 : anti_stride]
        fv = F_flat[start:end:anti_stride]
        U_flat[start:end:anti_stride] = 0.25 * (up + dn + lt + rt - h2 * fv)

    return U


def gauss_seidel_naive_inner_parallel_broken(U0: np.ndarray, F: np.ndarray, h2: float = 1.0) -> np.ndarray:
    """Broken naive parallelization of inner j-loop (reads stale U[i, j-1] -> race condition / wrong answer!)."""
    M, N = U0.shape
    U = U0.copy()
    for i in range(1, M - 1):
        # Vectorizing inner j-loop reads the OLD row U[i, :-2] instead of newly updated U[i, j-1]
        U[i, 1:-1] = 0.25 * (U[i - 1, 1:-1] + U[i + 1, 1:-1] + U[i, :-2] + U[i, 2:] - h2 * F[i, 1:-1])
    return U


# ============================================================================
# Workload C: 3D Hyperplane Skewing T(i, j, k) = i + j + k
# ============================================================================

def stencil_3d_seq(A0: np.ndarray) -> np.ndarray:
    """Sequential 3D loop-carried recurrence with dependences (1,0,0), (0,1,0), (0,0,1)."""
    X, Y, Z = A0.shape
    A = A0.copy()
    for i in range(1, X):
        for j in range(1, Y):
            for k in range(1, Z):
                A[i, j, k] = 0.25 * (A[i - 1, j, k] + A[i, j - 1, k] + A[i, j, k - 1] + A[i, j, k])
    return A


def stencil_3d_wavefront(A0: np.ndarray) -> np.ndarray:
    """3D hyperplane wavefront schedule T(i, j, k) = i + j + k (bit-exact vs sequential)."""
    X, Y, Z = A0.shape
    A = A0.copy()
    for t in range(3, (X - 1) + (Y - 1) + (Z - 1) + 1):
        i_lo = max(1, t - (Y - 1) - (Z - 1))
        i_hi = min(X - 1, t - 2)
        for i in range(i_lo, i_hi + 1):
            j_lo = max(1, t - i - (Z - 1))
            j_hi = min(Y - 1, t - i - 1)
            j_idx = np.arange(j_lo, j_hi + 1, dtype=np.intp)
            k_idx = t - i - j_idx
            A[i, j_idx, k_idx] = 0.25 * (
                A[i - 1, j_idx, k_idx]
                + A[i, j_idx - 1, k_idx]
                + A[i, j_idx, k_idx - 1]
                + A[i, j_idx, k_idx]
            )
    return A


def run_benchmarks(n_dp: int = 512, n_gs: int = 512, seed: int = 42) -> List[WavefrontBenchResult]:
    """Run both 512x512 benchmarks (Smith-Waterman DP and 2D Gauss-Seidel)."""
    rng = np.random.default_rng(seed)

    # (a) Smith-Waterman DP (512 x 512)
    seq_a = rng.integers(0, 4, size=n_dp, dtype=np.int32)
    seq_b = rng.integers(0, 4, size=n_dp, dtype=np.int32)

    t0 = time.perf_counter()
    dp_seq = smith_waterman_seq(seq_a, seq_b)
    dp_seq_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    dp_wf = smith_waterman_wavefront_strided(seq_a, seq_b)
    dp_wf_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    pk_score, pk_last = smith_waterman_wavefront_packed(seq_a, seq_b)
    dp_pk_ms = (time.perf_counter() - t0) * 1000.0

    dp_diff = float(np.max(np.abs(dp_wf - dp_seq)))
    pk_diff = float(max(abs(pk_score - int(dp_seq.max())), int(np.max(np.abs(pk_last - dp_seq[-1])))))

    dp_res = WavefrontBenchResult(
        workload="Smith-Waterman DP",
        shape=(n_dp, n_dp),
        seq_ms=dp_seq_ms,
        wavefront_ms=dp_wf_ms,
        packed_ms=dp_pk_ms,
        max_diff=dp_diff,
        packed_max_diff=pk_diff,
        seq_depth=n_dp * n_dp,
        wavefront_depth=2 * n_dp - 1,
        theoretical_parallelism=(n_dp * n_dp) / (2 * n_dp - 1),
        wall_speedup=dp_seq_ms / dp_wf_ms,
        packed_wall_speedup=dp_seq_ms / dp_pk_ms,
    )

    # (b) 2D Gauss-Seidel 5-point stencil (512 x 512 grid => 510 x 510 interior)
    U0 = rng.standard_normal((n_gs, n_gs))
    F = rng.standard_normal((n_gs, n_gs))
    h2 = 1.0 / (n_gs * n_gs)

    t0 = time.perf_counter()
    gs_seq = gauss_seidel_seq(U0, F, h2)
    gs_seq_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    gs_wf = gauss_seidel_wavefront(U0, F, h2)
    gs_wf_ms = (time.perf_counter() - t0) * 1000.0

    gs_diff = float(np.max(np.abs(gs_wf - gs_seq)))
    mi = n_gs - 2
    gs_res = WavefrontBenchResult(
        workload="2D Gauss-Seidel 5-pt",
        shape=(n_gs, n_gs),
        seq_ms=gs_seq_ms,
        wavefront_ms=gs_wf_ms,
        packed_ms=None,
        max_diff=gs_diff,
        packed_max_diff=None,
        seq_depth=mi * mi,
        wavefront_depth=2 * mi - 1,
        theoretical_parallelism=(mi * mi) / (2 * mi - 1),
        wall_speedup=gs_seq_ms / gs_wf_ms,
        packed_wall_speedup=None,
    )
    return [dp_res, gs_res]


def main() -> None:
    legal, edges, hazards = check_dependence_legality(64, 64)
    print(f"Dependence legality check (64x64, deps={{(1,0),(0,1),(1,1)}}): legal={legal}, edges={edges}, hazards={hazards}\n")

    results = run_benchmarks(n_dp=512, n_gs=512)
    for r in results:
        print(f"=== {r.workload} ({r.shape[0]}x{r.shape[1]}) ===")
        print(
            f"  Critical-path depth : {r.seq_depth:,} seq -> {r.wavefront_depth:,} wavefront "
            f"({r.theoretical_parallelism:.2f}x theoretical parallelism)"
        )
        print(f"  Wall-clock time     : Seq={r.seq_ms:.2f}ms | Wavefront={r.wavefront_ms:.2f}ms ({r.wall_speedup:.2f}x speedup)")
        if r.packed_ms is not None and r.packed_wall_speedup is not None:
            print(
                f"  Diagonal-Packed WF  : {r.packed_ms:.2f}ms ({r.packed_wall_speedup:.2f}x speedup vs Seq, "
                f"{r.wavefront_ms/r.packed_ms:.2f}x faster than strided WF)"
            )
        print(f"  Bit-exact max_diff  : {r.max_diff:.1e}" + (f" (packed: {r.packed_max_diff:.1e})" if r.packed_max_diff is not None else ""))
        print()

    # Broken naive inner-j parallelization error demo (for graveyard.md)
    rng = np.random.default_rng(42)
    U0 = rng.standard_normal((128, 128))
    F = rng.standard_normal((128, 128))
    gs_ok = gauss_seidel_seq(U0, F, 1.0 / (128 * 128))
    gs_bad = gauss_seidel_naive_inner_parallel_broken(U0, F, 1.0 / (128 * 128))
    print(f"Broken naive inner-j parallel Gauss-Seidel (128x128) max error vs exact: {np.max(np.abs(gs_bad - gs_ok)):.4e}")


if __name__ == "__main__":
    main()
