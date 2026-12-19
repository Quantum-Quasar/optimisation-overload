"""Sherman-Morrison-Woodbury Low-Rank Inverse Update Simulator (Phase 2 Round 5).

Compares:
  1. Naive Full Re-Inversion: np.linalg.inv(A + U @ C @ V) — O(N^3) (2*N^3 FLOPs)
  2. General Woodbury Update: A^{-1} - A^{-1} U (C^{-1} + V A^{-1} U)^{-1} V A^{-1} — O(N^2 k + k^3)
  3. Rank-1 Sherman-Morrison Fast Path (k = 1) — O(N^2) (6*N^2 FLOPs)
  4. Symmetric SPD Woodbury Update (V = U^T for RLS / Ridge / TTT / LoRA) — 4*N^2 k FLOPs

Benchmarks across N in {64, 128, 256, 512, 1024} and k in {1, 4, 16}, verifying
<1e-12 exact inverse parity and measuring FLOP & wall-clock speedups.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class WoodburyBenchRow:
    """Single (N, k) benchmark result comparing Naive Full Inv vs Woodbury Update."""

    N: int
    k: int
    naive_ms: float
    woodbury_ms: float
    rel_frob_err: float
    right_inv_residual: float
    naive_flops: int
    woodbury_flops: int
    flop_speedup: float
    wall_speedup: float


def full_inv_flops(N: int) -> int:
    """Standard LU + triangular solve matrix inversion FLOPs: ~2 * N^3."""
    return 2 * N * N * N


def woodbury_flops(N: int, k: int, symmetric: bool = False) -> int:
    """Exact Woodbury update FLOPs:
    General:   Y=Ainv@U (2 N^2 k) + Z=V@Ainv (2 N^2 k) + V@Y (2 N k^2) + Kinv/solve (2 k^3 + 2 N k^2) + Y@X (2 N^2 k)
             = 6 N^2 k + 4 N k^2 + 2 k^3.
    Symmetric: Z = Y^T saves 2 N^2 k -> 4 N^2 k + 4 N k^2 + 2 k^3.
    """
    lead = 4 if symmetric else 6
    return lead * N * N * k + 4 * N * k * k + 2 * k * k * k


def make_well_conditioned_problem(
    N: int, k: int, seed: int = 42, symmetric: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic well-conditioned A, A_inv, U, C, V."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((N, N)) / np.sqrt(N)
    # SPD ridge-regularized base matrix A = G^T G + 2 I (condition number ~ 3..5)
    A = G.T @ G + 2.0 * np.eye(N, dtype=np.float64)
    A_inv = np.linalg.inv(A)
    U = rng.standard_normal((N, k)) / np.sqrt(N)
    if symmetric:
        V = U.T.copy()
        C_raw = rng.standard_normal((k, k)) / np.sqrt(k)
        C = C_raw.T @ C_raw + np.eye(k, dtype=np.float64)
    else:
        V = rng.standard_normal((k, N)) / np.sqrt(N)
        C = np.eye(k, dtype=np.float64) + 0.25 * rng.standard_normal((k, k)) / np.sqrt(k)
    return A, A_inv, U, C, V


def naive_inv_update(A: np.ndarray, U: np.ndarray, C: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Naive O(N^3) full matrix re-inversion: inv(A + U C V)."""
    return np.linalg.inv(A + (U @ C) @ V)


def sherman_morrison_rank1(
    A_inv: np.ndarray, u: np.ndarray, v: np.ndarray, c: float = 1.0
) -> np.ndarray:
    """Exact rank-1 Sherman-Morrison update for (A + c * u v^T)^{-1} in O(N^2) FLOPs."""
    y = A_inv @ u       # (N,)
    z = v @ A_inv       # (N,)
    denom = (1.0 / c) + float(np.dot(v, y))
    return A_inv - np.outer(y, z) / denom


def woodbury_update(
    A_inv: np.ndarray, U: np.ndarray, C: np.ndarray, V: np.ndarray
) -> np.ndarray:
    """Exact rank-k Woodbury inverse update in O(N^2 k + k^3) FLOPs."""
    k = U.shape[1]
    if k == 1:
        return sherman_morrison_rank1(A_inv, U[:, 0], V[0, :], float(C[0, 0]))
    Y = A_inv @ U          # (N, k)
    Z = V @ A_inv          # (k, N)
    C_inv = np.linalg.inv(C)
    K = C_inv + V @ Y      # (k, k) capacitance matrix
    X = np.linalg.solve(K, Z)  # (k, N)
    return A_inv - Y @ X


def woodbury_update_symmetric(
    A_inv: np.ndarray, U: np.ndarray, C: np.ndarray
) -> np.ndarray:
    """Symmetric SPD Woodbury update for (A + U C U^T)^{-1}, reusing Z = Y^T."""
    k = U.shape[1]
    Y = A_inv @ U          # (N, k)
    if k == 1:
        y = Y[:, 0]
        denom = (1.0 / float(C[0, 0])) + float(np.dot(U[:, 0], y))
        return A_inv - np.outer(y, y) / denom
    K = np.linalg.inv(C) + U.T @ Y
    X = np.linalg.solve(K, Y.T)
    return A_inv - Y @ X


def _median_ms(fn, repeats: int = 5) -> Tuple[np.ndarray, float]:
    # 1 warm-up call
    res = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return res, float(np.median(times))


def run_benchmark_grid(
    dims: Tuple[int, ...] = (64, 128, 256, 512, 1024),
    ranks: Tuple[int, ...] = (1, 4, 16),
    seed: int = 42,
) -> List[WoodburyBenchRow]:
    """Benchmark Naive Full Inv vs Woodbury Update across N in {64..1024} and k in {1, 4, 16}."""
    rows: List[WoodburyBenchRow] = []
    for i, N in enumerate(dims):
        for j, k in enumerate(ranks):
            A, A_inv, U, C, V = make_well_conditioned_problem(N, k, seed=seed + 100 * i + j)
            reps = 7 if N <= 256 else (5 if N == 512 else 3)

            W_naive, t_naive = _median_ms(lambda: naive_inv_update(A, U, C, V), repeats=reps)
            W_wood, t_wood = _median_ms(lambda: woodbury_update(A_inv, U, C, V), repeats=reps)

            rel_err = float(np.linalg.norm(W_wood - W_naive, "fro") / np.linalg.norm(W_naive, "fro"))
            A_new = A + (U @ C) @ V
            right_res = float(np.linalg.norm(A_new @ W_wood - np.eye(N), ord=2))

            f_naive = full_inv_flops(N)
            f_wood = woodbury_flops(N, k, symmetric=False)
            rows.append(
                WoodburyBenchRow(
                    N=N,
                    k=k,
                    naive_ms=t_naive,
                    woodbury_ms=t_wood,
                    rel_frob_err=rel_err,
                    right_inv_residual=right_res,
                    naive_flops=f_naive,
                    woodbury_flops=f_wood,
                    flop_speedup=f_naive / f_wood,
                    wall_speedup=t_naive / t_wood,
                )
            )
    return rows


def run_online_rls_stream(
    N: int = 512, steps: int = 20, k: int = 1, seed: int = 99
) -> Dict[str, float]:
    """Simulate 20 sequential online RLS / Test-Time Training updates: A_t = A_{t-1} + U_t U_t^T."""
    rng = np.random.default_rng(seed)
    A0 = 2.0 * np.eye(N, dtype=np.float64)
    A_inv_curr = 0.5 * np.eye(N, dtype=np.float64)
    A_curr = A0.copy()
    C_eye = np.eye(k, dtype=np.float64)
    updates = [rng.standard_normal((N, k)) / np.sqrt(N) for _ in range(steps)]

    t0 = time.perf_counter()
    for U in updates:
        A_inv_curr = woodbury_update_symmetric(A_inv_curr, U, C_eye)
    wood_total_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    W_ref = None
    for U in updates:
        A_curr = A_curr + U @ U.T
        W_ref = np.linalg.inv(A_curr)
    naive_total_ms = (time.perf_counter() - t0) * 1000.0

    assert W_ref is not None
    drift = float(np.linalg.norm(A_inv_curr - W_ref, "fro") / np.linalg.norm(W_ref, "fro"))
    return {
        "N": float(N),
        "steps": float(steps),
        "k": float(k),
        "woodbury_total_ms": wood_total_ms,
        "naive_total_ms": naive_total_ms,
        "wall_speedup": naive_total_ms / wood_total_ms,
        "cumulative_rel_drift": drift,
    }


def main() -> None:
    print("=== Sherman-Morrison-Woodbury vs Naive Full Inversion (N=64..1024, k=1..16) ===\n")
    rows = run_benchmark_grid()
    header = (
        f"{'N':>5} | {'k':>2} | {'Naive ms':>9} | {'Wood ms':>8} | "
        f"{'Wall Spd':>8} | {'FLOP Spd':>8} | {'Rel Frob Err':>12} | {'||(A+UCV)W-I||':>14}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.N:5d} | {r.k:2d} | {r.naive_ms:7.3f}ms | {r.woodbury_ms:6.3f}ms | "
            f"{r.wall_speedup:7.2f}x | {r.flop_speedup:7.1f}x | {r.rel_frob_err:12.3e} | {r.right_inv_residual:14.3e}"
        )

    print("\n=== Online RLS / Test-Time Training Stream (N=512, 20 sequential rank-1 updates) ===")
    rls = run_online_rls_stream(N=512, steps=20, k=1)
    print(
        f"  Woodbury total={rls['woodbury_total_ms']:.2f}ms vs Naive={rls['naive_total_ms']:.2f}ms "
        f"({rls['wall_speedup']:.2f}x wall-clock speedup), cumulative drift={rls['cumulative_rel_drift']:.2e}"
    )


if __name__ == "__main__":
    main()
