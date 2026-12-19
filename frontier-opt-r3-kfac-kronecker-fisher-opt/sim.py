"""
K-FAC & Shampoo Kronecker-Factored Second-Order Preconditioning Simulator
(frontier-opt-r3-kfac-kronecker-fisher-opt)

Compares:
  1. Materialized Full Kronecker Fisher: (A ⊗ B)^{-1} vec(G)          [O(d^6) FLOPs, O(d^4) mem]
  2. Factored K-FAC Kronecker Identity:  vec(B^{-1} G A^{-1})         [O(d^3) FLOPs, O(d^2) mem]
  3. Materialized Shampoo Inv-Sqrt:      (A ⊗ B)^{-1/2} vec(G)        [O(d^6) FLOPs, O(d^4) mem]
  4. Factored Shampoo Coupled NS:        vec(B^{-1/2} G A^{-1/2})     [O(K d^3) GEMM-only, O(d^2) mem]

Convention:
  Column-major vectorization vec(X) = X.reshape(-1, order='F') satisfies
      (A ⊗ B) vec(X) = vec(B X A^T)
  so for symmetric positive definite (SPD) Fisher factors A, B:
      (A ⊗ B)^{-1}   vec(G) = vec(B^{-1}   G A^{-1})
      (A ⊗ B)^{-1/2} vec(G) = vec(B^{-1/2} G A^{-1/2})
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def vec(X: np.ndarray) -> np.ndarray:
    """Column-major vectorization vec(X)."""
    return X.reshape(-1, order="F")


def unvec(v: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Inverse of column-major vec."""
    return v.reshape((rows, cols), order="F")


def make_spd_fisher_factors(
    d: int,
    batch_size: int = 256,
    damping: float = 0.05,
    seed: int = 20261218,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic damped SPD activation/gradient Fisher factors A, B and gradient G."""
    rng = np.random.default_rng(seed + d)
    # Realistic decaying spectrum (eigenvalue decay typical of transformer hidden states)
    decay = np.linspace(1.0, 0.15, d)
    X = (rng.standard_normal((d, batch_size)) * decay[:, None])
    S = (rng.standard_normal((d, batch_size)) * decay[:, None])
    A = (X @ X.T) / batch_size + damping * np.eye(d, dtype=np.float64)
    B = (S @ S.T) / batch_size + damping * np.eye(d, dtype=np.float64)
    # Enforce exact floating-point symmetry
    A = 0.5 * (A + A.T)
    B = 0.5 * (B + B.T)
    G = rng.standard_normal((d, d))
    return A, B, G


# ---------------------------------------------------------------------------
# 1. K-FAC: Materialized (A ⊗ B)^{-1} vec(G) vs Factored vec(B^{-1} G A^{-1})
# ---------------------------------------------------------------------------

def kfac_materialized(A: np.ndarray, B: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Exact materialized Kronecker Fisher solve: unvec((A ⊗ B)^{-1} vec(G))."""
    d = A.shape[0]
    F = np.kron(A, B)  # (d^2, d^2) — O(d^4) memory
    c_and_lower = cho_factor(F, lower=True, check_finite=False)  # O(d^6 / 3) FLOPs
    sol = cho_solve(c_and_lower, vec(G), check_finite=False)
    return unvec(sol, d, d)


def kfac_factored(A: np.ndarray, B: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Kronecker-identity factored solve: B^{-1} G A^{-1} in O(d^3) FLOPs."""
    cA = cho_factor(A, lower=True, check_finite=False)
    cB = cho_factor(B, lower=True, check_finite=False)
    # Solve B Y = G  ->  Y = B^{-1} G
    Y = cho_solve(cB, G, check_finite=False)
    # Solve A X^T = Y^T  ->  X = Y A^{-1} = B^{-1} G A^{-1}
    X = cho_solve(cA, Y.T, check_finite=False).T
    return X


# ---------------------------------------------------------------------------
# 2. Shampoo: Materialized (A ⊗ B)^{-1/2} vs Coupled Newton-Schulz B^{-1/2} G A^{-1/2}
# ---------------------------------------------------------------------------

def shampoo_materialized_eigh(A: np.ndarray, B: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Exact materialized Shampoo inverse square-root via dense eigh(A ⊗ B)."""
    d = A.shape[0]
    F = np.kron(A, B)
    evals, evecs = np.linalg.eigh(F)
    v = vec(G)
    sol = evecs @ ((evecs.T @ v) / np.sqrt(evals))
    return unvec(sol, d, d)


def coupled_newton_schulz_inv_sqrt(
    M: np.ndarray,
    tol: float = 1e-13,
    max_iters: int = 40,
    scale: bool = True,
) -> Tuple[np.ndarray, int, float]:
    """
    Coupled Newton-Schulz iteration for M^{-1/2} (GEMM-only, zero eigendecomposition):
        Y_0 = M / c,   Z_0 = I,   where c = ||M||_F (guarantees spectrum in (0, 1])
        T_k = 0.5 * (3 I - Z_k Y_k)
        Y_{k+1} = Y_k T_k,   Z_{k+1} = T_k Z_k
    Converges quadratically: Z_k -> (M/c)^{-1/2}, so M^{-1/2} = c^{-1/2} Z_k.
    """
    d = M.shape[0]
    I = np.eye(d, dtype=np.float64)
    c = float(np.linalg.norm(M, ord="fro")) if scale else 1.0
    Y = M / c
    Z = I.copy()
    resid = float("inf")
    iters = 0
    for k in range(1, max_iters + 1):
        iters = k
        ZY = Z @ Y
        resid = float(np.linalg.norm(I - ZY, ord="fro"))
        if not np.isfinite(resid):
            return Z, iters, resid
        if resid < tol:
            break
        T = 0.5 * (3.0 * I - ZY)
        Y = Y @ T
        Z = T @ Z
    inv_sqrt = Z / np.sqrt(c)
    return inv_sqrt, iters, resid


def shampoo_coupled_ns(
    A: np.ndarray,
    B: np.ndarray,
    G: np.ndarray,
    tol: float = 1e-13,
    max_iters: int = 40,
) -> Tuple[np.ndarray, int]:
    """Factored Shampoo preconditioning B^{-1/2} G A^{-1/2} via Coupled Newton-Schulz."""
    A_inv_sqrt, itA, _ = coupled_newton_schulz_inv_sqrt(A, tol=tol, max_iters=max_iters)
    B_inv_sqrt, itB, _ = coupled_newton_schulz_inv_sqrt(B, tol=tol, max_iters=max_iters)
    out = B_inv_sqrt @ G @ A_inv_sqrt
    return out, max(itA, itB)


# ---------------------------------------------------------------------------
# 3. Analytical FLOP & Memory Models + Wall-Clock Benchmarks
# ---------------------------------------------------------------------------

def analytical_kfac_flops_materialized(d: int) -> float:
    """FLOPs for kron(A,B) + Cholesky(d^2 x d^2) + triangular solves."""
    n = float(d * d)
    return (n ** 3) / 3.0 + 3.0 * (n ** 2)


def analytical_kfac_flops_factored(d: int) -> float:
    """FLOPs for 2x Cholesky(d x d) + 2x d-RHS triangular solves."""
    df = float(d)
    return (2.0 / 3.0) * (df ** 3) + 4.0 * (df ** 3)


def analytical_shampoo_flops_materialized(d: int) -> float:
    """FLOPs for dense symmetric eigh(d^2 x d^2) (~9 n^3)."""
    n = float(d * d)
    return 9.0 * (n ** 3)


def analytical_shampoo_flops_coupled_ns(d: int, iters: int) -> float:
    """FLOPs for 2 factors x (iters x 3 GEMMs of 2 d^3) + 2 precond GEMMs (4 d^3)."""
    df = float(d)
    return (12.0 * iters + 4.0) * (df ** 3)


def memory_bytes_materialized_fp64(d: int) -> int:
    """FP64 bytes to store materialized (A ⊗ B) of shape (d^2, d^2)."""
    return 8 * (d ** 4)


def memory_bytes_factored_fp64(d: int) -> int:
    """FP64 bytes to store separate factors A and B of shape (d, d)."""
    return 16 * (d ** 2)


@dataclass
class DimBenchmark:
    d: int
    kfac_max_err: float | None
    shampoo_max_err: float | None
    ns_iters: int
    kfac_flop_ratio: float
    shampoo_flop_ratio: float
    mem_ratio: float
    mem_mat_mb: float
    mem_fac_mb: float
    kfac_mat_ms: float | None
    kfac_fac_ms: float
    shampoo_ns_ms: float
    wall_speedup: float | None


def run_benchmark_suite(
    dims: Tuple[int, ...] = (8, 16, 24, 32, 64, 100, 128, 256),
    max_materialize_d: int = 32,
) -> List[DimBenchmark]:
    # Warm up BLAS/LAPACK once for fair micro-benchmarking
    _Aw, _Bw, _Gw = make_spd_fisher_factors(8)
    _ = kfac_factored(_Aw, _Bw, _Gw)
    _ = kfac_materialized(_Aw, _Bw, _Gw)

    results: List[DimBenchmark] = []
    for d in dims:
        A, B, G = make_spd_fisher_factors(d)

        # Factored K-FAC timing
        t0 = time.perf_counter()
        out_kfac_fac = kfac_factored(A, B, G)
        kfac_fac_ms = (time.perf_counter() - t0) * 1e3

        # Factored Shampoo Coupled NS timing
        t0 = time.perf_counter()
        out_shampoo_ns, ns_iters = shampoo_coupled_ns(A, B, G)
        shampoo_ns_ms = (time.perf_counter() - t0) * 1e3

        kfac_err: float | None = None
        shampoo_err: float | None = None
        kfac_mat_ms: float | None = None
        wall_speedup: float | None = None

        if d <= max_materialize_d:
            t0 = time.perf_counter()
            out_kfac_mat = kfac_materialized(A, B, G)
            kfac_mat_ms = (time.perf_counter() - t0) * 1e3
            kfac_err = float(np.max(np.abs(out_kfac_mat - out_kfac_fac)))
            wall_speedup = kfac_mat_ms / max(kfac_fac_ms, 1e-6)

            out_shampoo_mat = shampoo_materialized_eigh(A, B, G)
            shampoo_err = float(np.max(np.abs(out_shampoo_mat - out_shampoo_ns)))

        kfac_flop_ratio = analytical_kfac_flops_materialized(d) / analytical_kfac_flops_factored(d)
        shampoo_flop_ratio = analytical_shampoo_flops_materialized(d) / analytical_shampoo_flops_coupled_ns(d, ns_iters)
        mem_mat = memory_bytes_materialized_fp64(d)
        mem_fac = memory_bytes_factored_fp64(d)

        results.append(
            DimBenchmark(
                d=d,
                kfac_max_err=kfac_err,
                shampoo_max_err=shampoo_err,
                ns_iters=ns_iters,
                kfac_flop_ratio=kfac_flop_ratio,
                shampoo_flop_ratio=shampoo_flop_ratio,
                mem_ratio=mem_mat / mem_fac,
                mem_mat_mb=mem_mat / (1024.0 ** 2),
                mem_fac_mb=mem_fac / (1024.0 ** 2),
                kfac_mat_ms=kfac_mat_ms,
                kfac_fac_ms=kfac_fac_ms,
                shampoo_ns_ms=shampoo_ns_ms,
                wall_speedup=wall_speedup,
            )
        )
    return results


# ---------------------------------------------------------------------------
# 4. Graveyard Diagnostic Probes (Quantitative Failure Boundaries)
# ---------------------------------------------------------------------------

def probe_unscaled_ns_divergence() -> Dict[float, str]:
    """
    Exact spectral basin of unscaled Coupled Newton-Schulz f(x) = x(3-x)^2/4:
      - (0, 3): converges to +M^{-1/2}
      - x = 3:  collapses to 0 matrix (T_0 = 0)
      - (3, 5): sign-flip catastrophe -> converges to -M^{-1/2} (gradient ascent!)
      - x > 5:  super-exponential divergence to inf/NaN
    """
    outcomes: Dict[float, str] = {}
    with np.errstate(over="ignore", invalid="ignore"):
        for lam_max in (0.5, 2.5, 3.0, 4.0, 5.5):
            M = np.diag([0.5, lam_max])
            exact = np.diag([0.5 ** -0.5, lam_max ** -0.5])
            Z, _, resid = coupled_newton_schulz_inv_sqrt(M, tol=1e-12, max_iters=25, scale=False)
            if not np.isfinite(resid) or not np.all(np.isfinite(Z)):
                outcomes[lam_max] = "diverged_nan"
            elif resid > 1e-3:
                outcomes[lam_max] = "collapsed_zero"
            elif float(np.max(np.abs(Z - exact))) > 1e-3:
                outcomes[lam_max] = "sign_flip_ascent"
            else:
                outcomes[lam_max] = "converged_exact"
    return outcomes


def probe_ns_iteration_truncation(d: int = 32) -> Dict[int, float]:
    """Shows residual error vs Coupled NS iteration budget K."""
    A, B, G = make_spd_fisher_factors(d)
    exact = shampoo_materialized_eigh(A, B, G)
    errs: Dict[int, float] = {}
    for k in (4, 8, 12, 16, 20):
        A_is, _, _ = coupled_newton_schulz_inv_sqrt(A, tol=0.0, max_iters=k)
        B_is, _, _ = coupled_newton_schulz_inv_sqrt(B, tol=0.0, max_iters=k)
        approx = B_is @ G @ A_is
        errs[k] = float(np.max(np.abs(exact - approx)))
    return errs


def print_report(results: List[DimBenchmark]) -> None:
    hdr = (
        f"{'d':>4} | {'KFAC_Err':>10} {'Shamp_Err':>10} {'NS_It':>5} | "
        f"{'KFAC_FLOPx':>12} {'Shamp_FLOPx':>12} {'Mem_x':>9} | "
        f"{'MatMem':>10} {'FacMem':>8} {'Wall_x':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        ke = f"{r.kfac_max_err:.2e}" if r.kfac_max_err is not None else "OOM/skip"
        se = f"{r.shampoo_max_err:.2e}" if r.shampoo_max_err is not None else "OOM/skip"
        ws = f"{r.wall_speedup:7.1f}x" if r.wall_speedup is not None else "   N/A"
        mat_str = (
            f"{r.mem_mat_mb / 1024.0:7.2f} GB"
            if r.mem_mat_mb >= 1024.0
            else f"{r.mem_mat_mb:7.2f} MB"
        )
        fac_str = f"{r.mem_fac_mb:5.3f} MB"
        print(
            f"{r.d:>4} | {ke:>10} {se:>10} {r.ns_iters:>5} | "
            f"{r.kfac_flop_ratio:>11,.1f}x {r.shampoo_flop_ratio:>11,.1f}x {r.mem_ratio:>8,.0f}x | "
            f"{mat_str:>10} {fac_str:>8} {ws:>8}"
        )


if __name__ == "__main__":
    res = run_benchmark_suite()
    print_report(res)
    print("\nUnscaled NS Divergence (lam_max -> diverged):", probe_unscaled_ns_divergence())
    print("NS Iteration Truncation Error (d=32, K -> max_err):",
          {k: f"{v:.2e}" for k, v in probe_ns_iteration_truncation(32).items()})
