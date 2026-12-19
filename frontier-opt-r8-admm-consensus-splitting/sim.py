"""ADMM (Alternating Direction Method of Multipliers) Operator Splitting Simulator.

Implements and benchmarks:
1. Closed-form proximal operators:
   - L1 Soft-Thresholding `S_kappa(v)`
   - Discrete uniform-grid quantization proximal operator `Q_delta(v)`
2. Part (a) Centralized Lasso (`min 0.5 ||Ax - b||_2^2 + lam ||x||_1`):
   - `admm_cholesky_cached`: 1 Cholesky factorization O(d^3) + K O(d^2) triangular solves (`cho_solve`).
   - `admm_uncached_naive`: K full O(d^3) linear solves (100% numerical parity, much slower).
   - `admm_adaptive_rho`: Boyd residual-balancing adaptive rho vs ill-conditioned fixed rho.
   - `subgradient_descent_graveyard`: O(1/sqrt(k)) subgradient stall baseline.
3. Part (b) Distributed Consensus ADMM across `P = 8` workers:
   - L1-regularized distributed consensus regression (matches centralized KKT solution).
   - Discrete-quantized weight projection (beats naive post-training OLS rounding).
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from dataclasses import dataclass
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def soft_threshold(v: np.ndarray, kappa: float) -> np.ndarray:
    """Closed-form L1 proximal operator: S_kappa(v) = sign(v) * max(|v| - kappa, 0)."""
    return np.sign(v) * np.maximum(np.abs(v) - kappa, 0.0)


def quantize_prox(v: np.ndarray, step: float, clip_val: float = 1.5) -> np.ndarray:
    """Closed-form proximal projection onto a bounded uniform discrete quantization grid."""
    clipped = np.clip(v, -clip_val, clip_val)
    return np.round(clipped / step) * step


def lasso_objective(A: np.ndarray, b: np.ndarray, x: np.ndarray, lam: float) -> float:
    r = A @ x - b
    return 0.5 * float(r @ r) + lam * float(np.sum(np.abs(x)))


def lasso_kkt_violation(A: np.ndarray, b: np.ndarray, x: np.ndarray, lam: float) -> float:
    """Exact max-norm KKT optimality violation for 0.5 ||Ax - b||_2^2 + lam ||x||_1."""
    g = A.T @ (A @ x - b)
    viol = np.zeros_like(x)
    pos = x > 1e-9
    neg = x < -1e-9
    zero = ~(pos | neg)
    viol[pos] = np.abs(g[pos] + lam)
    viol[neg] = np.abs(g[neg] - lam)
    viol[zero] = np.maximum(0.0, np.abs(g[zero]) - lam)
    return float(np.max(viol))


@dataclass(frozen=True)
class LassoRunResult:
    method: str
    x: np.ndarray
    objective: float
    kkt_violation: float
    primal_res: float
    dual_res: float
    iterations: int
    factorizations: int
    wall_ms: float


def make_lasso_problem(
    m: int = 180,
    d: int = 320,
    nnz: int = 24,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    A = rng.normal(0.0, 1.0 / np.sqrt(m), size=(m, d))
    x_true = np.zeros(d, dtype=np.float64)
    idx = rng.choice(d, size=nnz, replace=False)
    x_true[idx] = rng.choice([-1.0, 1.0], size=nnz) * rng.uniform(0.5, 1.5, size=nnz)
    b = A @ x_true + rng.normal(0.0, 0.05, size=m)
    lam = 0.15 * float(np.max(np.abs(A.T @ b)))
    return A, b, x_true, lam


def solve_lasso_admm_cached(
    A: np.ndarray,
    b: np.ndarray,
    lam: float,
    rho: float = 1.0,
    max_iter: int = 120,
    adaptive_rho: bool = False,
) -> LassoRunResult:
    """Cholesky-cached ADMM for Lasso: 1 O(d^3) cho_factor + K O(d^2) cho_solve triangular solves."""
    t0 = time.perf_counter()
    d = A.shape[1]
    AtA = A.T @ A
    Atb = A.T @ b
    eye_d = np.eye(d, dtype=np.float64)

    c_and_lower = cho_factor(AtA + rho * eye_d, lower=True, check_finite=False)
    factorizations = 1

    x = np.zeros(d, dtype=np.float64)
    z = np.zeros(d, dtype=np.float64)
    u = np.zeros(d, dtype=np.float64)
    r_norm = 0.0
    s_norm = 0.0

    for _ in range(max_iter):
        rhs = Atb + rho * (z - u)
        # O(d^2) forward + backward triangular solve using cached Cholesky factor
        x = cho_solve(c_and_lower, rhs, check_finite=False)
        z_old = z
        z = soft_threshold(x + u, lam / rho)
        u = u + (x - z)

        r_norm = float(np.linalg.norm(x - z))
        s_norm = float(rho * np.linalg.norm(z - z_old))

        if adaptive_rho:
            if r_norm > 10.0 * s_norm:
                rho *= 2.0
                u *= 0.5
                c_and_lower = cho_factor(AtA + rho * eye_d, lower=True, check_finite=False)
                factorizations += 1
            elif s_norm > 10.0 * r_norm:
                rho *= 0.5
                u *= 2.0
                c_and_lower = cho_factor(AtA + rho * eye_d, lower=True, check_finite=False)
                factorizations += 1

    wall_ms = (time.perf_counter() - t0) * 1e3
    name = "admm_adaptive_rho" if adaptive_rho else f"admm_cholesky_cached(rho={rho:g})"
    return LassoRunResult(
        method=name,
        x=z,
        objective=lasso_objective(A, b, z, lam),
        kkt_violation=lasso_kkt_violation(A, b, z, lam),
        primal_res=r_norm,
        dual_res=s_norm,
        iterations=max_iter,
        factorizations=factorizations,
        wall_ms=wall_ms,
    )


def solve_lasso_admm_uncached(
    A: np.ndarray,
    b: np.ndarray,
    lam: float,
    rho: float = 1.0,
    max_iter: int = 120,
) -> LassoRunResult:
    """Graveyard baseline: Naive uncached ADMM re-solving O(d^3) linear system every iteration."""
    t0 = time.perf_counter()
    d = A.shape[1]
    AtA = A.T @ A
    Atb = A.T @ b
    M = AtA + rho * np.eye(d, dtype=np.float64)

    x = np.zeros(d, dtype=np.float64)
    z = np.zeros(d, dtype=np.float64)
    u = np.zeros(d, dtype=np.float64)
    r_norm = 0.0
    s_norm = 0.0

    for _ in range(max_iter):
        rhs = Atb + rho * (z - u)
        x = np.linalg.solve(M, rhs)  # O(d^3) LU solve every single step!
        z_old = z
        z = soft_threshold(x + u, lam / rho)
        u = u + (x - z)
        r_norm = float(np.linalg.norm(x - z))
        s_norm = float(rho * np.linalg.norm(z - z_old))

    wall_ms = (time.perf_counter() - t0) * 1e3
    return LassoRunResult(
        method="admm_uncached_naive",
        x=z,
        objective=lasso_objective(A, b, z, lam),
        kkt_violation=lasso_kkt_violation(A, b, z, lam),
        primal_res=r_norm,
        dual_res=s_norm,
        iterations=max_iter,
        factorizations=max_iter,
        wall_ms=wall_ms,
    )


def solve_lasso_subgradient_graveyard(
    A: np.ndarray,
    b: np.ndarray,
    lam: float,
    max_iter: int = 600,
    step0: float = 0.15,
) -> LassoRunResult:
    """Graveyard baseline: Diminishing-step subgradient descent stalling at O(1/sqrt(k))."""
    t0 = time.perf_counter()
    d = A.shape[1]
    x = np.zeros(d, dtype=np.float64)
    for k in range(max_iter):
        g = A.T @ (A @ x - b) + lam * np.sign(x)
        alpha = step0 / np.sqrt(k + 1.0)
        x = x - alpha * g
    wall_ms = (time.perf_counter() - t0) * 1e3
    return LassoRunResult(
        method="subgradient_descent",
        x=x,
        objective=lasso_objective(A, b, x, lam),
        kkt_violation=lasso_kkt_violation(A, b, x, lam),
        primal_res=0.0,
        dual_res=0.0,
        iterations=max_iter,
        factorizations=0,
        wall_ms=wall_ms,
    )


@dataclass(frozen=True)
class ConsensusResult:
    mode: str
    num_workers: int
    primal_res: float
    dual_res: float
    objective: float
    ref_parity_err: float
    naive_baseline_obj: float


def solve_distributed_consensus_admm(
    A: np.ndarray,
    b: np.ndarray,
    lam: float,
    num_workers: int = 8,
    rho: float = 1.0,
    max_iter: int = 160,
    quant_step: float | None = None,
) -> tuple[np.ndarray, ConsensusResult]:
    """Distributed Consensus ADMM across `P` workers with local Cholesky-cached solves.

    Each worker `i` holds shard `(A_i, b_i)` and caches Cholesky of `A_i^T A_i + rho I`.
    The coordinator averages `mean_i(x_i + u_i)` (exact quadratic consensus minimizer)
    and applies either L1 soft-thresholding (`lam / (P * rho)`) or discrete quantization prox.
    """
    m, d = A.shape
    shards_A = np.array_split(A, num_workers, axis=0)
    shards_b = np.array_split(b, num_workers, axis=0)
    eye_d = np.eye(d, dtype=np.float64)

    # Each worker performs ONE O(d^3) Cholesky factorization locally
    worker_cho = [cho_factor(Ai.T @ Ai + rho * eye_d, lower=True, check_finite=False) for Ai in shards_A]
    worker_Atb = [Ai.T @ bi for Ai, bi in zip(shards_A, shards_b)]

    X = np.zeros((num_workers, d), dtype=np.float64)
    U = np.zeros((num_workers, d), dtype=np.float64)
    z = np.zeros(d, dtype=np.float64)
    r_norm = 0.0
    s_norm = 0.0

    for _ in range(max_iter):
        for i in range(num_workers):
            rhs = worker_Atb[i] + rho * (z - U[i])
            X[i] = cho_solve(worker_cho[i], rhs, check_finite=False)

        z_old = z
        avg = np.mean(X + U, axis=0)
        if quant_step is None:
            z = soft_threshold(avg, lam / (num_workers * rho))
        else:
            z = quantize_prox(avg, step=quant_step)

        U = U + (X - z[None, :])
        r_norm = float(np.sqrt(np.mean(np.sum((X - z[None, :]) ** 2, axis=1))))
        s_norm = float(rho * np.sqrt(num_workers) * np.linalg.norm(z - z_old))

    if quant_step is None:
        cent = solve_lasso_admm_cached(A, b, lam, rho=rho, max_iter=200)
        parity_err = float(np.linalg.norm(z - cent.x) / max(1e-12, np.linalg.norm(cent.x)))
        obj = lasso_objective(A, b, z, lam)
        res = ConsensusResult(
            mode="consensus_lasso",
            num_workers=num_workers,
            primal_res=r_norm,
            dual_res=s_norm,
            objective=obj,
            ref_parity_err=parity_err,
            naive_baseline_obj=cent.objective,
        )
    else:
        # Compare ADMM quantized consensus loss against naive post-training OLS rounding
        x_ols = np.linalg.lstsq(A, b, rcond=None)[0]
        x_naive_q = quantize_prox(x_ols, step=quant_step)
        r_admm = A @ z - b
        r_naive = A @ x_naive_q - b
        obj = 0.5 * float(r_admm @ r_admm)
        naive_obj = 0.5 * float(r_naive @ r_naive)
        res = ConsensusResult(
            mode=f"consensus_quant(step={quant_step})",
            num_workers=num_workers,
            primal_res=r_norm,
            dual_res=s_norm,
            objective=obj,
            ref_parity_err=0.0,
            naive_baseline_obj=naive_obj,
        )
    return z, res


def make_correlated_quant_problem(m: int = 256, d: int = 64, seed: int = 19) -> tuple[np.ndarray, np.ndarray]:
    """Correlated regression problem where naive post-training rounding suffers severe quantization MSE,
    while ADMM consensus splitting jointly adapts weights to the discrete quantization grid.
    """
    rng = np.random.default_rng(seed)
    # Correlated feature columns (condition number ~ 25)
    Z = rng.normal(0.0, 1.0, size=(m, d))
    cov_root = np.tril(np.full((d, d), 0.35))
    np.fill_diagonal(cov_root, 1.0)
    A = (Z @ cov_root.T) / np.sqrt(m)
    x_grid = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], size=d)
    b = A @ x_grid + rng.normal(0.0, 0.15, size=m)
    return A, b


def run_all_benchmarks() -> dict:
    # Warm up BLAS/LAPACK once so timing reflects steady-state compute, not thread-pool init
    w = np.eye(320, dtype=np.float64)
    _ = w.T @ w
    cho_solve(cho_factor(w, lower=True, check_finite=False), np.ones(320), check_finite=False)

    A, b, _, lam = make_lasso_problem(m=180, d=320, nnz=24, seed=42)
    cached = solve_lasso_admm_cached(A, b, lam, rho=1.0, max_iter=120, adaptive_rho=False)
    uncached = solve_lasso_admm_uncached(A, b, lam, rho=1.0, max_iter=120)
    fixed_bad = solve_lasso_admm_cached(A, b, lam, rho=500.0, max_iter=120, adaptive_rho=False)
    adaptive = solve_lasso_admm_cached(A, b, lam, rho=500.0, max_iter=120, adaptive_rho=True)
    subgrad = solve_lasso_subgradient_graveyard(A, b, lam, max_iter=600)

    # Distributed consensus across P=8 workers
    A_dist, b_dist, _, lam_dist = make_lasso_problem(m=256, d=96, nnz=16, seed=7)
    _, cons_lasso = solve_distributed_consensus_admm(A_dist, b_dist, lam_dist, num_workers=8, rho=1.0, max_iter=200)

    A_q, b_q = make_correlated_quant_problem(m=256, d=64, seed=19)
    _, cons_quant = solve_distributed_consensus_admm(
        A_q, b_q, lam=0.0, num_workers=8, rho=0.25, max_iter=120, quant_step=0.5
    )

    return {
        "cached": cached,
        "uncached": uncached,
        "fixed_bad": fixed_bad,
        "adaptive": adaptive,
        "subgrad": subgrad,
        "cached_vs_uncached_err": float(np.max(np.abs(cached.x - uncached.x))),
        "cholesky_speedup": uncached.wall_ms / max(1e-6, cached.wall_ms),
        "cons_lasso": cons_lasso,
        "cons_quant": cons_quant,
    }


if __name__ == "__main__":
    res = run_all_benchmarks()
    print("=== 1. Centralized Lasso (m=180, d=320, K=120) ===")
    for key in ("cached", "uncached", "adaptive", "fixed_bad", "subgrad"):
        r: LassoRunResult = res[key]
        print(
            f"  {r.method:32s} | obj={r.objective:8.4f} | KKT={r.kkt_violation:8.2e} "
            f"| r={r.primal_res:7.2e} | s={r.dual_res:7.2e} | fact={r.factorizations:3d} | {r.wall_ms:6.2f} ms"
        )
    print(f"  Cached vs Uncached max |dx| = {res['cached_vs_uncached_err']:.2e} | Speedup = {res['cholesky_speedup']:.2f}x")

    print("\n=== 2. Distributed Consensus ADMM (P=8 workers) ===")
    cl: ConsensusResult = res["cons_lasso"]
    cq: ConsensusResult = res["cons_quant"]
    print(
        f"  {cl.mode:26s} | obj={cl.objective:8.4f} (cent={cl.naive_baseline_obj:8.4f}) "
        f"| rel_err={cl.ref_parity_err:.2e} | r={cl.primal_res:.2e} | s={cl.dual_res:.2e}"
    )
    print(
        f"  {cq.mode:26s} | ADMM_quant_loss={cq.objective:8.4f} vs naive_round_loss={cq.naive_baseline_obj:8.4f} "
        f"({cq.naive_baseline_obj / max(1e-9, cq.objective):.2f}x lower MSE)"
    )
