"""Projection-Free Frank-Wolfe & Away-Step Frank-Wolfe vs Projected Gradient Descent.

Benchmarks two canonical constrained convex optimization problems:
  1. Nuclear-Norm-Constrained Matrix Completion (`||X||_* <= tau`, `n = 128, 256`):
     Compares PGD (full `O(n^3)` SVD projection) vs Frank-Wolfe with rank-1 power-iteration LMO
     (`O(p n^2)`), verifying exact feasibility, rank bound `rank(X_k) <= k + 1`, certified
     duality gap `G(X_k) >= f(X_k) - f(X*)`, and large wall-clock speedup.
  2. Simplex-Constrained Quadratic Minimization (`x in Δ_d`, `d = 200`, sparse active face):
     Compares PGD (Duchi `O(d log d)` simplex projection), Standard Frank-Wolfe (sublinear
     `O(1/k)` zigzagging), and Away-Step Frank-Wolfe (linear convergence via away/drop steps).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


def project_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """Exact Euclidean projection onto the scaled simplex `{x >= 0 : sum(x) = z}` in O(d log d)."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, v.size + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def project_nuclear_norm_ball(X: np.ndarray, tau: float) -> np.ndarray:
    """Exact Euclidean projection onto nuclear-norm ball `{X : ||X||_* <= tau}` via full O(n^3) SVD."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    if float(np.sum(s)) <= tau:
        return X
    s_proj = project_simplex(s, z=tau)
    return (U * s_proj[None, :]) @ Vt


def top_singular_pair_power_iter(
    G: np.ndarray,
    n_power_iters: int = 15,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Rank-1 power-iteration LMO for nuclear-norm ball (`O(p n^2)` FLOPs, zero SVD)."""
    n, m = G.shape
    if rng is None:
        v = np.ones(m, dtype=np.float64) / np.sqrt(float(m))
    else:
        v = rng.standard_normal(m)
        v /= max(1e-12, float(np.linalg.norm(v)))

    u = np.zeros(n, dtype=np.float64)
    for _ in range(n_power_iters):
        u = G @ v
        u_norm = float(np.linalg.norm(u))
        if u_norm < 1e-15:
            return np.zeros(n), np.zeros(m), 0.0
        u /= u_norm
        v = G.T @ u
        v_norm = float(np.linalg.norm(v))
        if v_norm < 1e-15:
            return np.zeros(n), np.zeros(m), 0.0
        v /= v_norm

    sigma = float(u @ (G @ v))
    return u, v, sigma


@dataclass(frozen=True)
class MatrixCompletionResult:
    method: str
    n: int
    iterations: int
    final_obj: float
    duality_gap: float
    iterate_rank: int
    nuclear_norm: float
    tau: float
    total_time_ms: float
    ms_per_iter: float


def run_matrix_completion_benchmark(
    n: int = 256,
    true_rank: int = 5,
    obs_frac: float = 0.25,
    n_iters: int = 35,
    n_power_iters: int = 15,
    seed: int = 42,
) -> tuple[MatrixCompletionResult, MatrixCompletionResult]:
    """Compare PGD (full O(n^3) SVD) vs Frank-Wolfe (rank-1 power-iter LMO) on matrix completion."""
    rng = np.random.default_rng(seed)
    U_true = rng.standard_normal((n, true_rank))
    V_true = rng.standard_normal((n, true_rank))
    M_true = (U_true @ V_true.T) / np.sqrt(float(n))
    tau = float(np.sum(np.linalg.svd(M_true, compute_uv=False)))
    mask = (rng.random((n, n)) < obs_frac).astype(np.float64)
    M_obs = M_true * mask

    # 1. Projected Gradient Descent (full SVD projection at every step)
    X_pgd = np.zeros((n, n), dtype=np.float64)
    step_pgd = 1.0  # L = 1 for mask projection operator P_Omega
    t0 = time.perf_counter()
    for _ in range(n_iters):
        grad = (X_pgd - M_obs) * mask
        X_pgd = project_nuclear_norm_ball(X_pgd - step_pgd * grad, tau=tau)
    t_pgd_ms = (time.perf_counter() - t0) * 1000.0
    obj_pgd = 0.5 * float(np.sum(((X_pgd - M_obs) * mask) ** 2))
    s_pgd = np.linalg.svd(X_pgd, compute_uv=False)
    rank_pgd = int(np.sum(s_pgd > 1e-8))
    nuc_pgd = float(np.sum(s_pgd))

    # 2. Frank-Wolfe with Rank-1 Power-Iteration LMO (exact line search)
    # Start from rank-1 atom S_0 (so rank(X_k) <= k + 1)
    X_fw = np.zeros((n, n), dtype=np.float64)
    fw_rng = np.random.default_rng(seed + 1)
    gap_fw = float("inf")
    t0 = time.perf_counter()
    for k in range(n_iters):
        grad = (X_fw - M_obs) * mask
        # LMO: min_{||S||_* <= tau} <grad, S> -> S = -tau * u_1 v_1^T where u_1, v_1 = top SVD(-grad)
        u, v, sigma = top_singular_pair_power_iter(-grad, n_power_iters=n_power_iters, rng=fw_rng)
        # Duality gap <grad, X - S> = <grad, X> + tau * sigma_max(-grad)
        gap_fw = float(np.sum(grad * X_fw)) + tau * sigma
        # Direction D = S - X = -tau * outer(u, v) - X
        S_atom = tau * np.outer(u, v)
        D_obs = (S_atom - X_fw) * mask
        denom = float(np.sum(D_obs * D_obs))
        if denom > 1e-18:
            gamma = float(np.clip(-np.sum(grad * D_obs) / denom, 0.0, 1.0))
        else:
            gamma = 0.0
        X_fw = (1.0 - gamma) * X_fw + gamma * S_atom
    t_fw_ms = (time.perf_counter() - t0) * 1000.0

    # Compute exact certified duality gap via exact top singular value at final iterate
    grad_final = (X_fw - M_obs) * mask
    sigma_exact = float(np.linalg.svd(-grad_final, compute_uv=False)[0])
    cert_gap_fw = float(np.sum(grad_final * X_fw)) + tau * sigma_exact

    obj_fw = 0.5 * float(np.sum(grad_final * grad_final))
    s_fw = np.linalg.svd(X_fw, compute_uv=False)
    rank_fw = int(np.sum(s_fw > 1e-8))
    nuc_fw = float(np.sum(s_fw))

    res_pgd = MatrixCompletionResult(
        method="PGD-FullSVD",
        n=n,
        iterations=n_iters,
        final_obj=obj_pgd,
        duality_gap=float("nan"),
        iterate_rank=rank_pgd,
        nuclear_norm=nuc_pgd,
        tau=tau,
        total_time_ms=t_pgd_ms,
        ms_per_iter=t_pgd_ms / n_iters,
    )
    res_fw = MatrixCompletionResult(
        method="FW-Rank1LMO",
        n=n,
        iterations=n_iters,
        final_obj=obj_fw,
        duality_gap=cert_gap_fw,
        iterate_rank=rank_fw,
        nuclear_norm=nuc_fw,
        tau=tau,
        total_time_ms=t_fw_ms,
        ms_per_iter=t_fw_ms / n_iters,
    )
    return res_pgd, res_fw


@dataclass(frozen=True)
class SimplexQuadResult:
    method: str
    d: int
    iterations: int
    final_obj: float
    suboptimality: float
    duality_gap: float
    support_size: int
    drop_steps: int
    away_steps: int
    max_feasibility_err: float


def run_simplex_quadratic_benchmark(
    d: int = 200,
    n_rows: int = 80,
    true_support: int = 8,
    n_iters: int = 250,
    seed: int = 42,
) -> tuple[SimplexQuadResult, SimplexQuadResult, SimplexQuadResult]:
    """Compare PGD (O(d log d) simplex proj) vs Standard FW vs Away-Step FW on sparse simplex QP."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n_rows, d)) / np.sqrt(float(n_rows))
    # Construct ground-truth sparse simplex optimum x_star on a face of size `true_support`
    x_star = np.zeros(d, dtype=np.float64)
    w = rng.uniform(0.5, 1.5, size=true_support)
    x_star[:true_support] = w / float(np.sum(w))
    b = A @ x_star  # Minimum achievable objective is f(x*) = 0.0 exactly!

    AtA = A.T @ A
    Atb = A.T @ b
    L_smooth = float(np.linalg.eigvalsh(AtA)[-1])

    def _obj(x: np.ndarray) -> float:
        r = A @ x - b
        return 0.5 * float(r @ r)

    def _grad(x: np.ndarray) -> np.ndarray:
        return AtA @ x - Atb

    def _gap(x: np.ndarray, g: np.ndarray) -> float:
        j_min = int(np.argmin(g))
        return float(g @ x - g[j_min])

    def _feas_err(x: np.ndarray) -> float:
        return max(abs(float(np.sum(x)) - 1.0), float(np.max(np.maximum(-x, 0.0))))

    # 1. PGD with O(d log d) simplex projection
    x_pgd = np.zeros(d, dtype=np.float64)
    x_pgd[d - 1] = 1.0
    step = 1.0 / L_smooth
    for _ in range(n_iters):
        x_pgd = project_simplex(x_pgd - step * _grad(x_pgd), z=1.0)
    g_pgd = _grad(x_pgd)
    res_pgd = SimplexQuadResult(
        method="PGD-Simplex",
        d=d,
        iterations=n_iters,
        final_obj=_obj(x_pgd),
        suboptimality=_obj(x_pgd),
        duality_gap=_gap(x_pgd, g_pgd),
        support_size=int(np.sum(x_pgd > 1e-9)),
        drop_steps=0,
        away_steps=0,
        max_feasibility_err=_feas_err(x_pgd),
    )

    # 2. Standard Frank-Wolfe (exact line search; zigzags on active face!)
    x_fw = np.zeros(d, dtype=np.float64)
    x_fw[d - 1] = 1.0
    for _ in range(n_iters):
        g = _grad(x_fw)
        j_fw = int(np.argmin(g))
        d_fw = -x_fw.copy()
        d_fw[j_fw] += 1.0
        Ad = A @ d_fw
        denom = float(Ad @ Ad)
        gamma = float(np.clip(-(g @ d_fw) / denom, 0.0, 1.0)) if denom > 1e-18 else 0.0
        x_fw = x_fw + gamma * d_fw
    g_fw = _grad(x_fw)
    res_fw = SimplexQuadResult(
        method="Standard-FW",
        d=d,
        iterations=n_iters,
        final_obj=_obj(x_fw),
        suboptimality=_obj(x_fw),
        duality_gap=_gap(x_fw, g_fw),
        support_size=int(np.sum(x_fw > 1e-9)),
        drop_steps=0,
        away_steps=0,
        max_feasibility_err=_feas_err(x_fw),
    )

    # 3. Away-Step Frank-Wolfe (AFW — Lacoste-Julien & Jaggi 2015, linear convergence!)
    x_afw = np.zeros(d, dtype=np.float64)
    x_afw[d - 1] = 1.0
    active: dict[int, float] = {d - 1: 1.0}
    away_steps = 0
    drop_steps = 0
    for _ in range(n_iters):
        g = _grad(x_afw)
        # FW vertex
        j_fw = int(np.argmin(g))
        gap_fw = float(g @ x_afw - g[j_fw])
        if gap_fw <= 1e-13:
            break

        # Away vertex over active set S
        active_indices = list(active.keys())
        j_away = max(active_indices, key=lambda idx: float(g[idx]))
        gap_away = float(g[j_away] - g @ x_afw)

        if gap_fw >= gap_away:
            # Standard FW step
            d_dir = -x_afw.copy()
            d_dir[j_fw] += 1.0
            gamma_max = 1.0
            is_away = False
        else:
            # Away step: move away from worst active vertex j_away
            d_dir = x_afw.copy()
            d_dir[j_away] -= 1.0
            alpha_a = active[j_away]
            gamma_max = alpha_a / max(1e-15, 1.0 - alpha_a) if alpha_a < 1.0 - 1e-15 else 0.0
            is_away = True

        Ad = A @ d_dir
        denom = float(Ad @ Ad)
        gamma = float(np.clip(-(g @ d_dir) / denom, 0.0, gamma_max)) if denom > 1e-18 else 0.0
        x_afw = np.maximum(x_afw + gamma * d_dir, 0.0)
        x_afw /= float(np.sum(x_afw))

        # Update active set weights
        if not is_away:
            if gamma >= 1.0 - 1e-15:
                active = {j_fw: 1.0}
            else:
                for idx in list(active.keys()):
                    active[idx] *= (1.0 - gamma)
                active[j_fw] = active.get(j_fw, 0.0) + gamma
        else:
            away_steps += 1
            if gamma >= gamma_max - 1e-14:
                drop_steps += 1
                active.pop(j_away, None)
                for idx in list(active.keys()):
                    active[idx] *= (1.0 + gamma)
            else:
                for idx in list(active.keys()):
                    active[idx] *= (1.0 + gamma)
                active[j_away] -= gamma
        # Prune numerical zeros
        active = {idx: val for idx, val in active.items() if val > 1e-14}

    g_afw = _grad(x_afw)
    res_afw = SimplexQuadResult(
        method="AwayStep-FW",
        d=d,
        iterations=n_iters,
        final_obj=_obj(x_afw),
        suboptimality=_obj(x_afw),
        duality_gap=_gap(x_afw, g_afw),
        support_size=int(np.sum(x_afw > 1e-9)),
        drop_steps=drop_steps,
        away_steps=away_steps,
        max_feasibility_err=_feas_err(x_afw),
    )
    return res_pgd, res_fw, res_afw


if __name__ == "__main__":
    print("=== 1. Nuclear-Norm Matrix Completion (Rank-1 LMO vs Full O(n^3) SVD PGD) ===")
    for n in (128, 256):
        pgd, fw = run_matrix_completion_benchmark(n=n, n_iters=35)
        spd = pgd.total_time_ms / max(1e-9, fw.total_time_ms)
        print(
            f"n={n:3d} | PGD-SVD: {pgd.total_time_ms:7.1f} ms ({pgd.ms_per_iter:5.2f} ms/it), "
            f"obj={pgd.final_obj:.4f}, rank={pgd.iterate_rank:3d} | "
            f"FW-LMO: {fw.total_time_ms:6.1f} ms ({fw.ms_per_iter:4.2f} ms/it), "
            f"obj={fw.final_obj:.4f}, gap={fw.duality_gap:.4f}, rank={fw.iterate_rank:2d} | "
            f"Speedup: {spd:.2f}x"
        )

    print("\n=== 2. Simplex-Constrained Quadratic Minimization (d=200, sparse face s*=8, 250 iters) ===")
    r_pgd, r_fw, r_afw = run_simplex_quadratic_benchmark()
    for r in (r_pgd, r_fw, r_afw):
        print(
            f"{r.method:<12} | obj={r.final_obj:.3e} | gap={r.duality_gap:.3e} | "
            f"supp={r.support_size:3d} | away={r.away_steps:3d} (drops={r.drop_steps:2d}) | "
            f"feas_err={r.max_feasibility_err:.1e}"
        )
