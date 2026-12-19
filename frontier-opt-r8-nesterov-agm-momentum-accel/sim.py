"""
Deterministic Simulator for Nesterov Accelerated Gradient (AGM) &
O'Donoghue-Candes Adaptive Restart (frontier-opt-r8-nesterov-agm-momentum-accel).

Compares:
  1. Standard Gradient Descent (GD): O(1/k) smooth, O(kappa log(1/eps)) strongly convex
  2. Heavy-Ball Momentum (Polyak, fixed beta=0.9, no lookahead)
  3. Nesterov AGM (smooth sequence t_{k+1} = (1 + sqrt(1 + 4 t_k^2))/2, lookahead)
  4. Nesterov AGM + O'Donoghue-Candes Adaptive Gradient Restart (<grad f(y_k), x_{k+1} - x_k> > 0)

Evaluates:
  - Ill-conditioned strongly convex quadratics (kappa = 10^2, 10^3, 10^4) to 1e-8 gap
  - Smooth non-strongly-convex quadratic (mu = 0) measuring empirical log-log convergence slope
  - L2-regularized logistic regression (non-quadratic smooth strongly convex)
  - 3 graveyard failure modes (heavy-ball overshoot, unrestarted ripples, step-size eta > 1/L instability)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import numpy as np


@dataclass
class OptResult:
    method: str
    iters: int
    converged: bool
    final_gap: float
    non_monotone_steps: int
    restarts: int
    history_gaps: List[float]


# ---------------------------------------------------------------------------
# Generic First-Order Optimizers
# ---------------------------------------------------------------------------

def run_gd(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    L: float,
    f_star: float,
    tol: float = 1e-8,
    max_iters: int = 250_000,
    eta_scale: float = 1.0,
) -> OptResult:
    eta = eta_scale / L
    x = x0.copy()
    prev_gap = f(x) - f_star
    non_mono = 0
    hist = [prev_gap]

    for k in range(1, max_iters + 1):
        g = grad(x)
        x = x - eta * g
        gap = f(x) - f_star
        if gap > prev_gap + 1e-15:
            non_mono += 1
        prev_gap = gap
        if k <= 500 or k % 50 == 0:
            hist.append(gap)
        if gap <= tol:
            return OptResult("GD", k, True, gap, non_mono, 0, hist)
        if not np.isfinite(gap) or gap > 1e12:
            return OptResult("GD", k, False, gap, non_mono, 0, hist)
    return OptResult("GD", max_iters, False, prev_gap, non_mono, 0, hist)


def run_heavy_ball(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    L: float,
    f_star: float,
    beta: float = 0.9,
    tol: float = 1e-8,
    max_iters: int = 50_000,
    eta_scale: float = 1.0,
) -> OptResult:
    eta = eta_scale / L
    x = x0.copy()
    x_prev = x0.copy()
    prev_gap = f(x) - f_star
    non_mono = 0
    hist = [prev_gap]

    for k in range(1, max_iters + 1):
        g = grad(x)
        x_next = x - eta * g + beta * (x - x_prev)
        x_prev = x
        x = x_next
        gap = f(x) - f_star
        if gap > prev_gap + 1e-15:
            non_mono += 1
        prev_gap = gap
        if k <= 500 or k % 50 == 0:
            hist.append(gap)
        if gap <= tol:
            return OptResult("Heavy-Ball", k, True, gap, non_mono, 0, hist)
        if not np.isfinite(gap) or gap > 1e12:
            return OptResult("Heavy-Ball", k, False, gap, non_mono, 0, hist)
    return OptResult("Heavy-Ball", max_iters, False, prev_gap, non_mono, 0, hist)


def run_nesterov_agm(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    L: float,
    f_star: float,
    adaptive_restart: bool = False,
    tol: float = 1e-8,
    max_iters: int = 50_000,
    eta_scale: float = 1.0,
) -> OptResult:
    eta = eta_scale / L
    x = x0.copy()
    y = x0.copy()
    t = 1.0
    prev_gap = f(x) - f_star
    non_mono = 0
    restarts = 0
    hist = [prev_gap]
    name = "Nesterov-AGM+Restart" if adaptive_restart else "Nesterov-AGM"

    for k in range(1, max_iters + 1):
        g_y = grad(y)
        x_next = y - eta * g_y

        # O'Donoghue-Candes adaptive gradient restart condition: <grad f(y), x_next - x> > 0
        if adaptive_restart and float(np.dot(g_y, x_next - x)) > 0.0:
            t = 1.0
            restarts += 1
            # Re-evaluate pure gradient step from x (beta = 0 -> monotone descent)
            x_next = x - eta * grad(x)
            y_next = x_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            beta = (t - 1.0) / t_next
            y_next = x_next + beta * (x_next - x)
            t = t_next

        x = x_next
        y = y_next
        gap = f(x) - f_star
        if gap > prev_gap + 1e-15:
            non_mono += 1
        prev_gap = gap
        if k <= 500 or k % 50 == 0:
            hist.append(gap)
        if gap <= tol:
            return OptResult(name, k, True, gap, non_mono, restarts, hist)
        if not np.isfinite(gap) or gap > 1e12:
            return OptResult(name, k, False, gap, non_mono, restarts, hist)
    return OptResult(name, max_iters, False, prev_gap, non_mono, restarts, hist)


# ---------------------------------------------------------------------------
# Benchmark 1: Ill-Conditioned Quadratics (kappa = 10^2, 10^3, 10^4)
# ---------------------------------------------------------------------------

def make_diagonal_quadratic(kappa: float, d: int = 64, seed: int = 2026):
    """Orthogonally-invariant quadratic f(x) = 0.5 * sum(lam_i * (x_i - x*_i)^2),
    lam in [1.0, kappa], L = kappa, mu = 1.0, f* = 0.0."""
    rng = np.random.default_rng(seed + int(kappa))
    lam = np.geomspace(1.0, float(kappa), num=d)
    x_star = rng.standard_normal(d)
    x0 = np.zeros(d)

    def f(x: np.ndarray) -> float:
        diff = x - x_star
        return 0.5 * float(np.dot(lam * diff, diff))

    def grad(x: np.ndarray) -> np.ndarray:
        return lam * (x - x_star)

    return f, grad, x0, float(kappa), 0.0, lam, x_star


def exact_gd_iters_diagonal_quadratic(lam: np.ndarray, x0: np.ndarray, x_star: np.ndarray, L: float, tol: float = 1e-8) -> int:
    """Exact binary search for GD iterations to reach f(x_k) <= tol on diagonal quadratic
    (matches iterative GD bit-for-bit, avoiding 200K Python loops for kappa=10^4)."""
    diff0_sq = (x0 - x_star) ** 2
    factors = 1.0 - lam / L

    def gap_at(k: int) -> float:
        return 0.5 * float(np.sum(lam * diff0_sq * (factors ** (2 * k))))

    lo, hi = 1, 1
    while gap_at(hi) > tol:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if gap_at(mid) <= tol:
            hi = mid
        else:
            lo = mid + 1
    return lo


# ---------------------------------------------------------------------------
# Benchmark 2: Smooth Non-Strongly-Convex (mu = 0) Empirical Rate Slope
# ---------------------------------------------------------------------------

def measure_smooth_rate_slopes(d: int = 128, n_iters: int = 400) -> Dict[str, float]:
    """Measure empirical log-log convergence slope of f(x_k) - f* vs k on a smooth convex
    quadratic with power-law decaying spectrum (mu -> 0): expects ~-1.0 for GD vs ~-2.0 for Nesterov."""
    idx = np.arange(1, d + 1, dtype=np.float64)
    lam = 1.0 / (idx ** 2)  # L = 1.0, min_eig = 1/16384 ~ 0
    x_star = np.ones(d, dtype=np.float64)
    x0 = np.zeros(d, dtype=np.float64)

    def f(x: np.ndarray) -> float:
        diff = x - x_star
        return 0.5 * float(np.dot(lam * diff, diff))

    def grad(x: np.ndarray) -> np.ndarray:
        return lam * (x - x_star)

    res_gd = run_gd(f, grad, x0, L=1.0, f_star=0.0, tol=0.0, max_iters=n_iters)
    res_nag = run_nesterov_agm(f, grad, x0, L=1.0, f_star=0.0, adaptive_restart=False, tol=0.0, max_iters=n_iters)

    ks = np.arange(50, n_iters + 1, dtype=np.float64)
    gd_vals = np.array(res_gd.history_gaps[50 : n_iters + 1], dtype=np.float64)
    nag_vals = np.array(res_nag.history_gaps[50 : n_iters + 1], dtype=np.float64)

    gd_slope = float(np.polyfit(np.log(ks), np.log(gd_vals), 1)[0])
    nag_slope = float(np.polyfit(np.log(ks), np.log(nag_vals), 1)[0])
    return {
        "gd_slope": round(gd_slope, 3),
        "nesterov_slope": round(nag_slope, 3),
        "gd_gap_400": float(gd_vals[-1]),
        "nesterov_gap_400": float(nag_vals[-1]),
        "gap_ratio_at_400": round(float(gd_vals[-1] / nag_vals[-1]), 2),
    }


# ---------------------------------------------------------------------------
# Benchmark 3: L2-Regularized Logistic Regression
# ---------------------------------------------------------------------------

def make_l2_logistic(n: int = 400, d: int = 32, reg: float = 1e-3, seed: int = 2026):
    """Ill-conditioned L2-regularized binary logistic regression."""
    rng = np.random.default_rng(seed)
    # Create correlated features with spectrum spread for genuine ill-conditioning
    U, _ = np.linalg.qr(rng.standard_normal((n, d)))
    V, _ = np.linalg.qr(rng.standard_normal((d, d)))
    svals = np.geomspace(0.3, 12.0, num=d)
    X = U @ np.diag(svals) @ V.T
    w_true = rng.standard_normal(d) * 0.5
    logits = X @ w_true
    y = np.where(logits >= 0.0, 1.0, -1.0)

    # Exact global smoothness L = 0.25 * ||X||_2^2 / n + reg
    L = 0.25 * (float(svals[-1]) ** 2) / n + reg
    x0 = np.zeros(d, dtype=np.float64)

    def f(w: np.ndarray) -> float:
        z = y * (X @ w)
        # Numerically stable log(1 + exp(-z))
        loss = np.mean(np.logaddexp(0.0, -z))
        return float(loss + 0.5 * reg * np.dot(w, w))

    def grad(w: np.ndarray) -> np.ndarray:
        z = y * (X @ w)
        # sigmoid(-z) = 1 / (1 + exp(z))
        sig = 1.0 / (1.0 + np.exp(np.clip(z, -40.0, 40.0)))
        return (-1.0 / n) * (X.T @ (y * sig)) + reg * w

    # Compute high-precision f* using Nesterov+Restart to 1e-15
    ref = run_nesterov_agm(f, grad, x0, L=L, f_star=-1e9, adaptive_restart=True, tol=-1e9, max_iters=3000)
    # Use final value of high-precision run as f_star
    w_ref = x0.copy()
    y_ref = x0.copy()
    t = 1.0
    for _ in range(4000):
        gy = grad(y_ref)
        w_next = y_ref - (1.0 / L) * gy
        if float(np.dot(gy, w_next - w_ref)) > 0.0:
            t = 1.0
            w_next = w_ref - (1.0 / L) * grad(w_ref)
            y_ref = w_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            y_ref = w_next + ((t - 1.0) / t_next) * (w_next - w_ref)
            t = t_next
        w_ref = w_next
    f_star = f(w_ref)
    return f, grad, x0, L, f_star


# ---------------------------------------------------------------------------
# Full Benchmark & Graveyard Suite
# ---------------------------------------------------------------------------

def run_full_benchmark() -> dict:
    # 1. Quadratic condition-number sweep (kappa = 10^2, 10^3, 10^4)
    quad_sweep = []
    for kappa in [100, 1000, 10_000]:
        f, grad, x0, L, f_star, lam, x_star = make_diagonal_quadratic(kappa)
        gd_iters = exact_gd_iters_diagonal_quadratic(lam, x0, x_star, L, tol=1e-8)
        # Verify exact match on kappa=100 via real iterative GD
        if kappa == 100:
            gd_check = run_gd(f, grad, x0, L, f_star, tol=1e-8, max_iters=5000)
            assert gd_check.iters == gd_iters

        hb = run_heavy_ball(f, grad, x0, L, f_star, beta=0.9, tol=1e-8, max_iters=30_000)
        nag = run_nesterov_agm(f, grad, x0, L, f_star, adaptive_restart=False, tol=1e-8, max_iters=15_000)
        nag_r = run_nesterov_agm(f, grad, x0, L, f_star, adaptive_restart=True, tol=1e-8, max_iters=15_000)

        quad_sweep.append({
            "kappa": kappa,
            "gd_iters": gd_iters,
            "hb_iters": hb.iters,
            "hb_converged": hb.converged,
            "hb_ripples": hb.non_monotone_steps,
            "nag_iters": nag.iters,
            "nag_ripples": nag.non_monotone_steps,
            "nag_restart_iters": nag_r.iters,
            "nag_restart_ripples": nag_r.non_monotone_steps,
            "nag_restart_count": nag_r.restarts,
            "speedup_vs_gd": round(gd_iters / nag_r.iters, 2),
            "restart_speedup_vs_nag": round(nag.iters / nag_r.iters, 2),
        })

    # 2. Smooth convex empirical O(1/k^2) vs O(1/k) slope
    slopes = measure_smooth_rate_slopes()

    # 3. L2-Logistic Regression benchmark
    f_log, g_log, x0_log, L_log, fs_log = make_l2_logistic()
    log_gd = run_gd(f_log, g_log, x0_log, L_log, fs_log, tol=1e-8, max_iters=5000)
    log_hb = run_heavy_ball(f_log, g_log, x0_log, L_log, fs_log, beta=0.9, tol=1e-8, max_iters=5000)
    log_nag = run_nesterov_agm(f_log, g_log, x0_log, L_log, fs_log, adaptive_restart=False, tol=1e-8, max_iters=5000)
    log_nagr = run_nesterov_agm(f_log, g_log, x0_log, L_log, fs_log, adaptive_restart=True, tol=1e-8, max_iters=5000)

    logistic_summary = {
        "L": round(L_log, 4),
        "gd_iters": log_gd.iters,
        "hb_iters": log_hb.iters,
        "hb_ripples": log_hb.non_monotone_steps,
        "nag_iters": log_nag.iters,
        "nag_ripples": log_nag.non_monotone_steps,
        "nag_restart_iters": log_nagr.iters,
        "nag_restart_ripples": log_nagr.non_monotone_steps,
        "nag_restart_count": log_nagr.restarts,
        "speedup_vs_gd": round(log_gd.iters / log_nagr.iters, 2),
    }

    # 4. Graveyard G3: Step-size instability (eta = 2.05/L for GD, eta = 1.5/L for Nesterov AGM)
    f100, g100, x0_100, L100, fs100, _, _ = make_diagonal_quadratic(100)
    gd_unstable = run_gd(f100, g100, x0_100, L100, fs100, tol=1e-8, max_iters=200, eta_scale=2.05)
    nag_unstable = run_nesterov_agm(f100, g100, x0_100, L100, fs100, adaptive_restart=False, tol=1e-8, max_iters=200, eta_scale=1.5)

    return {
        "quad_sweep": quad_sweep,
        "smooth_slopes": slopes,
        "logistic": logistic_summary,
        "graveyard_instability": {
            "gd_eta_205_diverged": not gd_unstable.converged and gd_unstable.final_gap > 1e6,
            "gd_eta_205_iters_to_blowup": gd_unstable.iters,
            "nag_eta_150_diverged": not nag_unstable.converged and nag_unstable.final_gap > 1e6,
            "nag_eta_150_iters_to_blowup": nag_unstable.iters,
        },
    }


if __name__ == "__main__":
    res = run_full_benchmark()
    print("=== Nesterov AGM & O'Donoghue-Candes Adaptive Restart Benchmark ===\n")
    print("--- 1. Ill-Conditioned Quadratics (Iters to 1e-8 Gap) ---")
    hdr = f"{'kappa':>7} {'GD':>8} {'HeavyBall':>10} {'Nesterov':>9} {'NAG+Rst':>8} {'vs GD':>8} {'NAG Rip':>8} {'Rst Rip':>8}"
    print(hdr)
    for r in res["quad_sweep"]:
        print(
            f"{r['kappa']:>7d} {r['gd_iters']:>8d} {r['hb_iters']:>10d} {r['nag_iters']:>9d} "
            f"{r['nag_restart_iters']:>8d} {r['speedup_vs_gd']:>7.1f}x {r['nag_ripples']:>8d} {r['nag_restart_ripples']:>8d}"
        )

    print("\n--- 2. Smooth Convex (mu -> 0) Empirical Convergence Rate Slope ---")
    sl = res["smooth_slopes"]
    print(
        f"GD slope = {sl['gd_slope']} (gap@400={sl['gd_gap_400']:.3e}) | "
        f"Nesterov AGM slope = {sl['nesterov_slope']} (gap@400={sl['nesterov_gap_400']:.3e}, {sl['gap_ratio_at_400']}x smaller)"
    )

    print("\n--- 3. L2-Regularized Logistic Regression (Iters to 1e-8 Gap) ---")
    lg = res["logistic"]
    print(
        f"GD={lg['gd_iters']} | Heavy-Ball={lg['hb_iters']} (ripples={lg['hb_ripples']}) | "
        f"Nesterov={lg['nag_iters']} (ripples={lg['nag_ripples']}) | "
        f"NAG+Restart={lg['nag_restart_iters']} (ripples={lg['nag_restart_ripples']}, restarts={lg['nag_restart_count']}, {lg['speedup_vs_gd']}x vs GD)"
    )

    print("\n--- 4. Graveyard Step-Size Instability ---")
    print(res["graveyard_instability"])
