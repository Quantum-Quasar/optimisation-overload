"""SVRG & SAGA Variance-Reduced Stochastic Gradient Optimization Simulator
(`frontier-opt-r8-svrg-saga-variance-reduced`).

Compares:
1. Full-Batch Gradient Descent (GD): exact linear convergence, O(n * kappa * log(1/eps)) evals.
2. Constant-Step SGD: hits an O(eta * sigma^2) noise floor (never reaches 1e-8!).
3. Diminishing-Step SGD (eta_t = eta_0 / (1 + c*t)): slow O(1/k) sublinear convergence.
4. SVRG (Johnson & Zhang 2013): snapshot control variate, O((n + kappa) log(1/eps)) evals, O(d) memory.
5. SAGA (Defazio et al. 2014): incremental gradient table, O((n + kappa) log(1/eps)) evals, O(n*d) memory.

Benchmarked on:
  - Strongly Convex Ridge Regression (n = 3000, d = 64, ill-conditioned spectrum)
  - L2-Regularized Logistic Regression (n = 2000, d = 64, ill-conditioned spectrum)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import math
import numpy as np


@dataclass
class ProblemInstance:
    """Finite-sum strongly convex optimization problem F(w) = (1/n) sum_i f_i(w)."""

    name: str
    X: np.ndarray        # [n, d]
    y: np.ndarray        # [n]
    lam: float           # L2 regularization mu
    L_max: float         # max_i L_i smoothness constant
    L_avg: float         # full-batch smoothness L <= L_max
    kappa: float         # individual condition number L_max / lam
    kappa_full: float    # full-batch condition number L_avg / lam
    w_star: np.ndarray   # exact global minimizer [d]
    f_star: float        # exact optimal value F(w*)
    loss_fn: Callable[[np.ndarray], float]
    full_grad_fn: Callable[[np.ndarray], np.ndarray]
    sample_grad_fn: Callable[[np.ndarray, int], np.ndarray]
    all_sample_grads_fn: Callable[[np.ndarray], np.ndarray]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def make_ridge_problem(n: int = 3000, d: int = 64, lam: float = 1e-3, seed: int = 42) -> ProblemInstance:
    """Generate deterministic strongly convex ridge regression problem with exact w*."""
    rng = np.random.default_rng(seed)
    # Realistic decaying-spectrum features (top features dominate) -> kappa_full ~ 150-300
    scales = np.geomspace(1.0, 0.08, d)
    X = rng.standard_normal((n, d)) * scales[None, :]
    row_norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(1.0, row_norms / 2.2)

    w_true = rng.standard_normal(d) * 0.5
    y = X @ w_true + rng.standard_normal(n) * 0.35

    L_max = float(np.max(np.sum(X * X, axis=1))) + lam
    H = (X.T @ X) / float(n) + lam * np.eye(d)
    L_avg = float(np.linalg.eigvalsh(H)[-1])
    rhs = (X.T @ y) / float(n)
    w_star = np.linalg.solve(H, rhs)

    def loss_fn(w: np.ndarray) -> float:
        r = X @ w - y
        return 0.5 * float(np.mean(r * r)) + 0.5 * lam * float(np.dot(w, w))

    def full_grad_fn(w: np.ndarray) -> np.ndarray:
        r = X @ w - y
        return (X.T @ r) / float(n) + lam * w

    def sample_grad_fn(w: np.ndarray, i: int) -> np.ndarray:
        xi = X[i]
        return float(np.dot(xi, w) - y[i]) * xi + lam * w

    def all_sample_grads_fn(w: np.ndarray) -> np.ndarray:
        r = X @ w - y
        return r[:, None] * X + lam * w[None, :]

    return ProblemInstance(
        name=f"Ridge (n={n}, d={d})",
        X=X, y=y, lam=lam, L_max=L_max, L_avg=L_avg,
        kappa=L_max / lam, kappa_full=L_avg / lam,
        w_star=w_star, f_star=loss_fn(w_star),
        loss_fn=loss_fn, full_grad_fn=full_grad_fn,
        sample_grad_fn=sample_grad_fn, all_sample_grads_fn=all_sample_grads_fn,
    )


def make_logistic_problem(n: int = 2000, d: int = 64, lam: float = 5e-4, seed: int = 123) -> ProblemInstance:
    """Generate deterministic L2-regularized logistic regression with exact Newton w*."""
    rng = np.random.default_rng(seed)
    scales = np.geomspace(1.0, 0.10, d)
    X = rng.standard_normal((n, d)) * scales[None, :]
    row_norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(1.0, row_norms / 2.4)

    w_true = rng.standard_normal(d) * 0.6
    probs = _sigmoid(X @ w_true)
    y = (rng.random(n) < probs).astype(np.float64)

    L_max = 0.25 * float(np.max(np.sum(X * X, axis=1))) + lam

    def loss_fn(w: np.ndarray) -> float:
        z = X @ w
        log1pexp = np.logaddexp(0.0, z)
        return float(np.mean(log1pexp - y * z)) + 0.5 * lam * float(np.dot(w, w))

    def full_grad_fn(w: np.ndarray) -> np.ndarray:
        p = _sigmoid(X @ w)
        return (X.T @ (p - y)) / float(n) + lam * w

    def sample_grad_fn(w: np.ndarray, i: int) -> np.ndarray:
        xi = X[i]
        z = float(np.dot(xi, w))
        pi = 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))
        return (pi - y[i]) * xi + lam * w

    def all_sample_grads_fn(w: np.ndarray) -> np.ndarray:
        p = _sigmoid(X @ w)
        return (p - y)[:, None] * X + lam * w[None, :]

    # Compute exact w* via Newton-Raphson to machine precision (<1e-14 grad norm)
    w_star = np.zeros(d, dtype=np.float64)
    for _ in range(30):
        p = _sigmoid(X @ w_star)
        g = (X.T @ (p - y)) / float(n) + lam * w_star
        if float(np.linalg.norm(g)) < 1e-14:
            break
        w_diag = p * (1.0 - p)
        H = (X.T * w_diag[None, :]) @ X / float(n) + lam * np.eye(d)
        w_star = w_star - np.linalg.solve(H, g)

    H0 = 0.25 * (X.T @ X) / float(n) + lam * np.eye(d)
    L_avg = float(np.linalg.eigvalsh(H0)[-1])

    return ProblemInstance(
        name=f"Logistic (n={n}, d={d})",
        X=X, y=y, lam=lam, L_max=L_max, L_avg=L_avg,
        kappa=L_max / lam, kappa_full=L_avg / lam,
        w_star=w_star, f_star=loss_fn(w_star),
        loss_fn=loss_fn, full_grad_fn=full_grad_fn,
        sample_grad_fn=sample_grad_fn, all_sample_grads_fn=all_sample_grads_fn,
    )


@dataclass
class OptResult:
    """Benchmark metrics for one optimizer on one problem."""

    optimizer: str
    problem: str
    reached_target: bool
    grad_evals_to_target: int      # exact sample-gradient evaluations (or max budget if unreached)
    passes_to_target: float        # grad_evals_to_target / n
    final_subopt: float            # F(w) - F(w*)
    init_grad_var: float           # E[||v_t - grad F(w)||^2] at w_0
    final_grad_var: float          # E[||v_t - grad F(w)||^2] at final w
    aux_memory_floats: int         # auxiliary gradient state memory (0 GD/SGD, 2*d SVRG, n*d SAGA)


def empirical_estimator_variance(
    prob: ProblemInstance,
    w: np.ndarray,
    w_snap: np.ndarray | None = None,
    saga_table: np.ndarray | None = None,
) -> Tuple[float, float]:
    """Compute exact population bias ||E[v]-gradF|| and variance E[||v-gradF||^2] over all n samples."""
    G_cur = prob.all_sample_grads_fn(w)
    true_grad = np.mean(G_cur, axis=0)
    if w_snap is not None:
        G_snap = prob.all_sample_grads_fn(w_snap)
        mu_snap = np.mean(G_snap, axis=0)
        V = G_cur - G_snap + mu_snap[None, :]
    elif saga_table is not None:
        mu_tab = np.mean(saga_table, axis=0)
        V = G_cur - saga_table + mu_tab[None, :]
    else:
        V = G_cur
    mean_v = np.mean(V, axis=0)
    bias = float(np.linalg.norm(mean_v - true_grad))
    diff = V - true_grad[None, :]
    var = float(np.mean(np.sum(diff * diff, axis=1)))
    return bias, var


def run_full_batch_gd(prob: ProblemInstance, target_eps: float = 1e-8, max_iters: int = 5000) -> OptResult:
    n, d = prob.X.shape
    w = np.zeros(d, dtype=np.float64)
    eta = 1.0 / prob.L_avg
    _, init_var = empirical_estimator_variance(prob, w)
    evals = 0
    reached = False
    subopt = prob.loss_fn(w) - prob.f_star
    for _ in range(max_iters):
        if subopt <= target_eps:
            reached = True
            break
        g = prob.full_grad_fn(w)
        w = w - eta * g
        evals += n
        subopt = prob.loss_fn(w) - prob.f_star
    if subopt <= target_eps:
        reached = True
    return OptResult("Full-Batch GD", prob.name, reached, evals, evals / float(n), max(0.0, subopt), init_var, 0.0, 0)


def run_sgd(
    prob: ProblemInstance,
    mode: str = "constant",
    target_eps: float = 1e-8,
    max_passes: int = 80,
    seed: int = 42,
) -> OptResult:
    n, d = prob.X.shape
    rng = np.random.default_rng(seed)
    w = np.zeros(d, dtype=np.float64)
    _, init_var = empirical_estimator_variance(prob, w)
    max_steps = max_passes * n
    evals = 0
    reached = False
    eta0 = 0.25 / prob.L_max

    for step in range(max_steps):
        if step % n == 0:
            subopt = prob.loss_fn(w) - prob.f_star
            if subopt <= target_eps:
                reached = True
                break
        i = int(rng.integers(0, n))
        g_i = prob.sample_grad_fn(w, i)
        eta = eta0 if mode == "constant" else (2.0 / (prob.lam * (step + 4.0 * prob.kappa)))
        w = w - eta * g_i
        evals += 1

    subopt = max(0.0, prob.loss_fn(w) - prob.f_star)
    if subopt <= target_eps:
        reached = True
    _, final_var = empirical_estimator_variance(prob, w)
    label = "SGD (Constant Step)" if mode == "constant" else "SGD (Diminishing O(1/k))"
    return OptResult(label, prob.name, reached, evals, evals / float(n), subopt, init_var, final_var, 0)


def run_svrg(
    prob: ProblemInstance,
    target_eps: float = 1e-8,
    max_epochs: int = 60,
    seed: int = 42,
) -> OptResult:
    n, d = prob.X.shape
    rng = np.random.default_rng(seed)
    w_tilde = np.zeros(d, dtype=np.float64)
    _, init_var = empirical_estimator_variance(prob, w_tilde)
    eta = 1.0 / (4.0 * prob.L_max)
    m = 2 * n  # inner loop length = 2n (total 5n evals/epoch)
    evals = 0
    reached = False

    w = w_tilde.copy()
    prev_tilde = w_tilde.copy()
    for _ in range(max_epochs):
        subopt = prob.loss_fn(w_tilde) - prob.f_star
        if subopt <= target_eps:
            reached = True
            break
        mu_tilde = prob.full_grad_fn(w_tilde)
        evals += n
        prev_tilde = w_tilde.copy()
        w = w_tilde.copy()
        indices = rng.integers(0, n, size=m)
        for i in indices:
            ii = int(i)
            g_cur = prob.sample_grad_fn(w, ii)
            g_snap = prob.sample_grad_fn(w_tilde, ii)
            v = g_cur - g_snap + mu_tilde
            w = w - eta * v
            evals += 2
        w_tilde = w.copy()

    subopt = max(0.0, prob.loss_fn(w_tilde) - prob.f_star)
    if subopt <= target_eps:
        reached = True
    # Measure inner-loop variance of final iterate against its snapshot (collapses to ~0 near w*)
    _, final_var = empirical_estimator_variance(prob, w_tilde, w_snap=prev_tilde)
    return OptResult("SVRG [Ours]", prob.name, reached, evals, evals / float(n), subopt, init_var, final_var, 2 * d)


def run_saga(
    prob: ProblemInstance,
    target_eps: float = 1e-8,
    max_passes: int = 120,
    seed: int = 42,
) -> Tuple[OptResult, float]:
    """Run SAGA and also return max incremental table mean drift vs exact table mean."""
    n, d = prob.X.shape
    rng = np.random.default_rng(seed)
    w = np.zeros(d, dtype=np.float64)
    _, init_var = empirical_estimator_variance(prob, w)

    # Initialize full gradient table (1 pass = n gradient evals)
    table = prob.all_sample_grads_fn(w)
    running_mean = np.mean(table, axis=0)
    evals = n
    eta = 1.0 / (3.0 * prob.L_max)
    reached = False

    for _ in range(max_passes):
        subopt = prob.loss_fn(w) - prob.f_star
        if subopt <= target_eps:
            reached = True
            break
        indices = rng.integers(0, n, size=n)
        for i in indices:
            ii = int(i)
            g_new = prob.sample_grad_fn(w, ii)
            g_old = table[ii]
            v = g_new - g_old + running_mean
            w = w - eta * v
            # Exact O(1) incremental table mean update (Theorem 9)
            running_mean = running_mean + (g_new - g_old) / float(n)
            table[ii] = g_new
            evals += 1

    table_drift = float(np.max(np.abs(running_mean - np.mean(table, axis=0))))
    subopt = max(0.0, prob.loss_fn(w) - prob.f_star)
    if subopt <= target_eps:
        reached = True
    _, final_var = empirical_estimator_variance(prob, w, saga_table=table)
    return (
        OptResult("SAGA [Ours]", prob.name, reached, evals, evals / float(n), subopt, init_var, final_var, n * d),
        table_drift,
    )


def run_benchmark_suite() -> Dict[str, Tuple[ProblemInstance, List[OptResult], float]]:
    out: Dict[str, Tuple[ProblemInstance, List[OptResult], float]] = {}
    for prob in (make_ridge_problem(n=3000, d=64, lam=1e-3, seed=42),
                 make_logistic_problem(n=2000, d=64, lam=5e-4, seed=123)):
        r_gd = run_full_batch_gd(prob)
        r_sgd_c = run_sgd(prob, mode="constant")
        r_sgd_d = run_sgd(prob, mode="diminishing")
        r_svrg = run_svrg(prob)
        r_saga, drift = run_saga(prob)
        out[prob.name] = (prob, [r_gd, r_sgd_c, r_sgd_d, r_svrg, r_saga], drift)
    return out


if __name__ == "__main__":
    suite = run_benchmark_suite()
    for pname, (prob, results, drift) in suite.items():
        r_gd = results[0]
        print(
            f"\n=== {pname} (L_max={prob.L_max:.2f}, L_avg={prob.L_avg:.3f}, lam={prob.lam}, "
            f"kappa_full={prob.kappa_full:.1f}, kappa_max={prob.kappa:.1f}, SAGA_drift={drift:.2e}) ==="
        )
        for r in results:
            sp = (r_gd.grad_evals_to_target / float(r.grad_evals_to_target)) if (r.reached_target and r.grad_evals_to_target > 0) else 0.0
            sp_str = f"{sp:5.2f}x" if r.reached_target else "  N/A"
            print(
                f"  {r.optimizer:25s} | hit1e-8={str(r.reached_target):5s} | evals={r.grad_evals_to_target:9d} "
                f"({r.passes_to_target:6.1f} passes, {sp_str} vs GD) | subopt={r.final_subopt:.2e} "
                f"| var: {r.init_grad_var:.2e} -> {r.final_grad_var:.2e} | aux_mem={r.aux_memory_floats:6d}f"
            )
