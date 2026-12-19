"""
DPM-Solver++ Exact Exponential Integrator for Diffusion Probability-Flow ODEs.

Implements:
1. Exact Variance-Preserving (VP) noise schedule in log-SNR coordinates
   lambda_t = log(alpha_t / sigma_t) with closed-form inverse t(lambda).
2. Analytical closed-form score fields:
   - Constant data / Dirac score field (exact 0-error verification)
   - Multi-modal d-dimensional Gaussian Mixture (GMM) exact score field
3. Exact ground-truth PF-ODE reference via SciPy DOP853 (rtol=1e-13, atol=1e-14).
4. Solvers:
   (a) Naive Euler PF-ODE (uniform t-grid, 10..1000 NFEs)
   (b) DPM-Solver-1 / DPM-Solver++(1) (1st-order exact linear exponential integrator)
   (c) DPM-Solver++(2M) (2nd-order multistep exponential integrator, 1 NFE/step)
   (d) DPM-Solver++(2S) (2nd-order single-step midpoint exponential integrator, 2 NFEs/step)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Variance-Preserving (VP) Noise Schedule & Log-SNR Coordinate Transform
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VPNoiseSchedule:
    beta_0: float = 0.1
    beta_1: float = 20.0

    def beta(self, t: float) -> float:
        return self.beta_0 + (self.beta_1 - self.beta_0) * t

    def log_alpha(self, t: float) -> float:
        return -0.5 * (self.beta_0 * t + 0.5 * (self.beta_1 - self.beta_0) * t * t)

    def alpha(self, t: float) -> float:
        return float(np.exp(self.log_alpha(t)))

    def sigma(self, t: float) -> float:
        a = self.alpha(t)
        return float(np.sqrt(max(1e-30, 1.0 - a * a)))

    def lam(self, t: float) -> float:
        return float(np.log(self.alpha(t) / self.sigma(t)))

    def f_drift(self, t: float) -> float:
        """Linear drift coefficient f(t) = d(log alpha_t)/dt = -0.5 * beta(t)."""
        return -0.5 * self.beta(t)

    def t_from_lam(self, lam: float) -> float:
        """Exact closed-form inverse t(lambda) for linear-beta VP schedule."""
        # alpha^2 = 1 / (1 + exp(-2*lam)) => -2*log(alpha) = log(1 + exp(-2*lam))
        neg_2_log_a = float(np.logaddexp(0.0, -2.0 * lam))
        # Solve 0.5*(beta_1 - beta_0)*t^2 + beta_0*t - neg_2_log_a = 0
        a_coef = 0.5 * (self.beta_1 - self.beta_0)
        b_coef = self.beta_0
        disc = b_coef * b_coef + 4.0 * a_coef * neg_2_log_a
        return float((-b_coef + np.sqrt(disc)) / (2.0 * a_coef))

    def uniform_lambda_schedule(
        self, n_steps: int, t_start: float = 1.0, t_end: float = 1e-3
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (ts, lams) of length n_steps + 1 with strictly increasing lams."""
        lam_start = self.lam(t_start)
        lam_end = self.lam(t_end)
        lams = np.linspace(lam_start, lam_end, n_steps + 1, dtype=np.float64)
        ts = np.array([self.t_from_lam(float(l)) for l in lams], dtype=np.float64)
        return ts, lams


# ---------------------------------------------------------------------------
# Analytical Score Fields (Constant Data & Multi-Modal Gaussian Mixture)
# ---------------------------------------------------------------------------

@dataclass
class GaussianMixtureScore:
    """Exact analytical score / noise / data predictor for a K-component GMM:
    p_0(x) = sum_k w_k N(x; mu_k, tau^2 I_d).
    """
    means: np.ndarray      # (K, d)
    weights: np.ndarray    # (K,)
    tau: float             # component std (>= 0)
    schedule: VPNoiseSchedule

    def eps_pred(self, x: np.ndarray, t: float) -> np.ndarray:
        """Exact noise prediction eps*(x, t) = -sigma_t * grad_x log p_t(x)."""
        a = self.schedule.alpha(t)
        s = self.schedule.sigma(t)
        var_t = a * a * (self.tau * self.tau) + s * s  # scalar variance per dim

        if self.means.shape[0] == 1:
            # Single Gaussian: exact linear score!
            return (s / var_t) * (x - a * self.means[0])

        # Multi-modal GMM: posterior responsibilities r_k(x, t)
        diff = x[None, :] - a * self.means  # (K, d)
        sq_dist = np.sum(diff * diff, axis=1)  # (K,)
        log_logits = np.log(self.weights) - 0.5 * sq_dist / var_t
        log_logits -= np.max(log_logits)
        resp = np.exp(log_logits)
        resp /= np.sum(resp)
        # grad log p_t(x) = -sum_k resp_k * (x - a * mu_k) / var_t
        mean_diff = resp @ diff  # (d,)
        return (s / var_t) * mean_diff

    def x0_pred(self, x: np.ndarray, t: float) -> np.ndarray:
        """Exact data prediction x_theta(x, t) = (x - sigma_t * eps*(x, t)) / alpha_t."""
        a = self.schedule.alpha(t)
        s = self.schedule.sigma(t)
        eps = self.eps_pred(x, t)
        return (x - s * eps) / a


def make_gmm_score(
    d: int = 8, K: int = 4, tau: float = 0.005, seed: int = 42
) -> Tuple[GaussianMixtureScore, VPNoiseSchedule]:
    rng = np.random.default_rng(seed)
    schedule = VPNoiseSchedule()
    means = rng.standard_normal((K, d)) * 0.04 + 2.0
    weights = np.ones(K, dtype=np.float64) / K
    return GaussianMixtureScore(means=means, weights=weights, tau=tau, schedule=schedule), schedule


# ---------------------------------------------------------------------------
# Exact Ground-Truth PF-ODE Reference (DOP853, < 1e-12 accuracy)
# ---------------------------------------------------------------------------

def exact_pf_ode_reference(
    model: GaussianMixtureScore,
    x_init: np.ndarray,
    t_start: float = 1.0,
    t_end: float = 1e-3,
) -> np.ndarray:
    """Integrate the exact PF-ODE in log-SNR coordinates:
      dx/dlambda = sigma_t^2 * x - sigma_t * eps*(x, t(lambda))
    to machine-level accuracy (< 1e-12) using 8th-order Dormand-Prince (DOP853).
    """
    sched = model.schedule
    lam_start = sched.lam(t_start)
    lam_end = sched.lam(t_end)

    def rhs(lam: float, x: np.ndarray) -> np.ndarray:
        t = sched.t_from_lam(lam)
        s = sched.sigma(t)
        eps = model.eps_pred(x, t)
        return (s * s) * x - s * eps

    sol = solve_ivp(
        rhs,
        (lam_start, lam_end),
        x_init.astype(np.float64),
        method="DOP853",
        rtol=1e-13,
        atol=1e-14,
    )
    assert sol.success, f"DOP853 failed: {sol.message}"
    return sol.y[:, -1]


# ---------------------------------------------------------------------------
# Diffusion ODE Solvers: Naive Euler, DPM-Solver-1, DPM-Solver++(2M / 2S)
# ---------------------------------------------------------------------------

def euler_pf_ode_solver(
    model: GaussianMixtureScore,
    x_init: np.ndarray,
    n_steps: int,
    t_start: float = 1.0,
    t_end: float = 1e-3,
) -> Tuple[np.ndarray, int]:
    """Naive Euler discretization of dx/dt = f(t) x - (f(t)/sigma_t) eps*(x, t)
    on a uniform t-grid. Uses n_steps NFEs."""
    sched = model.schedule
    ts = np.linspace(t_start, t_end, n_steps + 1, dtype=np.float64)
    x = x_init.astype(np.float64, copy=True)
    for i in range(n_steps):
        t_cur = float(ts[i])
        dt = float(ts[i + 1] - ts[i])  # negative
        f_t = sched.f_drift(t_cur)
        s_t = sched.sigma(t_cur)
        eps = model.eps_pred(x, t_cur)
        dx_dt = f_t * x - (f_t / s_t) * eps
        x = x + dt * dx_dt
    return x, n_steps


def dpm_solver_1(
    model: GaussianMixtureScore,
    x_init: np.ndarray,
    n_steps: int,
    t_start: float = 1.0,
    t_end: float = 1e-3,
    data_prediction: bool = True,
) -> Tuple[np.ndarray, int]:
    """DPM-Solver-1 / DPM-Solver++(1): 1st-order exact linear exponential
    integrator on a uniform log-SNR grid. Uses n_steps NFEs.

    Both noise-prediction and data-prediction forms are algebraically identical.
    """
    sched = model.schedule
    ts, lams = sched.uniform_lambda_schedule(n_steps, t_start=t_start, t_end=t_end)
    x = x_init.astype(np.float64, copy=True)
    for i in range(n_steps):
        s_time, t_time = float(ts[i]), float(ts[i + 1])
        h = float(lams[i + 1] - lams[i])  # > 0
        a_s, s_s = sched.alpha(s_time), sched.sigma(s_time)
        a_t, s_t = sched.alpha(t_time), sched.sigma(t_time)
        if data_prediction:
            x0 = model.x0_pred(x, s_time)
            x = (s_t / s_s) * x + a_t * (-np.expm1(-h)) * x0
        else:
            eps = model.eps_pred(x, s_time)
            x = (a_t / a_s) * x - s_t * np.expm1(h) * eps
    return x, n_steps


def dpm_solver_pp_2m(
    model: GaussianMixtureScore,
    x_init: np.ndarray,
    n_steps: int,
    t_start: float = 1.0,
    t_end: float = 1e-3,
) -> Tuple[np.ndarray, int]:
    """DPM-Solver++(2M): 2nd-order multistep data-prediction exponential
    integrator on a uniform log-SNR grid. Uses ONLY 1 NFE per step (n_steps total!).

    Integrates linear-in-lambda data prediction x_theta(lambda) analytically via
    variation of constants:
      x_{i+1} = (sigma_{i+1}/sigma_i) x_i
                + alpha_{i+1} * phi_1(-h_i) * x0_i
                + alpha_{i+1} * (h_i - phi_1(-h_i)) / h_{i-1} * (x0_i - x0_{i-1})
    where phi_1(-h) = 1 - exp(-h).
    """
    sched = model.schedule
    ts, lams = sched.uniform_lambda_schedule(n_steps, t_start=t_start, t_end=t_end)
    x = x_init.astype(np.float64, copy=True)
    x0_prev: np.ndarray | None = None
    h_prev: float | None = None

    for i in range(n_steps):
        s_time, t_time = float(ts[i]), float(ts[i + 1])
        h = float(lams[i + 1] - lams[i])
        s_s = sched.sigma(s_time)
        a_t, s_t = sched.alpha(t_time), sched.sigma(t_time)
        x0_cur = model.x0_pred(x, s_time)
        phi1 = -np.expm1(-h)  # 1 - exp(-h)

        if x0_prev is None or h_prev is None:
            x = (s_t / s_s) * x + a_t * phi1 * x0_cur
        else:
            # Exact integral of linear-in-lambda x_theta over [lam_i, lam_{i+1}]
            phi2_weight = (h - phi1) / h_prev
            x = (s_t / s_s) * x + a_t * phi1 * x0_cur + a_t * phi2_weight * (x0_cur - x0_prev)

        x0_prev = x0_cur
        h_prev = h

    return x, n_steps


def dpm_solver_pp_2s(
    model: GaussianMixtureScore,
    x_init: np.ndarray,
    n_steps: int,
    t_start: float = 1.0,
    t_end: float = 1e-3,
) -> Tuple[np.ndarray, int]:
    """DPM-Solver++(2S): 2nd-order single-step midpoint exponential integrator
    (2 NFEs per step, 2 * n_steps NFEs total)."""
    sched = model.schedule
    ts, lams = sched.uniform_lambda_schedule(n_steps, t_start=t_start, t_end=t_end)
    x = x_init.astype(np.float64, copy=True)

    for i in range(n_steps):
        s_time, t_time = float(ts[i]), float(ts[i + 1])
        h = float(lams[i + 1] - lams[i])
        lam_mid = float(lams[i] + 0.5 * h)
        t_mid = sched.t_from_lam(lam_mid)

        s_s = sched.sigma(s_time)
        a_mid, s_mid = sched.alpha(t_mid), sched.sigma(t_mid)
        a_t, s_t = sched.alpha(t_time), sched.sigma(t_time)

        x0_s = model.x0_pred(x, s_time)
        u_mid = (s_mid / s_s) * x + a_mid * (-np.expm1(-0.5 * h)) * x0_s
        x0_mid = model.x0_pred(u_mid, t_mid)
        x = (s_t / s_s) * x + a_t * (-np.expm1(-h)) * x0_mid

    return x, 2 * n_steps


# ---------------------------------------------------------------------------
# Benchmark Suite: Exact Linear Test, Convergence Order & NFE Collapse
# ---------------------------------------------------------------------------

def run_benchmark(seed: int = 42) -> Dict:
    rng = np.random.default_rng(seed)

    # 1. Exact Zero-Error Test on Constant Data / Dirac Score Field (tau = 0, K = 1)
    sched = VPNoiseSchedule()
    mu_const = np.array([1.2, -0.8, 0.5, 2.1, -1.5, 0.3, 0.9, -0.4], dtype=np.float64)
    dirac_model = GaussianMixtureScore(
        means=mu_const[None, :], weights=np.array([1.0]), tau=0.0, schedule=sched
    )
    x_init_lin = rng.standard_normal(8)
    x_gt_lin = exact_pf_ode_reference(dirac_model, x_init_lin)
    x_dpm1_1step, _ = dpm_solver_1(dirac_model, x_init_lin, n_steps=1)
    x_dpm2m_2step, _ = dpm_solver_pp_2m(dirac_model, x_init_lin, n_steps=2)
    x_euler_10, _ = euler_pf_ode_solver(dirac_model, x_init_lin, n_steps=10)

    lin_err_dpm1 = float(np.linalg.norm(x_dpm1_1step - x_gt_lin))
    lin_err_dpm2m = float(np.linalg.norm(x_dpm2m_2step - x_gt_lin))
    lin_err_euler10 = float(np.linalg.norm(x_euler_10 - x_gt_lin))

    # 2. Multi-Modal Nonlinear GMM PF-ODE Benchmark (K = 4, d = 8, 16 trajectories)
    gmm, _ = make_gmm_score(d=8, K=4, tau=0.005, seed=seed)
    n_traj = 16
    X_inits = rng.standard_normal((n_traj, 8))
    X_gts = np.array([exact_pf_ode_reference(gmm, x0) for x0 in X_inits])

    nfe_grid = [10, 15, 20, 40, 100, 500, 1000]
    errors: Dict[str, Dict[int, float]] = {
        "euler": {},
        "dpm1": {},
        "dpm2m": {},
    }

    for nfe in nfe_grid:
        e_eul, e_d1, e_d2 = [], [], []
        for idx in range(n_traj):
            xe, _ = euler_pf_ode_solver(gmm, X_inits[idx], n_steps=nfe)
            e_eul.append(float(np.linalg.norm(xe - X_gts[idx])))
            if nfe <= 100:
                xd1, _ = dpm_solver_1(gmm, X_inits[idx], n_steps=nfe)
                xd2, _ = dpm_solver_pp_2m(gmm, X_inits[idx], n_steps=nfe)
                e_d1.append(float(np.linalg.norm(xd1 - X_gts[idx])))
                e_d2.append(float(np.linalg.norm(xd2 - X_gts[idx])))
        errors["euler"][nfe] = float(np.mean(e_eul))
        if nfe <= 100:
            errors["dpm1"][nfe] = float(np.mean(e_d1))
            errors["dpm2m"][nfe] = float(np.mean(e_d2))

    # Empirical convergence order slopes between NFE=20 and NFE=100 (h ratio = 5x)
    slope_euler = float(
        np.log(errors["euler"][20] / errors["euler"][100]) / np.log(100.0 / 20.0)
    )
    slope_dpm1 = float(
        np.log(errors["dpm1"][20] / errors["dpm1"][100]) / np.log(100.0 / 20.0)
    )
    slope_dpm2m = float(
        np.log(errors["dpm2m"][20] / errors["dpm2m"][100]) / np.log(100.0 / 20.0)
    )

    err_ratio_20 = errors["euler"][20] / errors["dpm2m"][20]
    nfe_collapse_vs_1000 = 1000.0 / 20.0 if errors["dpm2m"][20] < errors["euler"][1000] else 0.0

    return {
        "lin_err_dpm1_1step": lin_err_dpm1,
        "lin_err_dpm2m_2step": lin_err_dpm2m,
        "lin_err_euler_10step": lin_err_euler10,
        "errors": errors,
        "slope_euler": slope_euler,
        "slope_dpm1": slope_dpm1,
        "slope_dpm2m": slope_dpm2m,
        "err_ratio_at_20_nfe": err_ratio_20,
        "nfe_collapse_vs_euler1000": nfe_collapse_vs_1000,
    }


def main() -> None:
    res = run_benchmark(seed=42)
    print("=" * 78)
    print("DPM-Solver++ Exponential Integrator vs Naive Euler PF-ODE (VP Schedule)")
    print("=" * 78)
    print(f"Constant-Data Linear Score (1-step DPM-Solver-1) : err = {res['lin_err_dpm1_1step']:.3e}")
    print(f"Constant-Data Linear Score (2-step DPM++(2M))    : err = {res['lin_err_dpm2m_2step']:.3e}")
    print(f"Constant-Data Linear Score (10-step Naive Euler) : err = {res['lin_err_euler_10step']:.3e}")

    print("\n--- Multi-Modal GMM (K=4, d=8, 16 trajectories) Global L2 Error vs DOP853 ---")
    print(f"{'NFEs':>6} | {'Naive Euler':>13} | {'DPM-Solver-1':>13} | {'DPM-Solver++(2M)':>16} | {'Euler/DPM2M':>11}")
    print("-" * 70)
    errs = res["errors"]
    for nfe in [10, 15, 20, 40, 100, 500, 1000]:
        e_e = errs["euler"][nfe]
        if nfe in errs["dpm2m"]:
            e_1 = errs["dpm1"][nfe]
            e_2 = errs["dpm2m"][nfe]
            print(f"{nfe:>6} | {e_e:>13.4e} | {e_1:>13.4e} | {e_2:>16.4e} | {e_e / e_2:>10.1f}x")
        else:
            print(f"{nfe:>6} | {e_e:>13.4e} | {'—':>13} | {'—':>16} | {'—':>11}")

    print("\n--- Empirical Global Convergence Slopes (NFE 20 -> 100) ---")
    print(f"Naive Euler slope       : {res['slope_euler']:.2f} (theory: 1.0)")
    print(f"DPM-Solver-1 slope      : {res['slope_dpm1']:.2f} (theory: 1.0)")
    print(f"DPM-Solver++(2M) slope  : {res['slope_dpm2m']:.2f} (theory: 2.0)")
    print(
        f"DPM++(2M) @ 20 NFEs ({errs['dpm2m'][20]:.3e}) vs "
        f"Euler @ 1000 NFEs ({errs['euler'][1000]:.3e}) -> "
        f"{'50x NFE COLLAPSE!' if errs['dpm2m'][20] < errs['euler'][1000] else 'check'}"
    )


if __name__ == "__main__":
    main()
