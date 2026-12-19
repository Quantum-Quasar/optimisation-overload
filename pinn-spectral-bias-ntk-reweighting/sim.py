"""Quantitative NumPy simulator for PINN Spectral Bias & NTK Adaptive Loss Reweighting.

Solves the 1D Stiff Helmholtz PDE on x in [0, 1]:
    u_xx(x) + omega^2 * u(x) = f(x),    u(0) = u*(0),  u(1) = u*(1)
with exact multi-frequency solution:
    u*(x) = sin(pi * x) + 0.5 * sin(omega * x) + 0.25 * cos(2 * pi * x)

Compares 3 weighting strategies across stiffness regimes omega in {6.0, 12.0, 18.0}:
1. fixed_weight       : Constant lambda_u = 1.0, lambda_r = 1.0 (suffers O(omega^4) NTK disparity)
2. gradnorm_causal    : Gradient-norm balancing + causal spatial weighting
3. ntk_trace_adaptive : Wang et al. NTK-trace adaptive reweighting:
                        lambda_u = Tr(K) / Tr(K_uu), lambda_r = Tr(K) / Tr(K_rr)

Uses an exact analytical 1-hidden-layer sinusoidal PINN (H=64) so u(x), u_xx(x), and the
exact empirical NTK blocks K_uu = J_u J_u^T, K_rr = J_r J_r^T are computed without finite-diff error.
"""

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Tuple
import numpy as np

METHODS = [
    "fixed_weight",
    "gradnorm_causal",
    "ntk_trace_adaptive",
]

STIFFNESS_REGIMES = [6.0, 12.0, 18.0]


def exact_solution(x: np.ndarray, omega: float) -> np.ndarray:
    return np.sin(np.pi * x) + 0.5 * np.sin(omega * x) + 0.25 * np.cos(2.0 * np.pi * x)


def exact_rhs(x: np.ndarray, omega: float) -> np.ndarray:
    # f(x) = u*_xx + omega^2 * u*
    return (
        (omega * omega - np.pi * np.pi) * np.sin(np.pi * x)
        + 0.25 * (omega * omega - 4.0 * np.pi * np.pi) * np.cos(2.0 * np.pi * x)
    )


class SinusoidalPINN:
    """Exact 1D sinusoidal-feature PINN u(x) = sum_j c_j * sin(w_j * x + b_j) + d.

    Training output weights (c, d) and phases/frequencies (or fixed multiscale Fourier basis +
    trainable linear readout + phase shifts) gives exact analytical u_xx and exact NTK blocks.
    Here we train (c, b, d) (2*H + 1 = 129 params) with multiscale fixed frequencies w_j
    spanning [pi, 1.5*omega], which exhibits genuine nonlinear NTK evolution & exact O(omega^4)
    residual-vs-BC eigenvalue disparity.
    """

    def __init__(self, hidden: int = 64, omega: float = 12.0, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.H = hidden
        self.omega = omega
        # Multiscale frequencies covering low (pi, 2*pi) and stiff (omega) modes
        base_freqs = np.linspace(np.pi, max(2.0 * np.pi, 1.4 * omega), hidden)
        # Ensure exact resonance frequencies are well-represented in the span
        base_freqs[0] = np.pi
        base_freqs[1] = 2.0 * np.pi
        base_freqs[2] = omega
        self.w = base_freqs
        self.c = rng.standard_normal(hidden) * 0.05
        self.b = rng.uniform(-np.pi, np.pi, size=hidden)
        self.d = np.array([0.0], dtype=np.float64)

    def get_params(self) -> np.ndarray:
        return np.concatenate([self.c, self.b, self.d])

    def set_params(self, theta: np.ndarray) -> None:
        self.c = theta[: self.H].copy()
        self.b = theta[self.H : 2 * self.H].copy()
        self.d = theta[2 * self.H :].copy()

    def forward_and_jacobians(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return u(x), r(x) = u_xx + omega^2 u, J_u (N x P), J_r (N x P)."""
        # z: (N, H)
        z = x[:, None] * self.w[None, :] + self.b[None, :]
        s = np.sin(z)
        cs = np.cos(z)
        u = s @ self.c + self.d[0]

        # Helmholtz operator factor per neuron: alpha_j = omega^2 - w_j^2
        alpha = (self.omega * self.omega) - (self.w * self.w)
        r = (s * alpha[None, :]) @ self.c + (self.omega * self.omega) * self.d[0]

        n = x.shape[0]
        # J_u = [du/dc, du/db, du/dd]
        ju_c = s
        ju_b = cs * self.c[None, :]
        ju_d = np.ones((n, 1), dtype=np.float64)
        J_u = np.concatenate([ju_c, ju_b, ju_d], axis=1)

        # J_r = [dr/dc, dr/db, dr/dd]
        jr_c = s * alpha[None, :]
        jr_b = cs * (self.c * alpha)[None, :]
        jr_d = np.full((n, 1), self.omega * self.omega, dtype=np.float64)
        J_r = np.concatenate([jr_c, jr_b, jr_d], axis=1)
        return u, r, J_u, J_r


def compute_ntk_stats(J_u_bc: np.ndarray, J_r_int: np.ndarray) -> Dict[str, float]:
    """Compute exact empirical NTK traces and top/condition eigenvalues."""
    K_uu = J_u_bc @ J_u_bc.T
    K_rr = J_r_int @ J_r_int.T
    tr_u = float(np.trace(K_uu))
    tr_r = float(np.trace(K_rr))
    eig_u = np.linalg.eigvalsh(K_uu)
    eig_r = np.linalg.eigvalsh(K_rr)
    return {
        "tr_u": tr_u,
        "tr_r": tr_r,
        "trace_ratio_r_over_u": tr_r / max(tr_u, 1e-12),
        "max_eig_u": float(eig_u[-1]),
        "max_eig_r": float(eig_r[-1]),
        "eig_ratio_r_over_u": float(eig_r[-1]) / max(float(eig_u[-1]), 1e-12),
    }


@dataclass(frozen=True)
class PINNRunResult:
    omega: float
    method: str
    init_trace_ratio_r_over_u: float
    final_weighted_trace_ratio: float
    final_l2_rel_err: float
    final_bc_err: float
    final_pde_mse: float
    convergence_rate_per_100: float
    l2_improvement_vs_fixed: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def train_pinn(
    omega: float,
    method: str,
    steps: int = 800,
    n_int: int = 64,
    hidden: int = 64,
    seed: int = 42,
) -> Dict[str, float]:
    """Train SinusoidalPINN on 1D stiff Helmholtz PDE using full-batch stable GD."""
    model = SinusoidalPINN(hidden=hidden, omega=omega, seed=seed)
    x_bc = np.array([0.0, 1.0], dtype=np.float64)
    u_bc_true = exact_solution(x_bc, omega)

    x_int = np.linspace(0.02, 0.98, n_int, dtype=np.float64)
    f_int = exact_rhs(x_int, omega)

    x_eval = np.linspace(0.0, 1.0, 201, dtype=np.float64)
    u_eval_true = exact_solution(x_eval, omega)
    u_eval_norm = float(np.linalg.norm(u_eval_true))

    # Initial NTK measurement
    _, _, Ju0, _ = model.forward_and_jacobians(x_bc)
    _, _, _, Jr0 = model.forward_and_jacobians(x_int)
    init_ntk = compute_ntk_stats(Ju0, Jr0)

    # Initial L2 error
    u0, _, _, _ = model.forward_and_jacobians(x_eval)
    init_l2 = float(np.linalg.norm(u0 - u_eval_true) / u_eval_norm)

    lam_u = 1.0
    lam_r = 1.0

    # Stability-calibrated base step size using exact top eigenvalue of composite weighted NTK
    for step in range(steps):
        u_bc, _, J_u, _ = model.forward_and_jacobians(x_bc)
        _, r_int, _, J_r = model.forward_and_jacobians(x_int)

        res_u = u_bc - u_bc_true  # (2,)
        res_r = r_int - f_int  # (n_int,)

        # Gradients of 0.5 * mean(res^2)
        g_u = (J_u.T @ res_u) / x_bc.size
        g_r = (J_r.T @ res_r) / x_int.size

        if method == "fixed_weight":
            lam_u, lam_r = 1.0, 1.0
            # Effective top curvature of composite loss
            if step % 50 == 0:
                tr_u = float(np.sum(J_u * J_u)) / x_bc.size
                tr_r = float(np.sum(J_r * J_r)) / x_int.size
                lr = 0.85 / max(tr_u + tr_r, 1e-12)
            grad = lam_u * g_u + lam_r * g_r

        elif method == "gradnorm_causal":
            # Causal spatial weights along x in [0, 1] + gradient-norm balancing
            sq_r = res_r * res_r
            cum_r = np.concatenate([[0.0], np.cumsum(sq_r[:-1])])
            eps_c = 0.25 / max(float(np.mean(sq_r)) * n_int, 1e-12)
            w_causal = np.exp(-np.clip(eps_c * cum_r, 0.0, 4.0))
            w_causal /= max(float(np.mean(w_causal)), 1e-12)
            g_r_causal = (J_r.T @ (w_causal * res_r)) / x_int.size

            if step % 20 == 0:
                nu = float(np.linalg.norm(g_u))
                nr = float(np.linalg.norm(g_r_causal))
                if nu > 1e-12 and nr > 1e-12:
                    # Smooth EMA update for GradNorm ratio
                    target_lu = min(5e4, max(1.0, nr / nu))
                    lam_u = 0.7 * lam_u + 0.3 * target_lu
                    lam_r = 1.0
                tr_u = float(np.sum(J_u * J_u)) / x_bc.size
                tr_r = float(np.sum(J_r * J_r)) / x_int.size
                lr = 0.75 / max(lam_u * tr_u + lam_r * tr_r, 1e-12)
            grad = lam_u * g_u + lam_r * g_r_causal

        elif method == "ntk_trace_adaptive":
            if step % 20 == 0:
                # Wang et al. NTK-trace adaptive reweighting (per-sample normalized traces)
                tr_u = float(np.sum(J_u * J_u)) / x_bc.size
                tr_r = float(np.sum(J_r * J_r)) / x_int.size
                tr_tot = tr_u + tr_r
                lam_u = tr_tot / max(tr_u, 1e-12)
                lam_r = tr_tot / max(tr_r, 1e-12)
                # Exact top-curvature step size for weighted composite loss
                lr = 0.95 / max(lam_u * tr_u + lam_r * tr_r, 1e-12)
            grad = lam_u * g_u + lam_r * g_r
        else:
            raise ValueError(f"Unknown method: {method}")

        theta = model.get_params() - lr * grad
        model.set_params(theta)

    # Final evaluation
    u_bc_f, _, J_u_f, _ = model.forward_and_jacobians(x_bc)
    _, r_int_f, _, J_r_f = model.forward_and_jacobians(x_int)
    u_eval_f, _, _, _ = model.forward_and_jacobians(x_eval)

    final_l2 = float(np.linalg.norm(u_eval_f - u_eval_true) / u_eval_norm)
    final_bc = float(np.max(np.abs(u_bc_f - u_bc_true)))
    final_pde_mse = float(np.mean((r_int_f - f_int) ** 2))

    tr_u_f = float(np.sum(J_u_f * J_u_f)) / x_bc.size
    tr_r_f = float(np.sum(J_r_f * J_r_f)) / x_int.size
    weighted_ratio = (lam_r * tr_r_f) / max(lam_u * tr_u_f, 1e-12)

    # Exponential convergence rate per 100 steps: -log(final_l2 / init_l2) / (steps / 100)
    conv_rate = -float(np.log(max(final_l2, 1e-12) / max(init_l2, 1e-12))) / (steps / 100.0)

    return {
        "init_trace_ratio_r_over_u": init_ntk["trace_ratio_r_over_u"],
        "final_weighted_trace_ratio": weighted_ratio,
        "final_l2_rel_err": final_l2,
        "final_bc_err": final_bc,
        "final_pde_mse": final_pde_mse,
        "convergence_rate_per_100": conv_rate,
    }


def run_graveyard_diagnostics(seed: int = 42) -> Dict[str, float]:
    """Quantify graveyard failure modes:
    1. Naive constant huge BC penalty (lam_u = 1e6) at omega=6.0 -> starves PDE residual.
    2. Unclipped per-step aggressive step size without NTK curvature normalization -> diverges (NaN/blowup).
    """
    # 1. Oversized fixed BC weight lam_u = 1e6 at omega=6.0
    omega = 6.0
    model = SinusoidalPINN(hidden=64, omega=omega, seed=seed)
    x_bc = np.array([0.0, 1.0])
    u_bc_true = exact_solution(x_bc, omega)
    x_int = np.linspace(0.02, 0.98, 64)
    f_int = exact_rhs(x_int, omega)
    x_eval = np.linspace(0.0, 1.0, 201)
    u_eval_true = exact_solution(x_eval, omega)

    lam_u_bad = 1e6
    for step in range(400):
        u_bc, _, J_u, _ = model.forward_and_jacobians(x_bc)
        _, r_int, _, J_r = model.forward_and_jacobians(x_int)
        g_u = (J_u.T @ (u_bc - u_bc_true)) / 2.0
        g_r = (J_r.T @ (r_int - f_int)) / 64.0
        if step % 50 == 0:
            tr_u = float(np.sum(J_u * J_u)) / 2.0
            tr_r = float(np.sum(J_r * J_r)) / 64.0
            lr = 0.85 / (lam_u_bad * tr_u + tr_r)
        model.set_params(model.get_params() - lr * (lam_u_bad * g_u + g_r))

    u_ev, _, _, _ = model.forward_and_jacobians(x_eval)
    oversized_bc_l2 = float(np.linalg.norm(u_ev - u_eval_true) / np.linalg.norm(u_eval_true))

    # 2. Unscaled fixed learning rate lr=1e-3 at omega=18.0 (violates 2 / lambda_max(K_rr))
    model2 = SinusoidalPINN(hidden=64, omega=18.0, seed=seed)
    f_int_18 = exact_rhs(x_int, 18.0)
    u_bc_18 = exact_solution(x_bc, 18.0)
    max_norm = 0.0
    diverged = 0.0
    for _ in range(15):
        u_bc, _, J_u, _ = model2.forward_and_jacobians(x_bc)
        _, r_int, _, J_r = model2.forward_and_jacobians(x_int)
        g = (J_u.T @ (u_bc - u_bc_18)) / 2.0 + (J_r.T @ (r_int - f_int_18)) / 64.0
        nxt = model2.get_params() - 1e-3 * g
        if not np.all(np.isfinite(nxt)) or float(np.linalg.norm(nxt)) > 1e8:
            diverged = 1.0
            max_norm = 1e9
            break
        max_norm = max(max_norm, float(np.linalg.norm(nxt)))
        model2.set_params(nxt)

    return {
        "oversized_bc_1e6_l2_err": oversized_bc_l2,
        "unscaled_lr_omega18_diverged": diverged,
        "unscaled_lr_omega18_max_norm": max_norm,
    }


def run_all_benchmarks() -> Dict[str, Any]:
    rows: List[PINNRunResult] = []
    for omega in STIFFNESS_REGIMES:
        raw: Dict[str, Dict[str, float]] = {}
        for m in METHODS:
            raw[m] = train_pinn(omega=omega, method=m)
        fixed_l2 = raw["fixed_weight"]["final_l2_rel_err"]
        for m in METHODS:
            r = raw[m]
            rows.append(
                PINNRunResult(
                    omega=omega,
                    method=m,
                    init_trace_ratio_r_over_u=r["init_trace_ratio_r_over_u"],
                    final_weighted_trace_ratio=r["final_weighted_trace_ratio"],
                    final_l2_rel_err=r["final_l2_rel_err"],
                    final_bc_err=r["final_bc_err"],
                    final_pde_mse=r["final_pde_mse"],
                    convergence_rate_per_100=r["convergence_rate_per_100"],
                    l2_improvement_vs_fixed=fixed_l2 / max(r["final_l2_rel_err"], 1e-12),
                )
            )
    return {
        "rows": [r.to_dict() for r in rows],
        "diagnostics": run_graveyard_diagnostics(),
    }


if __name__ == "__main__":
    data = run_all_benchmarks()
    print("=== Stiff 1D Helmholtz PINN: Fixed vs GradNorm+Causal vs NTK-Trace Adaptive ===")
    print(f"{'omega':>5} {'method':<20} {'Tr_r/Tr_u':>10} {'W_TrRatio':>10} {'L2_Err':>8} {'vsFix':>7} {'BC_Err':>8} {'Rate/100':>9}")
    for r in data["rows"]:
        print(
            f"{r['omega']:>5.1f} {r['method']:<20} {r['init_trace_ratio_r_over_u']:>10.1f} "
            f"{r['final_weighted_trace_ratio']:>10.3f} {r['final_l2_rel_err']:>8.4f} "
            f"{r['l2_improvement_vs_fixed']:>6.2f}x {r['final_bc_err']:>8.4f} {r['convergence_rate_per_100']:>9.3f}"
        )
    print("\n=== Graveyard Diagnostics ===")
    for k, v in data["diagnostics"].items():
        print(f"  {k}: {v:.4f}")
