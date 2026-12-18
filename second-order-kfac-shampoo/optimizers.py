"""Second-order and adaptive optimizers: AdamW, K-FAC, Shampoo, SOAP, and AdaFreq-SOAP.

All optimizers operate on a dict of 2D parameter matrices {name: np.ndarray} (plus optional
1D biases treated with AdamW) and record exact preconditioner-refresh counts, Newton iteration
counts, and FLOP estimates for wall-clock Pareto analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from matrix_roots import (
    cold_newton_schulz_inv,
    coupled_newton_inv_pth_root,
    exact_inv_pth_root,
    ws_newton_schulz_inv,
)


@dataclass
class OptimizerStats:
    steps: int = 0
    inv_refreshes: int = 0
    newton_iters_total: int = 0
    drift_checks: int = 0
    refresh_steps: list[int] = field(default_factory=list)
    drift_history: list[float] = field(default_factory=list)


class AdamWOptimizer:
    """Standard AdamW baseline."""

    def __init__(
        self,
        lr: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}
        self.stats = OptimizerStats()

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray], **_kwargs) -> None:
        self.stats.steps += 1
        t = self.stats.steps
        bc1 = 1.0 - self.b1 ** t
        bc2 = 1.0 - self.b2 ** t
        for k, W in params.items():
            G = grads[k]
            if k not in self.m:
                self.m[k] = np.zeros_like(W)
                self.v[k] = np.zeros_like(W)
            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * G
            self.v[k] = self.b2 * self.v[k] + (1.0 - self.b2) * (G * G)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            if self.wd > 0.0:
                W *= (1.0 - self.lr * self.wd)
            W -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class KFACOptimizer:
    """Kronecker-Factored Approximate Curvature (K-FAC) with Tikhonov damping.

    Supports solver in {"eigh", "cold_ns_fp32", "ws_ns_fp32"} where "ws_ns_fp32"
    uses Novel Algorithm 2 (Spectral-Damped Warm-Started Newton-Schulz Inverse).
    """

    def __init__(
        self,
        lr: float = 1e-2,
        beta: float = 0.95,
        damping: float = 1e-3,
        t_inv: int = 10,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        clip_norm: float = 10.0,
        solver: str = "eigh",
    ):
        self.lr = lr
        self.beta = beta
        self.damping = damping
        self.t_inv = max(1, int(t_inv))
        self.momentum = momentum
        self.wd = weight_decay
        self.clip_norm = clip_norm
        self.solver = solver
        self.A_cov: dict[str, np.ndarray] = {}
        self.B_cov: dict[str, np.ndarray] = {}
        self.A_inv: dict[str, np.ndarray] = {}
        self.B_inv: dict[str, np.ndarray] = {}
        self.vel: dict[str, np.ndarray] = {}
        self.adam_fallback = AdamWOptimizer(lr=lr, weight_decay=weight_decay)
        self.stats = OptimizerStats()

    def _invert(self, M: np.ndarray, X_prev: np.ndarray | None, lam_f: float) -> np.ndarray:
        if self.solver == "eigh":
            return exact_inv_pth_root(M, p=1, eps=lam_f, precision="fp64")
        if self.solver == "cold_ns_fp32":
            res = cold_newton_schulz_inv(M, eps=lam_f, precision="fp32", tol=1e-5)
            self.stats.newton_iters_total += res.iterations
            return res.inv_root
        if self.solver == "ws_ns_fp32":
            res = ws_newton_schulz_inv(M, X_prev, eps=lam_f, precision="fp32", tol=1e-5)
            self.stats.newton_iters_total += res.iterations
            return res.inv_root
        raise ValueError(f"Unknown KFAC solver: {self.solver}")

    def step(
        self,
        params: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        kfac_factors: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self.stats.steps += 1
        t = self.stats.steps
        refresh = (t == 1) or ((t - 1) % self.t_inv == 0)
        did_refresh = False

        for k, W in params.items():
            G = grads[k]
            if W.ndim != 2:
                self.adam_fallback.step({k: W}, {k: G})
                continue

            if kfac_factors is not None and k in kfac_factors:
                B_batch, A_batch = kfac_factors[k]
            else:
                B_batch = G @ G.T
                A_batch = G.T @ G

            if k not in self.B_cov:
                self.B_cov[k] = B_batch.copy()
                self.A_cov[k] = A_batch.copy()
                self.vel[k] = np.zeros_like(W)
            else:
                self.B_cov[k] = self.beta * self.B_cov[k] + (1.0 - self.beta) * B_batch
                self.A_cov[k] = self.beta * self.A_cov[k] + (1.0 - self.beta) * A_batch

            if refresh or k not in self.B_inv:
                lam_f = float(np.sqrt(self.damping))
                self.B_inv[k] = self._invert(self.B_cov[k], self.B_inv.get(k), lam_f)
                self.A_inv[k] = self._invert(self.A_cov[k], self.A_inv.get(k), lam_f)
                did_refresh = True

            P = self.B_inv[k] @ G @ self.A_inv[k]
            p_norm = float(np.linalg.norm(P))
            if p_norm > self.clip_norm and p_norm > 0:
                P = P * (self.clip_norm / p_norm)

            self.vel[k] = self.momentum * self.vel[k] + P
            if self.wd > 0.0:
                W *= (1.0 - self.lr * self.wd)
            W -= self.lr * self.vel[k]

        if did_refresh:
            self.stats.inv_refreshes += 1
            self.stats.refresh_steps.append(t)


class ShampooOptimizer:
    """Distributed Shampoo optimizer with pluggable inverse-4th-root solver and optional grafting.

    Supports:
    - solver="eigh": exact FP64 symmetric eigendecomposition
    - solver="cn_fp32": cold-start Coupled Newton-Schulz in FP32
    - solver="sr_cn_fp32": Spectral-Radius-Scaled Coupled Newton-Schulz in FP32
    - solver="cn_bf16": cold-start Coupled Newton-Schulz in BF16
    """

    def __init__(
        self,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-6,
        t_inv: int = 10,
        solver: str = "eigh",
        graft_adam: bool = True,
        weight_decay: float = 0.0,
        newton_tol: float = 1e-5,
        newton_max_iter: int = 45,
    ):
        self.lr = lr
        self.b1 = beta1
        self.b2 = beta2
        self.eps = eps
        self.t_inv = max(1, int(t_inv))
        self.solver = solver
        self.graft_adam = graft_adam
        self.wd = weight_decay
        self.newton_tol = newton_tol
        self.newton_max_iter = newton_max_iter

        self.L: dict[str, np.ndarray] = {}
        self.R: dict[str, np.ndarray] = {}
        self.L_inv4: dict[str, np.ndarray] = {}
        self.R_inv4: dict[str, np.ndarray] = {}
        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}
        self.adam_fallback = AdamWOptimizer(lr=lr, weight_decay=weight_decay)
        self.stats = OptimizerStats()

    def _compute_inv4(self, M: np.ndarray) -> np.ndarray:
        if self.solver == "eigh":
            return exact_inv_pth_root(M, p=4, eps=self.eps, precision="fp64")
        if self.solver == "cn_fp32":
            res = coupled_newton_inv_pth_root(
                M, p=4, eps=self.eps, max_iter=self.newton_max_iter,
                tol=self.newton_tol, precision="fp32", use_spectral_scaling=False
            )
            self.stats.newton_iters_total += res.iterations
            return res.inv_root
        if self.solver == "sr_cn_fp32":
            res = coupled_newton_inv_pth_root(
                M, p=4, eps=self.eps, max_iter=self.newton_max_iter,
                tol=self.newton_tol, precision="fp32", use_spectral_scaling=True
            )
            self.stats.newton_iters_total += res.iterations
            return res.inv_root
        if self.solver == "cn_bf16":
            res = coupled_newton_inv_pth_root(
                M, p=4, eps=self.eps, max_iter=self.newton_max_iter,
                tol=self.newton_tol, precision="bf16", use_spectral_scaling=False
            )
            self.stats.newton_iters_total += res.iterations
            return res.inv_root
        raise ValueError(f"Unknown solver: {self.solver}")

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray], **_kwargs) -> None:
        self.stats.steps += 1
        t = self.stats.steps
        refresh = (t == 1) or ((t - 1) % self.t_inv == 0)
        did_refresh = False
        bc1 = 1.0 - self.b1 ** t
        bc2_adam = 1.0 - 0.999 ** t

        for k, W in params.items():
            G = grads[k]
            if W.ndim != 2:
                self.adam_fallback.step({k: W}, {k: G})
                continue

            if k not in self.L:
                self.L[k] = G @ G.T
                self.R[k] = G.T @ G
                self.m[k] = np.zeros_like(W)
                self.v[k] = np.zeros_like(W)
            else:
                self.L[k] = self.b2 * self.L[k] + (1.0 - self.b2) * (G @ G.T)
                self.R[k] = self.b2 * self.R[k] + (1.0 - self.b2) * (G.T @ G)

            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * G
            self.v[k] = 0.999 * self.v[k] + 0.001 * (G * G)

            if refresh or k not in self.L_inv4:
                self.L_inv4[k] = self._compute_inv4(self.L[k])
                self.R_inv4[k] = self._compute_inv4(self.R[k])
                did_refresh = True

            m_hat = self.m[k] / bc1
            P = self.L_inv4[k] @ m_hat @ self.R_inv4[k]

            if self.graft_adam:
                adam_dir = m_hat / (np.sqrt(self.v[k] / bc2_adam) + 1e-8)
                p_norm = float(np.linalg.norm(P))
                a_norm = float(np.linalg.norm(adam_dir))
                if p_norm > 1e-12:
                    P = P * (a_norm / p_norm)

            if self.wd > 0.0:
                W *= (1.0 - self.lr * self.wd)
            W -= self.lr * P

        if did_refresh:
            self.stats.inv_refreshes += 1
            self.stats.refresh_steps.append(t)


class SOAPOptimizer:
    """SOAP: Shampoo eigenbasis + AdamW in the rotated eigenbasis, amortized every T_inv steps."""

    def __init__(
        self,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.95,
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        t_inv: int = 10,
        weight_decay: float = 0.0,
    ):
        self.lr = lr
        self.b1 = beta1
        self.b2 = beta2
        self.shampoo_beta = shampoo_beta
        self.eps = eps
        self.t_inv = max(1, int(t_inv))
        self.wd = weight_decay

        self.L: dict[str, np.ndarray] = {}
        self.R: dict[str, np.ndarray] = {}
        self.Q_L: dict[str, np.ndarray] = {}
        self.Q_R: dict[str, np.ndarray] = {}
        self.m: dict[str, np.ndarray] = {}
        self.v_rot: dict[str, np.ndarray] = {}
        self.adam_fallback = AdamWOptimizer(lr=lr, weight_decay=weight_decay)
        self.stats = OptimizerStats()

    def _refresh_basis(self, k: str) -> None:
        _, q_l = np.linalg.eigh(0.5 * (self.L[k] + self.L[k].T))
        _, q_r = np.linalg.eigh(0.5 * (self.R[k] + self.R[k].T))
        self.Q_L[k] = q_l
        self.Q_R[k] = q_r

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray], **_kwargs) -> None:
        self.stats.steps += 1
        t = self.stats.steps
        refresh = (t == 1) or ((t - 1) % self.t_inv == 0)
        did_refresh = False
        bc1 = 1.0 - self.b1 ** t
        bc2 = 1.0 - self.b2 ** t

        for k, W in params.items():
            G = grads[k]
            if W.ndim != 2:
                self.adam_fallback.step({k: W}, {k: G})
                continue

            if k not in self.L:
                self.L[k] = G @ G.T
                self.R[k] = G.T @ G
                self.m[k] = np.zeros_like(W)
                self.v_rot[k] = np.zeros_like(W)
                self._refresh_basis(k)
                did_refresh = True
            else:
                self.L[k] = self.shampoo_beta * self.L[k] + (1.0 - self.shampoo_beta) * (G @ G.T)
                self.R[k] = self.shampoo_beta * self.R[k] + (1.0 - self.shampoo_beta) * (G.T @ G)
                if refresh:
                    self._refresh_basis(k)
                    did_refresh = True

            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * G

            Q_L, Q_R = self.Q_L[k], self.Q_R[k]
            G_rot = Q_L.T @ G @ Q_R
            M_rot = Q_L.T @ self.m[k] @ Q_R

            self.v_rot[k] = self.b2 * self.v_rot[k] + (1.0 - self.b2) * (G_rot * G_rot)
            U_rot = (M_rot / bc1) / (np.sqrt(self.v_rot[k] / bc2) + self.eps)
            U = Q_L @ U_rot @ Q_R.T

            if self.wd > 0.0:
                W *= (1.0 - self.lr * self.wd)
            W -= self.lr * U

        if did_refresh:
            self.stats.inv_refreshes += 1
            self.stats.refresh_steps.append(t)


class AdaFreqSOAPOptimizer:
    """Novel Algorithm 1: Drift-Triggered Adaptive-Frequency SOAP (AdaFreq-SOAP).

    Maintains Kronecker accumulators directly in the rotated eigenbasis:
        C_L = Q_L^T L_t Q_L,   C_R = Q_R^T R_t Q_R
    using the already-computed G_rot = Q_L^T G Q_R, giving exact O(d^2) drift detection:
        Delta(Q, L_t) = sqrt(max(0, ||C_L||_F^2 - ||diag(C_L)||_2^2)) / ||C_L||_F
    with ZERO extra GEMMs.
    """

    def __init__(
        self,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.95,
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        drift_threshold: float = 0.12,
        t_min: int = 2,
        t_max: int = 250,
        weight_decay: float = 0.0,
    ):
        self.lr = lr
        self.b1 = beta1
        self.b2 = beta2
        self.shampoo_beta = shampoo_beta
        self.eps = eps
        self.drift_threshold = drift_threshold
        self.t_min = max(1, int(t_min))
        self.t_max = max(self.t_min, int(t_max))
        self.wd = weight_decay

        self.C_L: dict[str, np.ndarray] = {}
        self.C_R: dict[str, np.ndarray] = {}
        self.Q_L: dict[str, np.ndarray] = {}
        self.Q_R: dict[str, np.ndarray] = {}
        self.m: dict[str, np.ndarray] = {}
        self.v_rot: dict[str, np.ndarray] = {}
        self.last_refresh: dict[str, int] = {}
        self.adam_fallback = AdamWOptimizer(lr=lr, weight_decay=weight_decay)
        self.stats = OptimizerStats()

    @staticmethod
    def offdiag_drift(C: np.ndarray) -> float:
        """Exact O(d^2) relative off-diagonal Frobenius energy ||C - diag(C)||_F / ||C||_F."""
        total_sq = float(np.sum(C * C))
        if total_sq <= 1e-30:
            return 0.0
        diag_sq = float(np.sum(np.diag(C) ** 2))
        off_sq = max(0.0, total_sq - diag_sq)
        return float(np.sqrt(off_sq / total_sq))

    def _refresh_from_rotated(self, k: str) -> None:
        evals_l, u_l = np.linalg.eigh(0.5 * (self.C_L[k] + self.C_L[k].T))
        evals_r, u_r = np.linalg.eigh(0.5 * (self.C_R[k] + self.C_R[k].T))
        self.Q_L[k] = self.Q_L[k] @ u_l
        self.Q_R[k] = self.Q_R[k] @ u_r
        self.C_L[k] = np.diag(np.maximum(evals_l, 0.0))
        self.C_R[k] = np.diag(np.maximum(evals_r, 0.0))

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray], **_kwargs) -> None:
        self.stats.steps += 1
        t = self.stats.steps
        did_refresh = False
        max_step_drift = 0.0
        bc1 = 1.0 - self.b1 ** t
        bc2 = 1.0 - self.b2 ** t

        for k, W in params.items():
            G = grads[k]
            if W.ndim != 2:
                self.adam_fallback.step({k: W}, {k: G})
                continue

            m_dim, n_dim = W.shape
            if k not in self.C_L:
                self.Q_L[k] = np.eye(m_dim, dtype=np.float64)
                self.Q_R[k] = np.eye(n_dim, dtype=np.float64)
                self.C_L[k] = G @ G.T
                self.C_R[k] = G.T @ G
                self.m[k] = np.zeros_like(W)
                self.v_rot[k] = np.zeros_like(W)
                self._refresh_from_rotated(k)
                self.last_refresh[k] = t
                did_refresh = True
                G_rot = self.Q_L[k].T @ G @ self.Q_R[k]
            else:
                G_rot = self.Q_L[k].T @ G @ self.Q_R[k]
                self.C_L[k] = self.shampoo_beta * self.C_L[k] + (1.0 - self.shampoo_beta) * (G_rot @ G_rot.T)
                self.C_R[k] = self.shampoo_beta * self.C_R[k] + (1.0 - self.shampoo_beta) * (G_rot.T @ G_rot)

                self.stats.drift_checks += 1
                drift = max(self.offdiag_drift(self.C_L[k]), self.offdiag_drift(self.C_R[k]))
                max_step_drift = max(max_step_drift, drift)
                age = t - self.last_refresh[k]
                if (age >= self.t_min and drift > self.drift_threshold) or (age >= self.t_max):
                    self._refresh_from_rotated(k)
                    self.last_refresh[k] = t
                    did_refresh = True
                    G_rot = self.Q_L[k].T @ G @ self.Q_R[k]

            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * G
            M_rot = self.Q_L[k].T @ self.m[k] @ self.Q_R[k]
            self.v_rot[k] = self.b2 * self.v_rot[k] + (1.0 - self.b2) * (G_rot * G_rot)

            U_rot = (M_rot / bc1) / (np.sqrt(self.v_rot[k] / bc2) + self.eps)
            U = self.Q_L[k] @ U_rot @ self.Q_R[k].T

            if self.wd > 0.0:
                W *= (1.0 - self.lr * self.wd)
            W -= self.lr * U

        self.stats.drift_history.append(max_step_drift)
        if did_refresh:
            self.stats.inv_refreshes += 1
            self.stats.refresh_steps.append(t)
