"""Deterministic NumPy Optimizers for SOAP x 2:4 Sparse Co-Design.

Implements:
  - DenseAdamW
  - DenseAdaFreqSOAP (blocked Kronecker SOAP with O(d^2) zero-GEMM drift trigger
    and doubly-stochastic second-moment transport)
  - AdamWFwd24SRSTE (forward-only row-wise 2:4 SR-STE baseline)
  - NaiveSOAPT24 (uncoordinated SOAP + un-damped STE T24 without variance transport
    or eigenbasis-mask synchronization)
  - SupportLockSOAPT24 (novel subspace-aware blocked SOAP with Tikhonov floor +
    doubly-stochastic variance transport + eigenbasis-synchronized hysteresis T24 +
    DD-T24 curriculum)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .t24_masks import (
    SynchronizedHysteresisT24,
    exact_t24_mask,
    is_valid_t24_mask,
    row_24_mask,
)


def offdiag_drift(rotated_cov: np.ndarray) -> float:
    """Exact O(d^2) zero-GEMM off-diagonal Frobenius energy ratio.

    Delta(Q, L_t) = sqrt(max(0, ||C||_F^2 - ||diag(C)||_2^2)) / ||C||_F
    where C = Q^T L_t Q is the covariance in the current eigenbasis.
    """
    frob_sq = float(np.sum(rotated_cov * rotated_cov))
    if frob_sq <= 1e-30:
        return 0.0
    diag = np.diag(rotated_cov)
    diag_sq = float(np.sum(diag * diag))
    off_sq = max(0.0, frob_sq - diag_sq)
    return float(np.sqrt(off_sq / frob_sq))


def rotate_second_moment_doubly_stochastic(
    v_block: np.ndarray,
    q_l_old: np.ndarray,
    q_l_new: np.ndarray,
    q_r_old: np.ndarray,
    q_r_new: np.ndarray,
) -> np.ndarray:
    """Exact doubly-stochastic transport of rotated AdamW second moment v_rot.

    For orthogonal transition matrices P_L = Q_{L,new}^T Q_{L,old} and
    P_R = Q_{R,new}^T Q_{R,old}, the Hadamard squares P_L^{o2} and P_R^{o2} are
    doubly stochastic, so:
        v_new = (P_L^{o2}) @ v_old @ (P_R^{o2})^T
    strictly preserves non-negativity (v_new >= 0) and exact total energy
    (sum(v_new) == sum(v_old)) while eliminating post-refresh overshoot spikes.
    """
    pl_sq = (q_l_new.T @ q_l_old) ** 2
    pr_sq = (q_r_new.T @ q_r_old) ** 2
    return np.maximum(pl_sq @ v_block @ pr_sq.T, 0.0)


def cosine_lr(base_lr: float, step: int, total_steps: int, min_ratio: float = 0.05) -> float:
    """Standard cosine learning rate schedule."""
    progress = min(max((step - 1) / max(total_steps - 1, 1), 0.0), 1.0)
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress)))


class BlockedSOAPState:
    """Block-diagonal Kronecker SOAP preconditioner state with strict Tikhonov floor."""

    def __init__(
        self,
        shape: tuple[int, int],
        block_size: int = 16,
        beta1: float = 0.9,
        beta2: float = 0.95,
        shampoo_beta: float = 0.92,
        eps_adam: float = 1e-8,
        tikhonov_eps: float = 1e-6,
        drift_threshold: float = 0.22,
        t_min_refresh: int = 12,
        t_max_refresh: int = 140,
        use_ds_variance_transport: bool = True,
    ) -> None:
        m, n = shape
        if m % block_size != 0 or n % block_size != 0:
            raise ValueError(f"Shape {shape} must be divisible by block_size {block_size}.")
        self.m, self.n = m, n
        self.b = block_size
        self.km = m // block_size
        self.kn = n // block_size
        self.beta1 = beta1
        self.beta2 = beta2
        self.shampoo_beta = shampoo_beta
        self.eps_adam = eps_adam
        self.tikhonov_eps = tikhonov_eps
        self.drift_threshold = drift_threshold
        self.t_min_refresh = t_min_refresh
        self.t_max_refresh = t_max_refresh
        self.use_ds_variance_transport = use_ds_variance_transport

        self.L = [np.eye(self.b, dtype=np.float64) * tikhonov_eps for _ in range(self.km)]
        self.R = [np.eye(self.b, dtype=np.float64) * tikhonov_eps for _ in range(self.kn)]
        self.QL = [np.eye(self.b, dtype=np.float64) for _ in range(self.km)]
        self.QR = [np.eye(self.b, dtype=np.float64) for _ in range(self.kn)]

        self.m_rot = np.zeros(shape, dtype=np.float64)
        self.v_rot = np.zeros(shape, dtype=np.float64)
        self.steps_since_refresh = t_min_refresh
        self.refresh_count = 0
        self.max_drift_seen = 0.0
        self.min_eig_seen = float("inf")

    def _project_to_eigenbasis(self, mat: np.ndarray) -> np.ndarray:
        out = np.empty_like(mat)
        b = self.b
        for i in range(self.km):
            r0, r1 = i * b, (i + 1) * b
            ql_t = self.QL[i].T
            for j in range(self.kn):
                c0, c1 = j * b, (j + 1) * b
                out[r0:r1, c0:c1] = ql_t @ mat[r0:r1, c0:c1] @ self.QR[j]
        return out

    def _project_from_eigenbasis(self, mat_rot: np.ndarray) -> np.ndarray:
        out = np.empty_like(mat_rot)
        b = self.b
        for i in range(self.km):
            r0, r1 = i * b, (i + 1) * b
            ql = self.QL[i]
            for j in range(self.kn):
                c0, c1 = j * b, (j + 1) * b
                out[r0:r1, c0:c1] = ql @ mat_rot[r0:r1, c0:c1] @ self.QR[j].T
        return out

    def update_factors_and_check_drift(self, grad: np.ndarray) -> float:
        """Update blocked Kronecker factors and compute max O(d^2) off-diagonal drift."""
        b = self.b
        sb = self.shampoo_beta
        max_d = 0.0

        for i in range(self.km):
            r0, r1 = i * b, (i + 1) * b
            g_row = grad[r0:r1, :]
            cov_l = g_row @ g_row.T
            self.L[i] = sb * self.L[i] + (1.0 - sb) * cov_l
            c_rot = self.QL[i].T @ self.L[i] @ self.QL[i]
            d_val = offdiag_drift(c_rot)
            if d_val > max_d:
                max_d = d_val

        for j in range(self.kn):
            c0, c1 = j * b, (j + 1) * b
            g_col = grad[:, c0:c1]
            cov_r = g_col.T @ g_col
            self.R[j] = sb * self.R[j] + (1.0 - sb) * cov_r
            c_rot = self.QR[j].T @ self.R[j] @ self.QR[j]
            d_val = offdiag_drift(c_rot)
            if d_val > max_d:
                max_d = d_val

        self.max_drift_seen = max(self.max_drift_seen, max_d)
        return max_d

    def refresh_eigenbasis(self) -> None:
        """Recompute exact symmetric eigenbases with strict Tikhonov floor and transport moments."""
        old_ql = [q.copy() for q in self.QL]
        old_qr = [q.copy() for q in self.QR]
        m_orig = self._project_from_eigenbasis(self.m_rot)
        eps = self.tikhonov_eps
        eye_b = np.eye(self.b, dtype=np.float64)

        for i in range(self.km):
            sym_l = 0.5 * (self.L[i] + self.L[i].T) + eps * eye_b
            eigvals, eigvecs = np.linalg.eigh(sym_l)
            self.min_eig_seen = min(self.min_eig_seen, float(eigvals[0]))
            self.QL[i] = eigvecs

        for j in range(self.kn):
            sym_r = 0.5 * (self.R[j] + self.R[j].T) + eps * eye_b
            eigvals, eigvecs = np.linalg.eigh(sym_r)
            self.min_eig_seen = min(self.min_eig_seen, float(eigvals[0]))
            self.QR[j] = eigvecs

        self.m_rot = self._project_to_eigenbasis(m_orig)

        if self.use_ds_variance_transport:
            v_new = np.empty_like(self.v_rot)
            b = self.b
            for i in range(self.km):
                r0, r1 = i * b, (i + 1) * b
                for j in range(self.kn):
                    c0, c1 = j * b, (j + 1) * b
                    v_new[r0:r1, c0:c1] = rotate_second_moment_doubly_stochastic(
                        self.v_rot[r0:r1, c0:c1],
                        old_ql[i],
                        self.QL[i],
                        old_qr[j],
                        self.QR[j],
                    )
            self.v_rot = v_new

        self.steps_since_refresh = 0
        self.refresh_count += 1

    def step_direction(
        self,
        grad: np.ndarray,
        step: int,
        adaptive_drift: bool = True,
        fixed_refresh_period: int | None = None,
        force_refresh: bool = False,
    ) -> tuple[np.ndarray, bool, float]:
        """Compute SOAP preconditioned update direction."""
        drift = self.update_factors_and_check_drift(grad)
        self.steps_since_refresh += 1

        did_refresh = False
        if force_refresh or step == 1:
            self.refresh_eigenbasis()
            did_refresh = True
        elif adaptive_drift:
            if (
                self.steps_since_refresh >= self.t_min_refresh
                and drift >= self.drift_threshold
            ) or self.steps_since_refresh >= self.t_max_refresh:
                self.refresh_eigenbasis()
                did_refresh = True
        elif fixed_refresh_period is not None:
            if step % fixed_refresh_period == 0:
                self.refresh_eigenbasis()
                did_refresh = True

        g_rot = self._project_to_eigenbasis(grad)
        self.m_rot = self.beta1 * self.m_rot + (1.0 - self.beta1) * g_rot
        self.v_rot = self.beta2 * self.v_rot + (1.0 - self.beta2) * (g_rot * g_rot)

        m_hat = self.m_rot / (1.0 - self.beta1 ** step)
        v_hat = self.v_rot / (1.0 - self.beta2 ** step)
        u_rot = m_hat / (np.sqrt(v_hat) + self.eps_adam)
        direction = self._project_from_eigenbasis(u_rot)
        return direction, did_refresh, drift


@dataclass
class RunResult:
    name: str
    kappa: float
    final_loss: float
    initial_loss: float
    loss_history: list[float]
    mean_flip_rate: float
    late_flip_rate: float
    refresh_count: int
    valid_t24_pct: float
    min_eig_seen: float
    steps_to_target: int


class IllConditionedMatrixProblem:
    """Ill-conditioned Kronecker-factored matrix regression with mid-training phase shift.

    Loss: f_t(W) = 0.5 * || A_t (W - W*) B_t ||_F^2
    Stochastic gradient (curvature-aligned mini-batch observation noise):
        g_t(W) = A_t^T A_t (W - W*) B_t B_t^T + A_t^T E_t B_t^T
    Hessian H_t = (B_t^T B_t) kron (A_t^T A_t) has exact condition number kappa.
    """

    def __init__(
        self,
        m: int = 32,
        n: int = 32,
        kappa: float = 1e4,
        shift_step: int = 150,
        shift_angle: float = 1.10,
        seed: int = 42,
        obs_noise_std: float = 0.008,
        dense_tail_scale: float = 0.015,
        max_steps: int = 400,
    ) -> None:
        self.m = m
        self.n = n
        self.kappa = kappa
        self.shift_step = shift_step
        self.obs_noise_std = obs_noise_std
        rng = np.random.default_rng(seed)

        q_u1 = np.zeros((m, m), dtype=np.float64)
        q_v1 = np.zeros((n, n), dtype=np.float64)
        q_u2 = np.zeros((m, m), dtype=np.float64)
        q_v2 = np.zeros((n, n), dtype=np.float64)
        b = 16
        for bi in range(m // b):
            s = slice(bi * b, (bi + 1) * b)
            qu, _ = np.linalg.qr(rng.standard_normal((b, b)))
            su = rng.standard_normal((b, b))
            su = 0.5 * (su - su.T)
            su /= np.linalg.norm(su, 2) + 1e-12
            q_u1[s, s] = qu
            q_u2[s, s] = self._cayley_rotation(su * shift_angle) @ qu
        for bj in range(n // b):
            s = slice(bj * b, (bj + 1) * b)
            qv, _ = np.linalg.qr(rng.standard_normal((b, b)))
            sv = rng.standard_normal((b, b))
            sv = 0.5 * (sv - sv.T)
            sv /= np.linalg.norm(sv, 2) + 1e-12
            q_v1[s, s] = qv
            q_v2[s, s] = self._cayley_rotation(sv * shift_angle) @ qv

        sig_a = np.geomspace(1.0, kappa ** 0.25, m)
        sig_b = np.geomspace(1.0, kappa ** 0.25, n)
        sig_a = sig_a / sig_a[-1]
        sig_b = sig_b / sig_b[-1]

        self.A1 = q_u1 @ np.diag(sig_a) @ q_u1.T
        self.B1 = q_v1 @ np.diag(sig_b) @ q_v1.T
        self.A2 = q_u2 @ np.diag(sig_a) @ q_u2.T
        self.B2 = q_v2 @ np.diag(sig_b) @ q_v2.T

        self.AtA1 = self.A1.T @ self.A1
        self.BBt1 = self.B1 @ self.B1.T
        self.AtA2 = self.A2.T @ self.A2
        self.BBt2 = self.B2 @ self.B2.T

        w_raw = rng.standard_normal((m, n))
        t24_m, _ = exact_t24_mask(w_raw)
        self.W_star = w_raw * t24_m + dense_tail_scale * w_raw * (1.0 - t24_m)
        self.W0 = rng.standard_normal((m, n)) * 0.20

        noise_rng = np.random.default_rng(seed + 999)
        if obs_noise_std > 0.0:
            self.obs_noise = noise_rng.normal(0.0, obs_noise_std, size=(max_steps + 2, m, n))
        else:
            self.obs_noise = None

    @staticmethod
    def _cayley_rotation(skew: np.ndarray) -> np.ndarray:
        eye = np.eye(skew.shape[0], dtype=np.float64)
        return np.linalg.solve(eye - skew, eye + skew)

    def _ab(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if step < self.shift_step:
            return self.A1, self.B1, self.AtA1, self.BBt1
        return self.A2, self.B2, self.AtA2, self.BBt2

    def loss_and_grad(self, W_eff: np.ndarray, step: int) -> tuple[float, np.ndarray]:
        A, B, AtA, BBt = self._ab(step)
        diff = W_eff - self.W_star
        res = A @ diff @ B
        loss = 0.5 * float(np.sum(res * res))
        grad = AtA @ diff @ BBt
        if self.obs_noise is not None:
            grad = grad + A.T @ self.obs_noise[step % len(self.obs_noise)] @ B.T
        return loss, grad


def run_dense_adamw(
    problem: IllConditionedMatrixProblem,
    steps: int = 320,
    lr: float = 0.06,
    wd: float = 1e-4,
    target_loss: float = 5e-3,
) -> RunResult:
    W = problem.W0.copy()
    m_buf = np.zeros_like(W)
    v_buf = np.zeros_like(W)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    losses: list[float] = []
    steps_to_target = steps + 1

    for t in range(1, steps + 1):
        loss, grad = problem.loss_and_grad(W, t)
        losses.append(loss)
        if loss <= target_loss and steps_to_target > steps:
            steps_to_target = t
        cur_lr = cosine_lr(lr, t, steps)
        m_buf = beta1 * m_buf + (1.0 - beta1) * grad
        v_buf = beta2 * v_buf + (1.0 - beta2) * (grad * grad)
        m_hat = m_buf / (1.0 - beta1 ** t)
        v_hat = v_buf / (1.0 - beta2 ** t)
        W = W * (1.0 - cur_lr * wd) - cur_lr * m_hat / (np.sqrt(v_hat) + eps)

    return RunResult(
        name="Dense AdamW",
        kappa=problem.kappa,
        final_loss=losses[-1],
        initial_loss=losses[0],
        loss_history=losses,
        mean_flip_rate=0.0,
        late_flip_rate=0.0,
        refresh_count=0,
        valid_t24_pct=0.0,
        min_eig_seen=float("nan"),
        steps_to_target=steps_to_target,
    )


def run_dense_adafreq_soap(
    problem: IllConditionedMatrixProblem,
    steps: int = 320,
    lr: float = 0.06,
    block_size: int = 16,
    wd: float = 1e-4,
    target_loss: float = 5e-3,
) -> RunResult:
    W = problem.W0.copy()
    soap = BlockedSOAPState(
        W.shape,
        block_size=block_size,
        tikhonov_eps=1e-6,
        drift_threshold=0.22,
        t_min_refresh=12,
        t_max_refresh=140,
        use_ds_variance_transport=True,
    )
    losses: list[float] = []
    steps_to_target = steps + 1

    for t in range(1, steps + 1):
        loss, grad = problem.loss_and_grad(W, t)
        losses.append(loss)
        if loss <= target_loss and steps_to_target > steps:
            steps_to_target = t
        cur_lr = cosine_lr(lr, t, steps)
        direction, _, _ = soap.step_direction(grad, t, adaptive_drift=True)
        W = W * (1.0 - cur_lr * wd) - cur_lr * direction

    return RunResult(
        name="Dense AdaFreq-SOAP",
        kappa=problem.kappa,
        final_loss=losses[-1],
        initial_loss=losses[0],
        loss_history=losses,
        mean_flip_rate=0.0,
        late_flip_rate=0.0,
        refresh_count=soap.refresh_count,
        valid_t24_pct=0.0,
        min_eig_seen=soap.min_eig_seen,
        steps_to_target=steps_to_target,
    )


def run_adamw_fwd24_srste(
    problem: IllConditionedMatrixProblem,
    steps: int = 320,
    lr: float = 0.06,
    sr_lambda: float = 2e-3,
    target_loss: float = 5e-3,
) -> RunResult:
    W = problem.W0.copy()
    m_buf = np.zeros_like(W)
    v_buf = np.zeros_like(W)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    losses: list[float] = []
    flip_rates: list[float] = []
    prev_mask: np.ndarray | None = None
    t24_valid_steps = 0
    steps_to_target = steps + 1

    for t in range(1, steps + 1):
        mask = row_24_mask(W)
        if is_valid_t24_mask(mask):
            t24_valid_steps += 1
        if prev_mask is not None:
            flip_rates.append(float(np.mean(mask != prev_mask)))
        else:
            flip_rates.append(0.0)
        prev_mask = mask

        W_eff = W * mask
        loss, grad = problem.loss_and_grad(W_eff, t)
        losses.append(loss)
        if loss <= target_loss and steps_to_target > steps:
            steps_to_target = t

        cur_lr = cosine_lr(lr, t, steps)
        eff_grad = grad + sr_lambda * (1.0 - mask) * W
        m_buf = beta1 * m_buf + (1.0 - beta1) * eff_grad
        v_buf = beta2 * v_buf + (1.0 - beta2) * (eff_grad * eff_grad)
        m_hat = m_buf / (1.0 - beta1 ** t)
        v_hat = v_buf / (1.0 - beta2 ** t)
        W = W - cur_lr * m_hat / (np.sqrt(v_hat) + eps)

    late_start = int(0.65 * steps)
    return RunResult(
        name="AdamW + Fwd-2:4 SR-STE",
        kappa=problem.kappa,
        final_loss=losses[-1],
        initial_loss=losses[0],
        loss_history=losses,
        mean_flip_rate=float(np.mean(flip_rates)),
        late_flip_rate=float(np.mean(flip_rates[late_start:])),
        refresh_count=0,
        valid_t24_pct=100.0 * t24_valid_steps / steps,
        min_eig_seen=float("nan"),
        steps_to_target=steps_to_target,
    )


def run_naive_soap_t24(
    problem: IllConditionedMatrixProblem,
    steps: int = 320,
    lr: float = 0.06,
    block_size: int = 16,
    fixed_refresh_period: int = 5,
    extra_flip_noise: float = 0.0,
    seed: int = 123,
    target_loss: float = 5e-3,
) -> RunResult:
    """Uncoordinated Naive SOAP + un-damped STE T24 (eigenbasis-mask thrashing)."""
    W = problem.W0.copy()
    soap = BlockedSOAPState(
        W.shape,
        block_size=block_size,
        tikhonov_eps=1e-6,
        drift_threshold=0.06,
        t_min_refresh=1,
        t_max_refresh=fixed_refresh_period,
        use_ds_variance_transport=False,
    )
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    flip_rates: list[float] = []
    prev_mask: np.ndarray | None = None
    t24_valid_steps = 0
    steps_to_target = steps + 1

    for t in range(1, steps + 1):
        score_w = W if extra_flip_noise == 0.0 else W + rng.normal(0.0, extra_flip_noise, size=W.shape)
        mask, _ = exact_t24_mask(score_w)
        if is_valid_t24_mask(mask):
            t24_valid_steps += 1
        if prev_mask is not None:
            flip_rates.append(float(np.mean(mask != prev_mask)))
        else:
            flip_rates.append(0.0)
        prev_mask = mask

        W_eff = W * mask
        loss, grad = problem.loss_and_grad(W_eff, t)
        losses.append(loss)
        if loss <= target_loss and steps_to_target > steps:
            steps_to_target = t

        cur_lr = cosine_lr(lr, t, steps)
        direction, _, _ = soap.step_direction(
            grad,
            t,
            adaptive_drift=False,
            fixed_refresh_period=fixed_refresh_period,
        )
        W = W - cur_lr * direction

    late_start = int(0.65 * steps)
    return RunResult(
        name="Naive SOAP + T24",
        kappa=problem.kappa,
        final_loss=losses[-1],
        initial_loss=losses[0],
        loss_history=losses,
        mean_flip_rate=float(np.mean(flip_rates)),
        late_flip_rate=float(np.mean(flip_rates[late_start:])),
        refresh_count=soap.refresh_count,
        valid_t24_pct=100.0 * t24_valid_steps / steps,
        min_eig_seen=soap.min_eig_seen,
        steps_to_target=steps_to_target,
    )


def run_supportlock_soap_t24(
    problem: IllConditionedMatrixProblem,
    steps: int = 320,
    lr: float = 0.06,
    block_size: int = 16,
    dense_warmup_frac: float = 0.25,
    hysteresis_tau: float = 0.08,
    sync_cooldown: int = 6,
    lock_frac: float = 0.35,
    sr_lambda: float = 2e-3,
    tikhonov_eps: float = 1e-6,
    target_loss: float = 5e-3,
) -> RunResult:
    """Novel Algorithm: SupportLock-SOAP-T24.

    1. Subspace-aware blocked SOAP with strict Tikhonov floor on masked coordinates
       and doubly-stochastic rotated second-moment transport.
    2. Eigenbasis-synchronized hysteresis T24 mask updates (suppresses mask flips
       during eigenbasis rotation cooldown + late-stage support lock).
    3. Dense-to-T24 (DD-T24) curriculum with synchronized refresh at transition.
    """
    W = problem.W0.copy()
    warmup_steps = int(round(steps * dense_warmup_frac))
    lock_step = int(round(steps * (1.0 - lock_frac)))

    soap = BlockedSOAPState(
        W.shape,
        block_size=block_size,
        tikhonov_eps=tikhonov_eps,
        drift_threshold=0.22,
        t_min_refresh=12,
        t_max_refresh=140,
        use_ds_variance_transport=True,
    )
    mask_ctrl = SynchronizedHysteresisT24(
        W.shape,
        ema_beta=0.85,
        hysteresis_tau=hysteresis_tau,
        sync_cooldown=sync_cooldown,
        lock_step=lock_step,
    )

    losses: list[float] = []
    sparse_steps = 0
    t24_valid_steps = 0
    steps_to_target = steps + 1

    for t in range(1, steps + 1):
        in_sparse_phase = t > warmup_steps
        just_entered_sparse = (t == warmup_steps + 1)

        if in_sparse_phase:
            mask, _ = mask_ctrl.update(W, step=t, force_init=just_entered_sparse)
            sparse_steps += 1
            if is_valid_t24_mask(mask):
                t24_valid_steps += 1
            W_eff = W * mask
        else:
            mask = np.ones_like(W)
            W_eff = W

        loss, grad = problem.loss_and_grad(W_eff, t)
        losses.append(loss)
        if loss <= target_loss and steps_to_target > steps:
            steps_to_target = t

        cur_lr = cosine_lr(lr, t, steps)

        if in_sparse_phase:
            if t >= lock_step:
                eff_grad = grad * mask
            else:
                eff_grad = grad * mask + 0.5 * grad * (1.0 - mask) + sr_lambda * (1.0 - mask) * W
        else:
            eff_grad = grad

        direction, did_refresh, _ = soap.step_direction(
            eff_grad,
            t,
            adaptive_drift=True,
            force_refresh=just_entered_sparse,
        )
        if did_refresh and in_sparse_phase:
            mask_ctrl.notify_eigenbasis_refresh()

        if in_sparse_phase and t >= lock_step:
            W = W - cur_lr * (direction * mask)
        else:
            W = W - cur_lr * direction

    flip_rates = mask_ctrl.step_flip_rates
    late_flips = flip_rates[int(0.65 * len(flip_rates)) :] if flip_rates else [0.0]
    valid_pct = 100.0 * t24_valid_steps / max(sparse_steps, 1)

    label = "SupportLock-SOAP-T24 (DD)" if dense_warmup_frac > 0 else "SupportLock-SOAP-T24 (Pure)"
    return RunResult(
        name=label,
        kappa=problem.kappa,
        final_loss=losses[-1],
        initial_loss=losses[0],
        loss_history=losses,
        mean_flip_rate=float(np.mean(flip_rates)) if flip_rates else 0.0,
        late_flip_rate=float(np.mean(late_flips)) if late_flips else 0.0,
        refresh_count=soap.refresh_count,
        valid_t24_pct=valid_pct,
        min_eig_seen=soap.min_eig_seen,
        steps_to_target=steps_to_target,
    )


def diagnose_unregularized_kronecker_singularity(
    block_size: int = 16,
    seed: int = 7,
) -> dict[str, dict[str, float]]:
    """Adversarial test: unregularized Kronecker factors on 2:4-masked rank-deficient gradients."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((block_size, 4))
    v = rng.standard_normal((4, block_size))
    g_raw = u @ v
    mask, _ = exact_t24_mask(g_raw)
    g_masked = g_raw * mask
    g_masked[:4, :] = 0.0
    L_raw = g_masked @ g_masked.T
    L_sym = 0.5 * (L_raw + L_raw.T)

    results: dict[str, dict[str, float]] = {}
    for label, eps in [("eps_0", 0.0), ("eps_1e-12", 1e-12), ("eps_1e-6", 1e-6), ("eps_1e-4", 1e-4)]:
        L_reg = L_sym + eps * np.eye(block_size, dtype=np.float64)
        eigs = np.linalg.eigvalsh(L_reg)
        lam_min = float(eigs[0])
        lam_max = float(eigs[-1])
        if lam_min <= 0.0:
            cond = float("inf")
            inv_sqrt_finite = 0.0
        else:
            cond = lam_max / lam_min
            inv_sqrt_finite = 1.0 if np.all(np.isfinite(eigs ** -0.5)) else 0.0
        results[label] = {
            "eps": eps,
            "lam_min": lam_min,
            "lam_max": lam_max,
            "cond": cond,
            "inv_sqrt_finite": inv_sqrt_finite,
        }
    return results
