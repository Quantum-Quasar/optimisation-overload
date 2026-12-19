"""SOAP (Shampoo-Eigenbasis Adam with Amortized QR/Power-Iteration Preconditioner).

Implements:
  1. AdamW (coordinate-wise diagonal preconditioner)
  2. Naive Per-Step Shampoo (full O(m^3 + n^3) eigh every step + Adam grafting)
  3. SOAP (Shampoo-Eigenbasis Adam with periodic QR-subspace eigenbasis refresh every T steps)

Benchmarks on:
  - Rotated ill-conditioned matrix quadratic tasks (m=64, n=64 and m=128, n=128)
  - Correlated/rotated 2-layer MLP tasks (m=64, n=64 and m=128, n=128)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Linear Algebra & Algebraic Verification Primitives
# ---------------------------------------------------------------------------

def random_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a deterministic Haar-like random orthogonal matrix via QR."""
    A = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    return Q * signs


def qr_subspace_refresh(
    A: np.ndarray,
    Q: np.ndarray,
    exp_avg_sq: Optional[np.ndarray] = None,
    axis: int = 0,
    n_iter: int = 1,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """One or more steps of simultaneous QR subspace iteration (SOAP refresh).

    Replaces full O(d^3) symmetric tridiagonalization (`eigh`) with Z = A @ Q,
    column-norm ordering, and QR orthogonalization. When `exp_avg_sq` is given,
    permutes its corresponding axis to keep Adam's eigenbasis second moments
    aligned with the sorted eigenvectors.
    """
    Q_cur = Q
    v_cur = exp_avg_sq
    for _ in range(n_iter):
        Z = A @ Q_cur
        col_norms = np.linalg.norm(Z, axis=0)
        order = np.argsort(col_norms)[::-1]
        Z_sorted = Z[:, order]
        if v_cur is not None:
            v_cur = np.take(v_cur, order, axis=axis)
        Q_new, R = np.linalg.qr(Z_sorted)
        signs = np.sign(np.diag(R))
        signs[signs == 0.0] = 1.0
        Q_cur = Q_new * signs
    return Q_cur, v_cur


def check_orthogonality_error(Q: np.ndarray) -> float:
    """Return max absolute entry of Q^T Q - I."""
    eye = np.eye(Q.shape[1], dtype=Q.dtype)
    return float(np.max(np.abs(Q.T @ Q - eye)))


def check_frobenius_invariance(
    Q_L: np.ndarray, Q_R: np.ndarray, G: np.ndarray
) -> float:
    """Return absolute difference | ||Q_L^T G Q_R||_F - ||G||_F |."""
    orig = float(np.linalg.norm(G, "fro"))
    rot = float(np.linalg.norm(Q_L.T @ G @ Q_R, "fro"))
    return abs(rot - orig)


def check_kronecker_precond_equivalence(
    Q_L: np.ndarray,
    Q_R: np.ndarray,
    d_L: np.ndarray,
    d_R: np.ndarray,
    G: np.ndarray,
) -> float:
    """Verify Q_L (diag(d_L) (Q_L^T G Q_R) diag(d_R)) Q_R^T == (Q_L diag(d_L) Q_L^T) G (Q_R diag(d_R) Q_R^T)."""
    G_rot = Q_L.T @ G @ Q_R
    scaled_rot = (d_L[:, None] * G_rot) * d_R[None, :]
    lhs = Q_L @ scaled_rot @ Q_R.T

    P_L = (Q_L * d_L[None, :]) @ Q_L.T
    P_R = (Q_R * d_R[None, :]) @ Q_R.T
    rhs = P_L @ G @ P_R
    return float(np.max(np.abs(lhs - rhs)))


def verify_qr_power_iteration_convergence(
    d: int = 32, n_iters: int = 40, seed: int = 7
) -> Dict[str, float]:
    """Verify QR subspace iteration converges to the exact eigenvalues/eigenspace of eigh."""
    rng = np.random.default_rng(seed)
    U = random_orthogonal(d, rng)
    eigvals_true = np.geomspace(100.0, 1.0, d)
    A = (U * eigvals_true[None, :]) @ U.T
    A = 0.5 * (A + A.T)

    Q = random_orthogonal(d, rng)
    Q_conv, _ = qr_subspace_refresh(A, Q, n_iter=n_iters)

    M = Q_conv.T @ A @ Q_conv
    rayleigh = np.diag(M)
    off_diag = M - np.diag(rayleigh)
    eigval_rel_err = float(
        np.max(np.abs(rayleigh - eigvals_true) / np.maximum(eigvals_true, 1e-12))
    )
    off_diag_ratio = float(
        np.linalg.norm(off_diag, "fro") / np.linalg.norm(M, "fro")
    )
    ortho_err = check_orthogonality_error(Q_conv)
    return {
        "eigval_rel_err": eigval_rel_err,
        "off_diag_ratio": off_diag_ratio,
        "ortho_err": ortho_err,
    }


# ---------------------------------------------------------------------------
# Optimizers: AdamW, Naive Per-Step Shampoo, SOAP
# ---------------------------------------------------------------------------

class AdamWMatrixOptimizer:
    """Standard decoupled AdamW for a list of 2D weight matrices."""

    def __init__(
        self,
        shapes: List[Tuple[int, int]],
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.v = [np.zeros(s, dtype=np.float64) for s in shapes]

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for i, (W, G) in enumerate(zip(params, grads)):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * G
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (G * G)
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            update = m_hat / (np.sqrt(v_hat) + self.eps)
            if self.weight_decay > 0.0:
                W *= 1.0 - self.lr * self.weight_decay
            W -= self.lr * update


class PerStepShampooOptimizer:
    """Naive Per-Step Shampoo computing full O(m^3 + n^3) eigh on L and R every step
    with canonical Adam step-norm grafting (Anil et al., 2020)."""

    def __init__(
        self,
        shapes: List[Tuple[int, int]],
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.95,
        adam_beta2: float = 0.999,
        eps: float = 1e-8,
        damping: float = 1e-6,
        weight_decay: float = 0.0,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.adam_beta2 = adam_beta2
        self.eps = eps
        self.damping = damping
        self.weight_decay = weight_decay
        self.t = 0
        self.eigh_calls = 0
        self.m = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.v_graft = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.L = [damping * np.eye(s[0], dtype=np.float64) for s in shapes]
        self.R = [damping * np.eye(s[1], dtype=np.float64) for s in shapes]

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2_g = 1.0 - self.adam_beta2 ** self.t
        for i, (W, G) in enumerate(zip(params, grads)):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * G
            self.v_graft[i] = self.adam_beta2 * self.v_graft[i] + (1.0 - self.adam_beta2) * (G * G)
            self.L[i] = self.beta2 * self.L[i] + (1.0 - self.beta2) * (G @ G.T)
            self.R[i] = self.beta2 * self.R[i] + (1.0 - self.beta2) * (G.T @ G)

            # Full O(m^3 + n^3) eigendecomposition at EVERY step
            evals_L, evecs_L = np.linalg.eigh(self.L[i])
            evals_R, evecs_R = np.linalg.eigh(self.R[i])
            self.eigh_calls += 2

            inv_q_L = np.maximum(evals_L, self.damping) ** (-0.25)
            inv_q_R = np.maximum(evals_R, self.damping) ** (-0.25)

            m_hat = self.m[i] / bc1
            proj = evecs_L.T @ m_hat @ evecs_R
            scaled = (inv_q_L[:, None] * proj) * inv_q_R[None, :]
            shampoo_dir = evecs_L @ scaled @ evecs_R.T

            # Adam grafting: match Frobenius step norm to Adam while keeping Shampoo direction
            adam_step = m_hat / (np.sqrt(self.v_graft[i] / bc2_g) + self.eps)
            s_norm = float(np.linalg.norm(shampoo_dir, "fro"))
            a_norm = float(np.linalg.norm(adam_step, "fro"))
            update = shampoo_dir * (a_norm / (s_norm + 1e-12))

            if self.weight_decay > 0.0:
                W *= 1.0 - self.lr * self.weight_decay
            W -= self.lr * update


class SOAPOptimizer:
    """SOAP: Shampoo-Eigenbasis Adam with Amortized QR Subspace-Iteration Refresh.

    - Maintains Kronecker second-moment statistics L_t, R_t.
    - Initializes eigenbases Q_L, Q_R once at step 1 via eigh, then refreshes
      every `precondition_frequency` (T) steps using QR subspace iteration
      (zero eigh calls after init!).
    - Maintains momentum m_rot and second moment v in the eigenbasis (rotating
      m_rot exactly across refreshes via Q_new^T Q_old), eliminating redundant
      per-step momentum projection matmuls.
    """

    def __init__(
        self,
        shapes: List[Tuple[int, int]],
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.95,
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        damping: float = 1e-6,
        precondition_frequency: int = 10,
        qr_iters: int = 1,
        weight_decay: float = 0.0,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.shampoo_beta = shampoo_beta
        self.eps = eps
        self.damping = damping
        self.precondition_frequency = precondition_frequency
        self.qr_iters = qr_iters
        self.weight_decay = weight_decay
        self.t = 0
        self.eigh_calls = 0
        self.qr_refreshes = 0

        self.m_rot = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.v = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.L = [damping * np.eye(s[0], dtype=np.float64) for s in shapes]
        self.R = [damping * np.eye(s[1], dtype=np.float64) for s in shapes]
        self.Q_L = [np.eye(s[0], dtype=np.float64) for s in shapes]
        self.Q_R = [np.eye(s[1], dtype=np.float64) for s in shapes]

    def _init_eigenbasis(self, idx: int) -> None:
        evals_L, evecs_L = np.linalg.eigh(self.L[idx])
        evals_R, evecs_R = np.linalg.eigh(self.R[idx])
        self.eigh_calls += 2
        self.Q_L[idx] = evecs_L[:, np.argsort(evals_L)[::-1]]
        self.Q_R[idx] = evecs_R[:, np.argsort(evals_R)[::-1]]

    def _refresh_eigenbasis_qr(self, idx: int) -> None:
        Q_L_old = self.Q_L[idx]
        Q_R_old = self.Q_R[idx]
        Q_L_new, v_new = qr_subspace_refresh(
            self.L[idx], Q_L_old, self.v[idx], axis=0, n_iter=self.qr_iters
        )
        Q_R_new, v_new = qr_subspace_refresh(
            self.R[idx], Q_R_old, v_new, axis=1, n_iter=self.qr_iters
        )
        # Exact basis transfer for linear first moment m_rot
        T_L = Q_L_new.T @ Q_L_old
        T_R = Q_R_new.T @ Q_R_old
        self.m_rot[idx] = T_L @ self.m_rot[idx] @ T_R.T
        self.Q_L[idx] = Q_L_new
        self.Q_R[idx] = Q_R_new
        self.v[idx] = v_new
        self.qr_refreshes += 2

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t

        for i, (W, G) in enumerate(zip(params, grads)):
            self.L[i] = self.shampoo_beta * self.L[i] + (1.0 - self.shampoo_beta) * (G @ G.T)
            self.R[i] = self.shampoo_beta * self.R[i] + (1.0 - self.shampoo_beta) * (G.T @ G)

            if self.t == 1:
                self._init_eigenbasis(i)
            elif self.t % self.precondition_frequency == 0:
                self._refresh_eigenbasis_qr(i)

            Q_L = self.Q_L[i]
            Q_R = self.Q_R[i]

            # Project gradient into Shampoo eigenbasis
            G_rot = Q_L.T @ G @ Q_R
            self.m_rot[i] = self.beta1 * self.m_rot[i] + (1.0 - self.beta1) * G_rot
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (G_rot * G_rot)

            m_hat = self.m_rot[i] / bc1
            v_hat = self.v[i] / bc2
            update_rot = m_hat / (np.sqrt(v_hat) + self.eps)

            # Project back to parameter space
            update = Q_L @ update_rot @ Q_R.T
            if self.weight_decay > 0.0:
                W *= 1.0 - self.lr * self.weight_decay
            W -= self.lr * update


# ---------------------------------------------------------------------------
# Benchmark Tasks
# ---------------------------------------------------------------------------

@dataclass
class RunMetrics:
    name: str
    final_loss: float
    initial_loss: float
    rel_loss: float
    iters_to_target: Optional[int]
    wall_time_s: float
    eigh_calls: int
    qr_refreshes: int
    max_ortho_err: float


def run_rotated_quadratic_benchmark(
    m: int = 64,
    n: int = 64,
    steps: int = 200,
    cond_factor: float = 200.0,
    target_rel_loss: float = 1e-3,
    precondition_frequency: int = 10,
    seed: int = 42,
) -> Dict[str, RunMetrics]:
    """Benchmark AdamW, Per-Step Shampoo, and SOAP on a rotated ill-conditioned quadratic:
        f(W) = 0.5 * || A^{1/2} (W - W*) B^{1/2} ||_F^2,
        grad = A (W - W*) B,
    where A = U_L Lambda_L U_L^T, B = U_R Lambda_R U_R^T (kappa = cond_factor^2).
    """
    rng = np.random.default_rng(seed)
    U_L = random_orthogonal(m, rng)
    U_R = random_orthogonal(n, rng)
    lam_L = np.geomspace(1.0, cond_factor, m)
    lam_R = np.geomspace(1.0, cond_factor, n)
    A = (U_L * lam_L[None, :]) @ U_L.T
    B = (U_R * lam_R[None, :]) @ U_R.T

    W_star = rng.standard_normal((m, n)) / np.sqrt(m)
    W_init = rng.standard_normal((m, n)) / np.sqrt(m)

    def loss_and_grad(W: np.ndarray) -> Tuple[float, np.ndarray]:
        diff = W - W_star
        G = A @ diff @ B
        loss = 0.5 * float(np.sum(diff * G))
        return loss, G

    init_loss, _ = loss_and_grad(W_init)
    target_loss = init_loss * target_rel_loss

    configs = [
        ("AdamW", AdamWMatrixOptimizer([(m, n)], lr=0.025, beta1=0.9, beta2=0.999)),
        ("Shampoo-PerStep", PerStepShampooOptimizer([(m, n)], lr=0.04, beta1=0.9, beta2=0.95)),
        (
            f"SOAP-T{precondition_frequency}",
            SOAPOptimizer(
                [(m, n)],
                lr=0.04,
                beta1=0.9,
                beta2=0.95,
                shampoo_beta=0.95,
                precondition_frequency=precondition_frequency,
                qr_iters=1,
            ),
        ),
    ]

    results: Dict[str, RunMetrics] = {}
    for name, opt in configs:
        W = W_init.copy()
        iters_to_target: Optional[int] = None
        t0 = time.perf_counter()
        cur_loss = init_loss
        for step_idx in range(1, steps + 1):
            cur_loss, G = loss_and_grad(W)
            if iters_to_target is None and cur_loss <= target_loss:
                iters_to_target = step_idx
            opt.step([W], [G])
        cur_loss, _ = loss_and_grad(W)
        if iters_to_target is None and cur_loss <= target_loss:
            iters_to_target = steps
        elapsed = time.perf_counter() - t0

        max_ortho_err = 0.0
        if isinstance(opt, SOAPOptimizer):
            max_ortho_err = max(
                check_orthogonality_error(opt.Q_L[0]),
                check_orthogonality_error(opt.Q_R[0]),
            )

        results[name] = RunMetrics(
            name=name,
            final_loss=cur_loss,
            initial_loss=init_loss,
            rel_loss=cur_loss / max(init_loss, 1e-12),
            iters_to_target=iters_to_target,
            wall_time_s=elapsed,
            eigh_calls=getattr(opt, "eigh_calls", 0),
            qr_refreshes=getattr(opt, "qr_refreshes", 0),
            max_ortho_err=max_ortho_err,
        )
    return results


def run_rotated_mlp_benchmark(
    d: int = 64,
    batch_size: int = 128,
    steps: int = 160,
    cond_input: float = 200.0,
    target_rel_loss: float = 5e-3,
    precondition_frequency: int = 10,
    seed: int = 123,
) -> Dict[str, RunMetrics]:
    """Benchmark AdamW, Per-Step Shampoo, and SOAP on a 2-layer tanh MLP
    with rotated ill-conditioned inputs X = Z Sigma^{1/2}.
    """
    rng = np.random.default_rng(seed)
    U_x = random_orthogonal(d, rng)
    eigs_x = np.geomspace(1.0 / np.sqrt(cond_input), np.sqrt(cond_input), d)
    Sigma_sqrt = (U_x * eigs_x[None, :]) @ U_x.T
    X = rng.standard_normal((batch_size, d)) @ Sigma_sqrt / np.sqrt(d)

    W1_star = rng.standard_normal((d, d)) / np.sqrt(d)
    W2_star = rng.standard_normal((d, d)) / np.sqrt(d)
    Y_target = np.tanh(X @ W1_star) @ W2_star

    W1_init = rng.standard_normal((d, d)) / np.sqrt(d)
    W2_init = rng.standard_normal((d, d)) / np.sqrt(d)

    scale = 1.0 / (batch_size * d)

    def loss_and_grads(W1: np.ndarray, W2: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        Z1 = X @ W1
        H = np.tanh(Z1)
        Y_hat = H @ W2
        diff = Y_hat - Y_target
        loss = 0.5 * scale * float(np.sum(diff * diff))
        dY = scale * diff
        gW2 = H.T @ dY
        dH = dY @ W2.T
        dZ1 = dH * (1.0 - H * H)
        gW1 = X.T @ dZ1
        return loss, gW1, gW2

    init_loss, _, _ = loss_and_grads(W1_init, W2_init)
    target_loss = init_loss * target_rel_loss
    shapes = [(d, d), (d, d)]

    configs = [
        ("AdamW", AdamWMatrixOptimizer(shapes, lr=0.015, beta1=0.9, beta2=0.999)),
        ("Shampoo-PerStep", PerStepShampooOptimizer(shapes, lr=0.02, beta1=0.9, beta2=0.95)),
        (
            f"SOAP-T{precondition_frequency}",
            SOAPOptimizer(
                shapes,
                lr=0.02,
                beta1=0.9,
                beta2=0.95,
                shampoo_beta=0.95,
                precondition_frequency=precondition_frequency,
                qr_iters=1,
            ),
        ),
    ]

    results: Dict[str, RunMetrics] = {}
    for name, opt in configs:
        W1 = W1_init.copy()
        W2 = W2_init.copy()
        iters_to_target: Optional[int] = None
        t0 = time.perf_counter()
        cur_loss = init_loss
        for step_idx in range(1, steps + 1):
            cur_loss, gW1, gW2 = loss_and_grads(W1, W2)
            if iters_to_target is None and cur_loss <= target_loss:
                iters_to_target = step_idx
            opt.step([W1, W2], [gW1, gW2])
        cur_loss, _, _ = loss_and_grads(W1, W2)
        if iters_to_target is None and cur_loss <= target_loss:
            iters_to_target = steps
        elapsed = time.perf_counter() - t0

        max_ortho_err = 0.0
        if isinstance(opt, SOAPOptimizer):
            max_ortho_err = max(
                max(check_orthogonality_error(q) for q in opt.Q_L),
                max(check_orthogonality_error(q) for q in opt.Q_R),
            )

        results[name] = RunMetrics(
            name=name,
            final_loss=cur_loss,
            initial_loss=init_loss,
            rel_loss=cur_loss / max(init_loss, 1e-12),
            iters_to_target=iters_to_target,
            wall_time_s=elapsed,
            eigh_calls=getattr(opt, "eigh_calls", 0),
            qr_refreshes=getattr(opt, "qr_refreshes", 0),
            max_ortho_err=max_ortho_err,
        )
    return results


def _print_table(title: str, results: Dict[str, RunMetrics]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Optimizer':<18} {'FinalLoss':>11} {'RelLoss':>10} {'Iters':>7} "
        f"{'Time(s)':>9} {'eigh':>6} {'QR':>5} {'OrthoErr':>10}"
    )
    for m in results.values():
        it_str = str(m.iters_to_target) if m.iters_to_target is not None else "N/A"
        print(
            f"{m.name:<18} {m.final_loss:>11.4e} {m.rel_loss:>10.4e} {it_str:>7} "
            f"{m.wall_time_s:>9.4f} {m.eigh_calls:>6d} {m.qr_refreshes:>5d} {m.max_ortho_err:>10.2e}"
        )


def main() -> None:
    rng = np.random.default_rng(0)
    Q_L = random_orthogonal(64, rng)
    Q_R = random_orthogonal(64, rng)
    G = rng.standard_normal((64, 64))
    d_L = rng.uniform(0.1, 2.0, 64)
    d_R = rng.uniform(0.1, 2.0, 64)

    frob_err = check_frobenius_invariance(Q_L, Q_R, G)
    kron_err = check_kronecker_precond_equivalence(Q_L, Q_R, d_L, d_R, G)
    qr_stats = verify_qr_power_iteration_convergence(d=32, n_iters=40, seed=7)

    print("=== Algebraic & QR Subspace Checks ===")
    print(f"Frobenius invariance error : {frob_err:.3e}")
    print(f"Kronecker precond equiv err: {kron_err:.3e}")
    print(
        f"QR subspace convergence    : eigval_rel_err={qr_stats['eigval_rel_err']:.3e}, "
        f"off_diag={qr_stats['off_diag_ratio']:.3e}, ortho_err={qr_stats['ortho_err']:.3e}"
    )

    q64 = run_rotated_quadratic_benchmark(m=64, n=64, steps=200, precondition_frequency=10)
    _print_table("Rotated Ill-Conditioned Quadratic (m=64, n=64, kappa=4e4)", q64)

    q128 = run_rotated_quadratic_benchmark(m=128, n=128, steps=160, precondition_frequency=10)
    _print_table("Rotated Ill-Conditioned Quadratic (m=128, n=128, kappa=4e4)", q128)

    mlp64 = run_rotated_mlp_benchmark(d=64, batch_size=128, steps=160, precondition_frequency=10)
    _print_table("Rotated 2-Layer MLP (d=64, kappa_X=200)", mlp64)

    mlp128 = run_rotated_mlp_benchmark(d=128, batch_size=128, steps=120, precondition_frequency=10)
    _print_table("Rotated 2-Layer MLP (d=128, kappa_X=200)", mlp128)


if __name__ == "__main__":
    main()
