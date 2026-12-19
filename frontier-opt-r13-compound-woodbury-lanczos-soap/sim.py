"""Compounded GaLore + Block-Lanczos + Woodbury Super-Optimizer Simulator (Round 13, Agent 5).

Fuses three orthogonal linear-algebra & second-order optimization breakthroughs:
  1. GaLore Low-Rank Gradient Projection (R = P^T G in R^{r x n}, P^T P = I_r)
  2. Block-Lanczos / Krylov Top-r Subspace & Curvature Sketch (O(q m n r) vs O(m n min(m,n)) full SVD)
  3. Woodbury Low-Rank Inverse-Hessian Preconditioner (O(r^3 + r^2 n) vs O(n^3) dense inversion)

Benchmarks on an ill-conditioned correlated matrix optimization problem (m=128, n=128, r=16):
  (a) Full-Rank AdamW
  (b) Naive Dense Second-Order (Kronecker Shampoo/Newton with dense O(m^3 + n^3) eigendecomposition)
  (c) GaLore-Adam (Full SVD subspace refresh)
  (d) Compounded Lanczos-GaLore-Woodbury Super-Optimizer
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class OptimizerBenchResult:
    """Benchmark metrics for one optimizer on the correlated matrix optimization task."""

    name: str
    final_loss: float
    initial_loss: float
    loss_ratio: float
    opt_total_ms: float
    opt_ms_per_step: float
    state_floats: int
    memory_compression_vs_adamw: float
    steps: int


# ============================================================================
# Core Algorithmic Primitives
# ============================================================================

def woodbury_inverse_matrix(lam: float, U: np.ndarray) -> np.ndarray:
    """Compute exact (lam * I_n + U^T U)^{-1} via Woodbury identity in O(r^3 + r^2 n).

    Here U has shape (r, n), lam > 0.
    (lam I_n + U^T U)^{-1} = (1/lam) I_n - (1/lam^2) U^T (I_r + (1/lam) U U^T)^{-1} U
    """
    if lam <= 0.0:
        raise ValueError("Damping parameter lam must be strictly positive to avoid singularity")
    r, n = U.shape
    inv_lam = 1.0 / lam
    K = np.eye(r, dtype=np.float64) + inv_lam * (U @ U.T)
    K_inv_U = np.linalg.solve(K, U)
    return inv_lam * np.eye(n, dtype=np.float64) - (inv_lam * inv_lam) * (U.T @ K_inv_U)


def woodbury_apply_right(X: np.ndarray, lam: float, U: np.ndarray, K_inv: np.ndarray | None = None) -> np.ndarray:
    """Apply X @ (lam * I_n + U^T U)^{-1} WITHOUT forming any n x n matrix!

    Cost: O(r^2 n + r^3) for X in R^{r x n}, U in R^{r x n}.
    """
    r, _ = U.shape
    inv_lam = 1.0 / lam
    XU_T = X @ U.T  # (r, r)
    if K_inv is None:
        K = np.eye(r, dtype=np.float64) + inv_lam * (U @ U.T)
        Z = np.linalg.solve(K, XU_T.T).T
    else:
        Z = XU_T @ K_inv
    return inv_lam * X - (inv_lam * inv_lam) * (Z @ U)


def block_lanczos_top_r(G: np.ndarray, r: int, n_steps: int = 2, seed: int = 0) -> np.ndarray:
    """Block-Lanczos / Krylov subspace iteration for top-r left singular subspace P in R^{m x r}.

    Complexity: O(n_steps * m * n * r) instead of O(m * n * min(m, n)) full SVD.
    Returns orthonormal P (P^T P = I_r).
    """
    _, n = G.shape
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((n, r))
    Q, _ = np.linalg.qr(G @ omega, mode="reduced")
    blocks = [Q]
    for _ in range(n_steps - 1):
        Y = G @ (G.T @ Q)
        for B in blocks:
            Y = Y - B @ (B.T @ Y)
        Q, _ = np.linalg.qr(Y, mode="reduced")
        blocks.append(Q)

    Q_all = np.hstack(blocks) if len(blocks) > 1 else blocks[0]
    if len(blocks) > 1:
        Q_all, _ = np.linalg.qr(Q_all, mode="reduced")
    B_small = Q_all.T @ G
    Ub, _, _ = np.linalg.svd(B_small, full_matrices=False)
    return Q_all @ Ub[:, :r]


def block_lanczos_spd_factor(H: np.ndarray, r: int, lam: float, n_steps: int = 2, seed: int = 0) -> np.ndarray:
    """Extract low-rank curvature factor U in R^{r x n} of (H - lam I_n)_+ via Block-Lanczos.

    Uses only O(n_steps * r * n^2) matvecs (zero dense n x n eigendecomposition) so
    H_approx = lam I_n + U^T U matches the dominant rotated curvature of H.
    """
    n = H.shape[0]
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(H @ rng.standard_normal((n, r)), mode="reduced")
    blocks = [Q]
    for _ in range(n_steps - 1):
        Y = H @ Q
        for B in blocks:
            Y = Y - B @ (B.T @ Y)
        Q, _ = np.linalg.qr(Y, mode="reduced")
        blocks.append(Q)
    Q_all = np.hstack(blocks) if len(blocks) > 1 else blocks[0]
    if len(blocks) > 1:
        Q_all, _ = np.linalg.qr(Q_all, mode="reduced")
    T_small = Q_all.T @ (H @ Q_all)
    T_small = 0.5 * (T_small + T_small.T)
    eigs, vecs = np.linalg.eigh(T_small)
    top_idx = np.argsort(eigs)[::-1][:r]
    top_eigs = np.maximum(eigs[top_idx] - lam, 0.0)
    V_top = Q_all @ vecs[:, top_idx]  # (n, r)
    return (np.sqrt(top_eigs)[:, None]) * V_top.T  # (r, n)


def galore_project_and_back(G: np.ndarray, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project G -> R = P^T G and lift back P R."""
    R = P.T @ G
    return R, P @ R


# ============================================================================
# Correlated Ill-Conditioned Matrix Optimization Problem
# ============================================================================

def make_correlated_problem(
    m: int = 128,
    n: int = 128,
    cond_l: float = 400.0,
    cond_r: float = 400.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create ill-conditioned correlated quadratic problem f(W) = 0.5 * tr((W - W*)^T H_L (W - W*) H_R).

    Gradient is G(W) = H_L (W - W*) H_R, where H_L and H_R are rotated SPD matrices with
    strong off-diagonal correlation and heavy top-r spectral decay (typical of LLM attention/MLP layers).
    """
    rng = np.random.default_rng(seed)
    QL, _ = np.linalg.qr(rng.standard_normal((m, m)))
    QR, _ = np.linalg.qr(rng.standard_normal((n, n)))

    # Dominant correlated low-rank curvature + ill-conditioned bulk tail
    eig_l = np.concatenate([np.geomspace(1.0, 0.08, 16), np.geomspace(0.05, 1.0 / cond_l, m - 16)])
    eig_r = np.concatenate([np.geomspace(1.0, 0.08, 16), np.geomspace(0.05, 1.0 / cond_r, n - 16)])
    H_L = (QL * eig_l) @ QL.T
    H_R = (QR * eig_r) @ QR.T

    W_star = rng.standard_normal((m, n)) / np.sqrt(m)
    W0 = np.zeros((m, n), dtype=np.float64)
    return H_L, H_R, W_star, W0


def eval_loss_and_grad(
    W: np.ndarray, H_L: np.ndarray, H_R: np.ndarray, W_star: np.ndarray
) -> Tuple[float, np.ndarray]:
    D = W - W_star
    G = H_L @ D @ H_R
    loss = 0.5 * float(np.sum(D * G))
    return loss, G


# ============================================================================
# Four Optimizers to Benchmark (timing optimizer step overhead cleanly)
# ============================================================================

def run_adamw(
    H_L: np.ndarray,
    H_R: np.ndarray,
    W_star: np.ndarray,
    W0: np.ndarray,
    steps: int = 80,
    lr: float = 0.015,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> OptimizerBenchResult:
    """(a) Full-Rank AdamW baseline (state = 2 * m * n floats)."""
    m, n = W0.shape
    W = W0.copy()
    M = np.zeros_like(W)
    V = np.zeros_like(W)
    init_loss, _ = eval_loss_and_grad(W, H_L, H_R, W_star)

    opt_sec = 0.0
    for t in range(1, steps + 1):
        _, G = eval_loss_and_grad(W, H_L, H_R, W_star)
        t0 = time.perf_counter()
        M = beta1 * M + (1.0 - beta1) * G
        V = beta2 * V + (1.0 - beta2) * (G * G)
        m_hat = M / (1.0 - beta1**t)
        v_hat = V / (1.0 - beta2**t)
        W -= lr * m_hat / (np.sqrt(v_hat) + eps)
        opt_sec += time.perf_counter() - t0

    opt_total_ms = opt_sec * 1000.0
    final_loss, _ = eval_loss_and_grad(W, H_L, H_R, W_star)
    state_floats = 2 * m * n
    return OptimizerBenchResult(
        name="Full-Rank AdamW",
        final_loss=final_loss,
        initial_loss=init_loss,
        loss_ratio=final_loss / init_loss,
        opt_total_ms=opt_total_ms,
        opt_ms_per_step=opt_total_ms / steps,
        state_floats=state_floats,
        memory_compression_vs_adamw=1.0,
        steps=steps,
    )


def run_dense_second_order(
    H_L: np.ndarray,
    H_R: np.ndarray,
    W_star: np.ndarray,
    W0: np.ndarray,
    steps: int = 80,
    lr: float = 0.7,
    damping: float = 1e-3,
) -> OptimizerBenchResult:
    """(b) Naive Dense Second-Order (Kronecker Newton/Shampoo with dense O(m^3 + n^3) eigendecomp)."""
    m, n = W0.shape
    W = W0.copy()
    L_est = damping * np.eye(m, dtype=np.float64)
    R_est = damping * np.eye(n, dtype=np.float64)
    init_loss, _ = eval_loss_and_grad(W, H_L, H_R, W_star)

    opt_sec = 0.0
    for _ in range(steps):
        _, G = eval_loss_and_grad(W, H_L, H_R, W_star)
        t0 = time.perf_counter()
        L_est = 0.5 * L_est + 0.5 * H_L
        R_est = 0.5 * R_est + 0.5 * H_R
        # Naive dense O(m^3 + n^3) SPD eigendecomposition & inverse every step
        el, ql = np.linalg.eigh(L_est + damping * np.eye(m))
        er, qr = np.linalg.eigh(R_est + damping * np.eye(n))
        L_inv = (ql * (1.0 / el)) @ ql.T
        R_inv = (qr * (1.0 / er)) @ qr.T
        W -= lr * (L_inv @ G @ R_inv)
        opt_sec += time.perf_counter() - t0

    opt_total_ms = opt_sec * 1000.0
    final_loss, _ = eval_loss_and_grad(W, H_L, H_R, W_star)
    state_floats = m * n + m * m + n * n
    adamw_floats = 2 * m * n
    return OptimizerBenchResult(
        name="Naive Dense 2nd-Order",
        final_loss=final_loss,
        initial_loss=init_loss,
        loss_ratio=final_loss / init_loss,
        opt_total_ms=opt_total_ms,
        opt_ms_per_step=opt_total_ms / steps,
        state_floats=state_floats,
        memory_compression_vs_adamw=adamw_floats / state_floats,
        steps=steps,
    )


def run_galore_adam_svd(
    H_L: np.ndarray,
    H_R: np.ndarray,
    W_star: np.ndarray,
    W0: np.ndarray,
    r: int = 16,
    steps: int = 80,
    refresh_every: int = 10,
    lr: float = 0.025,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> OptimizerBenchResult:
    """(c) GaLore-Adam with Full SVD subspace refresh (state = m*r + 2*r*n floats)."""
    m, n = W0.shape
    W = W0.copy()
    P = np.zeros((m, r), dtype=np.float64)
    M_sub = np.zeros((r, n), dtype=np.float64)
    V_sub = np.zeros((r, n), dtype=np.float64)
    init_loss, _ = eval_loss_and_grad(W, H_L, H_R, W_star)

    opt_sec = 0.0
    for t in range(1, steps + 1):
        _, G = eval_loss_and_grad(W, H_L, H_R, W_star)
        t0 = time.perf_counter()
        if t == 1 or (t - 1) % refresh_every == 0:
            U_svd, _, _ = np.linalg.svd(G, full_matrices=False)
            P = U_svd[:, :r]
            M_sub.fill(0.0)
            V_sub.fill(0.0)
        R = P.T @ G
        M_sub = beta1 * M_sub + (1.0 - beta1) * R
        V_sub = beta2 * V_sub + (1.0 - beta2) * (R * R)
        m_hat = M_sub / (1.0 - beta1**t)
        v_hat = V_sub / (1.0 - beta2**t)
        W -= lr * (P @ (m_hat / (np.sqrt(v_hat) + eps)))
        opt_sec += time.perf_counter() - t0

    opt_total_ms = opt_sec * 1000.0
    final_loss, _ = eval_loss_and_grad(W, H_L, H_R, W_star)
    state_floats = m * r + 2 * r * n
    adamw_floats = 2 * m * n
    return OptimizerBenchResult(
        name="GaLore-Adam (Full SVD)",
        final_loss=final_loss,
        initial_loss=init_loss,
        loss_ratio=final_loss / init_loss,
        opt_total_ms=opt_total_ms,
        opt_ms_per_step=opt_total_ms / steps,
        state_floats=state_floats,
        memory_compression_vs_adamw=adamw_floats / state_floats,
        steps=steps,
    )


def run_compound_lanczos_galore_woodbury(
    H_L: np.ndarray,
    H_R: np.ndarray,
    W_star: np.ndarray,
    W0: np.ndarray,
    r: int = 16,
    steps: int = 80,
    refresh_every: int = 4,
    lr: float = 1.1,
    beta1: float = 0.2,
    lam_r: float = 0.05,
    lam_l: float = 0.002,
    lanczos_steps: int = 2,
) -> OptimizerBenchResult:
    """(d) Compounded Block-Lanczos + GaLore + Woodbury Super-Optimizer.

    State memory:
      - P (m x r): Block-Lanczos orthonormal projector
      - M_sub (r x n): projected momentum
      - U_curv (r x n): Block-Lanczos low-rank right curvature factor for Woodbury (lam_r I_n + U^T U)^{-1}
      - K_inv (r x r): cached Woodbury capacitance inverse (I_r + (1/lam_r) U U^T)^{-1}
      Total = m*r + 2*r*n + r^2 floats (>5x smaller than AdamW's 2*m*n at 128x128, r=16!).
    """
    m, n = W0.shape
    W = W0.copy()
    P = np.zeros((m, r), dtype=np.float64)
    M_sub = np.zeros((r, n), dtype=np.float64)
    U_curv = np.zeros((r, n), dtype=np.float64)
    K_inv = np.eye(r, dtype=np.float64)
    L_sub_inv = np.eye(r, dtype=np.float64)
    init_loss, _ = eval_loss_and_grad(W, H_L, H_R, W_star)

    opt_sec = 0.0
    for t in range(1, steps + 1):
        _, G = eval_loss_and_grad(W, H_L, H_R, W_star)
        t0 = time.perf_counter()
        if t == 1 or (t - 1) % refresh_every == 0:
            # 1. Block-Lanczos top-r gradient subspace refresh O(q m n r)
            P_new = block_lanczos_top_r(G, r=r, n_steps=lanczos_steps, seed=t)
            if t > 1 and beta1 > 0.0:
                M_sub = (P_new.T @ P) @ M_sub
            P = P_new
            # 2. Tiny r x r projected left curvature inverse O(r^3)
            L_sub = P.T @ (H_L @ P) + lam_l * np.eye(r)
            L_sub_inv = np.linalg.inv(L_sub)
            # 3. Block-Lanczos right curvature factor + Woodbury capacitance inverse O(r^3 + r^2 n)
            if t == 1:
                U_curv = block_lanczos_spd_factor(H_R, r=r, lam=lam_r, n_steps=lanczos_steps, seed=t)
                K = np.eye(r, dtype=np.float64) + (1.0 / lam_r) * (U_curv @ U_curv.T)
                K_inv = np.linalg.inv(K)

        # GaLore subspace projection R = P^T G in R^{r x n}
        R = P.T @ G
        M_sub = beta1 * M_sub + (1.0 - beta1) * R if beta1 > 0.0 else R
        # Left r x r curvature inverse + Right O(r^2 n) Woodbury inverse (zero n x n matrix!)
        precond_sub = woodbury_apply_right(L_sub_inv @ M_sub, lam=lam_r, U=U_curv, K_inv=K_inv)
        W -= lr * (P @ precond_sub)
        opt_sec += time.perf_counter() - t0

    opt_total_ms = opt_sec * 1000.0
    final_loss, _ = eval_loss_and_grad(W, H_L, H_R, W_star)
    state_floats = m * r + 2 * r * n + r * r
    adamw_floats = 2 * m * n
    return OptimizerBenchResult(
        name="Compounded Lanczos-GaLore-Woodbury",
        final_loss=final_loss,
        initial_loss=init_loss,
        loss_ratio=final_loss / init_loss,
        opt_total_ms=opt_total_ms,
        opt_ms_per_step=opt_total_ms / steps,
        state_floats=state_floats,
        memory_compression_vs_adamw=adamw_floats / state_floats,
        steps=steps,
    )


def run_benchmarks(m: int = 128, n: int = 128, r: int = 16, steps: int = 80) -> Dict[str, object]:
    """Run all 4 optimizers + standalone Woodbury exactness & Block-Lanczos accuracy checks."""
    H_L, H_R, W_star, W0 = make_correlated_problem(m=m, n=n, seed=42)

    # 1. Exact Woodbury inverse parity check vs dense np.linalg.inv
    rng = np.random.default_rng(123)
    U_test = rng.standard_normal((r, n))
    lam_test = 0.05
    H_dense = lam_test * np.eye(n) + U_test.T @ U_test
    H_inv_dense = np.linalg.inv(H_dense)
    H_inv_woodbury = woodbury_inverse_matrix(lam_test, U_test)
    woodbury_max_err = float(np.max(np.abs(H_inv_woodbury - H_inv_dense)))

    # 2. Block-Lanczos vs Full SVD accuracy & speed check
    _, G0 = eval_loss_and_grad(W0, H_L, H_R, W_star)
    t0 = time.perf_counter()
    _, S_svd, _ = np.linalg.svd(G0, full_matrices=False)
    svd_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    P_lanc = block_lanczos_top_r(G0, r=r, n_steps=2, seed=1)
    lanc_ms = (time.perf_counter() - t0) * 1000.0
    svd_top_energy = float(np.sum(S_svd[:r] ** 2))
    lanc_energy = float(np.sum((P_lanc.T @ G0) ** 2))
    lanczos_energy_capture = lanc_energy / svd_top_energy

    # 3. Optimizer benchmarks
    res_adamw = run_adamw(H_L, H_R, W_star, W0, steps=steps)
    res_dense = run_dense_second_order(H_L, H_R, W_star, W0, steps=steps)
    res_galore = run_galore_adam_svd(H_L, H_R, W_star, W0, r=r, steps=steps)
    res_super = run_compound_lanczos_galore_woodbury(H_L, H_R, W_star, W0, r=r, steps=steps)

    return {
        "woodbury_max_err": woodbury_max_err,
        "svd_ms": svd_ms,
        "lanczos_ms": lanc_ms,
        "lanczos_speedup": svd_ms / max(lanc_ms, 1e-6),
        "lanczos_energy_capture": lanczos_energy_capture,
        "optimizers": [res_adamw, res_dense, res_galore, res_super],
        "super_vs_dense_speedup": res_dense.opt_ms_per_step / max(res_super.opt_ms_per_step, 1e-6),
    }


def main() -> None:
    out = run_benchmarks(m=128, n=128, r=16, steps=80)
    print(f"Woodbury exact inverse parity vs dense np.linalg.inv (128x128, r=16): max_err = {out['woodbury_max_err']:.2e}")
    print(
        f"Block-Lanczos vs Full SVD (128x128, r=16): "
        f"SVD={out['svd_ms']:.2f}ms vs Lanczos={out['lanczos_ms']:.2f}ms ({out['lanczos_speedup']:.2f}x faster), "
        f"top-r energy capture = {out['lanczos_energy_capture'] * 100:.3f}%\n"
    )

    print("=== Optimizer Comparison (128x128 Correlated Ill-Conditioned Matrix Problem, r=16, 80 steps) ===")
    for r in out["optimizers"]:
        print(
            f"{r.name:36s} | loss={r.final_loss:.4e} ({r.loss_ratio:.6f}x init) | "
            f"opt={r.opt_ms_per_step:6.3f} ms/step ({r.opt_total_ms:6.1f} ms) | "
            f"state={r.state_floats:6d} floats ({r.memory_compression_vs_adamw:.2f}x vs AdamW)"
        )
    print(f"\nSuper-Optimizer per-step speedup vs Naive Dense 2nd-Order: {out['super_vs_dense_speedup']:.2f}x")


if __name__ == "__main__":
    main()
