"""Matrix-Free Preconditioned Conjugate Gradient, Lanczos, and Pearlmutter HVP Simulator.

Compares:
  1. Explicit Dense Hessian Assembly + Cholesky Factorization: O(d^2) memory, O(d^3) time.
  2. Matrix-Free HVP Conjugate Gradient (Unpreconditioned CG): O(d) working memory, O(k d) time.
  3. Matrix-Free Jacobi-Preconditioned HVP-CG (PCG): O(d) working memory, O(k_prec d) time
     with dramatic Krylov iteration and condition-number collapse.
  4. Steihaug-CG Trust-Region Truncation for non-convex (indefinite) Hessians.
  5. Matrix-Free Lanczos Tridiagonalization for extremal spectrum / condition-number estimation.

Runs deterministically (fixed NumPy RNG seed) across d = 256, 1024, 2048.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import time
import numpy as np


@dataclass
class HVPSystem:
    """Regularized Gauss-Newton / neural-like Hessian operator: H = diag(d_scale) + U diag(w) U^T.

    Represents a smooth objective:
        L(x) = 0.5 * x^T diag(d_scale) x + 0.5 * ||sqrt(w) * (U^T x)||^2 - g^T x
    whose Pearlmutter Hessian-vector product H v = d_scale * v + U @ (w * (U^T @ v))
    costs O(r * d) FLOPs and O(d) extra working memory without ever forming H in R^{d x d}.
    """

    d: int
    rank: int
    d_scale: np.ndarray     # shape (d,), positive diagonal curvature scales
    U: np.ndarray           # shape (d, rank), feature/Jacobian factor
    w: np.ndarray           # shape (rank,), positive curvature weights (or negative for non-convex)
    g: np.ndarray           # shape (d,), right-hand side gradient vector

    def hvp(self, v: np.ndarray) -> np.ndarray:
        """Pearlmutter-style matrix-free Hessian-vector product in O(r * d) time."""
        # Forward directional derivative: U^T v, then scale by w, then reverse-mode U @ (...)
        proj = self.U.T @ v
        return self.d_scale * v + self.U @ (self.w * proj)

    def diag_hessian(self) -> np.ndarray:
        """Exact diagonal of H in O(r * d) time without forming H."""
        return self.d_scale + np.sum((self.U * self.U) * self.w[None, :], axis=1)

    def materialize_dense(self) -> np.ndarray:
        """Explicitly assemble the O(d^2) dense Hessian matrix (baseline / graveyard)."""
        H = (self.U * self.w[None, :]) @ self.U.T
        H[np.diag_indices(self.d)] += self.d_scale
        return H

    def loss_grad(self, x: np.ndarray) -> np.ndarray:
        """Exact gradient nabla L(x) = H x - g."""
        return self.hvp(x) - self.g

    def quad_model(self, x: np.ndarray) -> float:
        """Quadratic model Q(x) = 0.5 * x^T H x - g^T x."""
        return 0.5 * float(np.dot(x, self.hvp(x))) - float(np.dot(self.g, x))


def make_spd_system(d: int, rank: int = 32, kappa_diag: float = 2500.0, seed: int = 42) -> HVPSystem:
    """Create a deterministic ill-conditioned SPD neural-like HVP system."""
    rng = np.random.default_rng(seed + d)
    # Multi-scale diagonal curvature (simulating heterogeneous layer/feature scales)
    d_scale = np.geomspace(1.0, kappa_diag, d).astype(np.float64)
    # Normalized low-rank Gauss-Newton factor U
    U = rng.standard_normal((d, rank)).astype(np.float64) / np.sqrt(d)
    w = np.geomspace(0.5, 40.0, rank).astype(np.float64) * np.sqrt(kappa_diag) * 0.2
    g = rng.standard_normal(d).astype(np.float64)
    return HVPSystem(d=d, rank=rank, d_scale=d_scale, U=U, w=w, g=g)


def make_indefinite_system(d: int = 256, rank: int = 16, seed: int = 99) -> HVPSystem:
    """Create a deterministic non-convex (indefinite) HVP system with negative eigenvalues."""
    rng = np.random.default_rng(seed)
    d_scale = np.geomspace(1.0, 50.0, d).astype(np.float64)
    U = rng.standard_normal((d, rank)).astype(np.float64) / np.sqrt(d)
    w = np.geomspace(1.0, 20.0, rank).astype(np.float64)
    # Inject strong negative curvature directions (saddle-point / non-convex loss surface)
    w[:4] = -np.array([400.0, 300.0, 200.0, 150.0])
    g = rng.standard_normal(d).astype(np.float64)
    return HVPSystem(d=d, rank=rank, d_scale=d_scale, U=U, w=w, g=g)


def dense_cholesky_solve(sys_obj: HVPSystem) -> Tuple[np.ndarray, float, int]:
    """Explicit O(d^2) Hessian formation + O(d^3) Cholesky factorization."""
    t0 = time.perf_counter()
    H = sys_obj.materialize_dense()
    L = np.linalg.cholesky(H)
    y = np.linalg.solve(L, sys_obj.g)
    x = np.linalg.solve(L.T, y)
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    # Dense H + Cholesky factor L in FP64
    mem_bytes = H.nbytes + L.nbytes
    return x, elapsed_ms, mem_bytes


@dataclass
class CGResult:
    x: np.ndarray
    iters: int
    rel_residual: float
    elapsed_ms: float
    working_mem_bytes: int
    max_a_orth_err: float
    max_r_orth_err: float
    truncated_neg_curv: bool = False
    hit_trust_boundary: bool = False


def matrix_free_cg(
    hvp_fn: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    M_inv_diag: Optional[np.ndarray] = None,
    tol: float = 1e-11,
    max_iters: Optional[int] = None,
    record_orthogonality: bool = False,
    orth_window: int = 24,
) -> CGResult:
    """Matrix-free (Preconditioned) Conjugate Gradient solving A x = b in O(d) working memory."""
    d = b.shape[0]
    if max_iters is None:
        max_iters = d

    t0 = time.perf_counter()
    x = np.zeros(d, dtype=np.float64)
    r = b.copy()
    b_norm = float(np.linalg.norm(b))
    if b_norm == 0.0:
        return CGResult(x=x, iters=0, rel_residual=0.0, elapsed_ms=0.0,
                        working_mem_bytes=5 * d * 8, max_a_orth_err=0.0, max_r_orth_err=0.0)

    z = r if M_inv_diag is None else (M_inv_diag * r)
    p = z.copy()
    rz_old = float(np.dot(r, z))

    # Optional Krylov basis recording for exact A-conjugacy & residual orthogonality verification
    p_hist: List[np.ndarray] = []
    Ap_hist: List[np.ndarray] = []
    r_hist: List[np.ndarray] = []
    z_hist: List[np.ndarray] = []

    iters = 0
    for k in range(1, max_iters + 1):
        Ap = hvp_fn(p)
        pAp = float(np.dot(p, Ap))
        if pAp <= 0.0:
            break

        if record_orthogonality and len(p_hist) < orth_window:
            p_hist.append(p.copy())
            Ap_hist.append(Ap.copy())
            r_hist.append(r.copy())
            z_hist.append(z.copy())

        alpha = rz_old / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        iters = k

        r_norm = float(np.linalg.norm(r))
        if r_norm / b_norm <= tol:
            break

        z = r if M_inv_diag is None else (M_inv_diag * r)
        rz_new = float(np.dot(r, z))
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new

    elapsed_ms = (time.perf_counter() - t0) * 1e3
    rel_res = float(np.linalg.norm(b - hvp_fn(x))) / b_norm
    # Working vectors: x, r, p, Ap (+ z, M_inv_diag if preconditioned)
    num_vecs = 4 if M_inv_diag is None else 6
    working_mem_bytes = num_vecs * d * 8

    max_a_orth = 0.0
    max_r_orth = 0.0
    if record_orthogonality and len(p_hist) >= 2:
        m = len(p_hist)
        a_norms = [np.sqrt(max(float(np.dot(p_hist[i], Ap_hist[i])), 1e-30)) for i in range(m)]
        rz_norms = [np.sqrt(max(float(np.dot(r_hist[i], z_hist[i])), 1e-30)) for i in range(m)]
        for i in range(m):
            for j in range(i + 1, m):
                a_err = abs(float(np.dot(p_hist[i], Ap_hist[j]))) / (a_norms[i] * a_norms[j])
                r_err = abs(float(np.dot(r_hist[i], z_hist[j]))) / (rz_norms[i] * rz_norms[j])
                if a_err > max_a_orth:
                    max_a_orth = a_err
                if r_err > max_r_orth:
                    max_r_orth = r_err

    return CGResult(
        x=x,
        iters=iters,
        rel_residual=rel_res,
        elapsed_ms=elapsed_ms,
        working_mem_bytes=working_mem_bytes,
        max_a_orth_err=max_a_orth,
        max_r_orth_err=max_r_orth,
    )


def steihaug_cg_trust_region(
    hvp_fn: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    radius: float,
    tol: float = 1e-10,
    max_iters: int = 200,
) -> CGResult:
    """Steihaug-Toint truncated CG for minimizing Q(x) = 0.5 x^T H x - b^T x s.t. ||x|| <= radius.

    Safely handles non-convex (negative curvature p^T H p <= 0) directions by stepping to the
    trust-region boundary, guaranteeing strict quadratic descent without division by <= 0.
    """
    d = b.shape[0]
    t0 = time.perf_counter()
    x = np.zeros(d, dtype=np.float64)
    r = b.copy()
    p = r.copy()
    rr_old = float(np.dot(r, r))
    b_norm = float(np.linalg.norm(b))

    def _boundary_step(x_cur: np.ndarray, p_cur: np.ndarray) -> float:
        pp = float(np.dot(p_cur, p_cur))
        xp = float(np.dot(x_cur, p_cur))
        xx = float(np.dot(x_cur, x_cur))
        disc = max(xp * xp - pp * (xx - radius * radius), 0.0)
        return (-xp + np.sqrt(disc)) / pp

    truncated = False
    hit_boundary = False
    iters = 0
    for k in range(1, max_iters + 1):
        Ap = hvp_fn(p)
        pAp = float(np.dot(p, Ap))
        iters = k

        if pAp <= 0.0:
            tau = _boundary_step(x, p)
            x = x + tau * p
            truncated = True
            hit_boundary = True
            break

        alpha = rr_old / pAp
        x_next = x + alpha * p
        if float(np.linalg.norm(x_next)) >= radius:
            tau = _boundary_step(x, p)
            x = x + tau * p
            hit_boundary = True
            break

        x = x_next
        r = r - alpha * Ap
        rr_new = float(np.dot(r, r))
        if np.sqrt(rr_new) <= tol * max(b_norm, 1e-15):
            break
        beta = rr_new / rr_old
        p = r + beta * p
        rr_old = rr_new

    elapsed_ms = (time.perf_counter() - t0) * 1e3
    rel_res = float(np.linalg.norm(b - hvp_fn(x))) / max(b_norm, 1e-15)
    return CGResult(
        x=x,
        iters=iters,
        rel_residual=rel_res,
        elapsed_ms=elapsed_ms,
        working_mem_bytes=4 * d * 8,
        max_a_orth_err=0.0,
        max_r_orth_err=0.0,
        truncated_neg_curv=truncated,
        hit_trust_boundary=hit_boundary,
    )


def lanczos_condition_estimate(
    hvp_fn: Callable[[np.ndarray], np.ndarray],
    d: int,
    steps: int = 60,
    seed: int = 7,
) -> Tuple[float, float, float]:
    """Matrix-free Lanczos tridiagonalization estimating (lam_min, lam_max, kappa)."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(d).astype(np.float64)
    q /= np.linalg.norm(q)

    m = min(steps, d)
    alphas = np.zeros(m, dtype=np.float64)
    betas = np.zeros(max(m - 1, 0), dtype=np.float64)
    Q = np.zeros((m, d), dtype=np.float64)

    q_prev = np.zeros(d, dtype=np.float64)
    beta_prev = 0.0
    actual_m = 0

    for j in range(m):
        Q[j] = q
        w = hvp_fn(q)
        if j > 0:
            w = w - beta_prev * q_prev
        alpha = float(np.dot(q, w))
        alphas[j] = alpha
        w = w - alpha * q
        # Full reorthogonalization over small Krylov subspace (m <= 60) for numerical stability
        w = w - Q[: j + 1].T @ (Q[: j + 1] @ w)
        actual_m = j + 1
        beta = float(np.linalg.norm(w))
        if beta < 1e-12 or j == m - 1:
            break
        betas[j] = beta
        q_prev = q
        q = w / beta
        beta_prev = beta

    T = np.diag(alphas[:actual_m])
    if actual_m > 1:
        off = betas[: actual_m - 1]
        T += np.diag(off, 1) + np.diag(off, -1)
    eigs = np.linalg.eigvalsh(T)
    lam_min = float(eigs[0])
    lam_max = float(eigs[-1])
    kappa = lam_max / max(lam_min, 1e-15)
    return lam_min, lam_max, kappa


@dataclass
class DimensionBenchmark:
    d: int
    dense_ms: float
    cg_ms: float
    pcg_ms: float
    cg_iters: int
    pcg_iters: int
    iter_reduction_x: float
    cg_err_vs_dense: float
    pcg_err_vs_dense: float
    dense_mem_kb: float
    pcg_mem_kb: float
    mem_reduction_x: float
    pcg_speedup_vs_dense_x: float
    kappa_unprec: float
    kappa_prec: float
    max_a_orth_err: float
    max_r_orth_err: float


def run_benchmark(dims: Tuple[int, ...] = (256, 1024, 2048), seed: int = 42) -> List[DimensionBenchmark]:
    """Run deterministic benchmark across d = 256, 1024, 2048."""
    rows: List[DimensionBenchmark] = []
    for d in dims:
        sys_obj = make_spd_system(d=d, rank=32, kappa_diag=2500.0, seed=seed)
        x_dense, dense_ms, dense_mem = dense_cholesky_solve(sys_obj)

        # Unpreconditioned CG
        cg_res = matrix_free_cg(
            sys_obj.hvp,
            sys_obj.g,
            M_inv_diag=None,
            tol=1e-11,
            max_iters=2 * d,
            record_orthogonality=(d == 256),
            orth_window=10,
        )

        # Jacobi-preconditioned CG (M_inv = 1 / diag(H))
        diag_h = sys_obj.diag_hessian()
        M_inv = 1.0 / diag_h
        pcg_res = matrix_free_cg(
            sys_obj.hvp,
            sys_obj.g,
            M_inv_diag=M_inv,
            tol=1e-11,
            max_iters=2 * d,
            record_orthogonality=False,
        )

        # Lanczos spectrum estimates for H vs M^{-1/2} H M^{-1/2}
        _, _, kappa_unprec = lanczos_condition_estimate(sys_obj.hvp, d=d, steps=60, seed=seed)
        inv_sqrt = np.sqrt(M_inv)
        _, _, kappa_prec = lanczos_condition_estimate(
            lambda v, s=inv_sqrt, f=sys_obj.hvp: s * f(s * v),
            d=d,
            steps=60,
            seed=seed,
        )

        cg_err = float(np.linalg.norm(cg_res.x - x_dense) / np.linalg.norm(x_dense))
        pcg_err = float(np.linalg.norm(pcg_res.x - x_dense) / np.linalg.norm(x_dense))

        rows.append(
            DimensionBenchmark(
                d=d,
                dense_ms=dense_ms,
                cg_ms=cg_res.elapsed_ms,
                pcg_ms=pcg_res.elapsed_ms,
                cg_iters=cg_res.iters,
                pcg_iters=pcg_res.iters,
                iter_reduction_x=cg_res.iters / max(pcg_res.iters, 1),
                cg_err_vs_dense=cg_err,
                pcg_err_vs_dense=pcg_err,
                dense_mem_kb=dense_mem / 1024.0,
                pcg_mem_kb=pcg_res.working_mem_bytes / 1024.0,
                mem_reduction_x=dense_mem / max(pcg_res.working_mem_bytes, 1),
                pcg_speedup_vs_dense_x=dense_ms / max(pcg_res.elapsed_ms, 1e-6),
                kappa_unprec=kappa_unprec,
                kappa_prec=kappa_prec,
                max_a_orth_err=cg_res.max_a_orth_err,
                max_r_orth_err=cg_res.max_r_orth_err,
            )
        )
    return rows


def main() -> None:
    rows = run_benchmark()
    print(
        "Matrix-Free Preconditioned CG + Pearlmutter HVP vs Dense Cholesky O(d^3)\n"
        "(Regularized neural-like HVP: H = diag(1..2500) + U diag(w) U^T, rank=32, tol=1e-11)"
    )
    print()
    hdr = (
        f"{'d':>6} {'Dense ms':>9} {'CG ms':>8} {'PCG ms':>8} {'Speedup':>8} "
        f"{'CG it':>6} {'PCG it':>7} {'It Red':>7} {'PCG Err':>10} "
        f"{'Dense KB':>9} {'PCG KB':>7} {'Mem Red':>8} {'kap(H)':>8} {'kap(M^-1H)':>10}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r.d:6d} {r.dense_ms:9.2f} {r.cg_ms:8.2f} {r.pcg_ms:8.2f} "
            f"{r.pcg_speedup_vs_dense_x:7.2f}x {r.cg_iters:6d} {r.pcg_iters:7d} "
            f"{r.iter_reduction_x:6.2f}x {r.pcg_err_vs_dense:10.2e} "
            f"{r.dense_mem_kb:9.1f} {r.pcg_mem_kb:7.1f} {r.mem_reduction_x:7.1f}x "
            f"{r.kappa_unprec:8.1f} {r.kappa_prec:10.1f}"
        )

    # Steihaug-CG non-convex demonstration
    indef = make_indefinite_system(d=256, rank=16, seed=99)
    st = steihaug_cg_trust_region(indef.hvp, indef.g, radius=5.0)
    print()
    print(
        f"Steihaug-CG Non-Convex Trust-Region (d=256, radius=5.0): "
        f"iters={st.iters}, neg_curv_truncated={st.truncated_neg_curv}, "
        f"||x||={np.linalg.norm(st.x):.6f}, Q(x)={indef.quad_model(st.x):.4f} (< 0 descent)"
    )


if __name__ == "__main__":
    main()
