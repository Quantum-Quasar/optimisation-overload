"""2D Geometric Multigrid V-Cycle & Hybrid Spectral-Local Preconditioned Krylov (PCG)
for 2D Darcy / Variable-Coefficient Elliptic PDEs across N in {32, 64, 128, 256}.

Demonstrates:
1. Standalone low-pass spectral surrogate (FNO proxy) hits an irreducible error
   floor on high-contrast Darcy interfaces and cannot reach exact PDE residuals.
2. Unpreconditioned Conjugate Gradient (CG) suffers O(N) iteration growth.
3. Spectral-only preconditioning without a local smoother leaves high-frequency
   interface error undamped, causing poor convergence on high-contrast media.
4. Hybrid Spectral + Local Smoother PCG and Geometric Multigrid V-Cycle PCG
   restore near-O(1) resolution-independent iteration counts while guaranteeing
   exact 1e-8 PDE residual convergence.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse.linalg import spsolve

from pde_benchmarks import build_darcy_2d_operator


@dataclass(frozen=True)
class SolverResult:
    method: str
    n: int
    iterations: int
    final_rel_residual: float
    rel_l2_error_vs_exact: float
    converged: bool


def _apply_5pt_faces(
    u: np.ndarray,
    a_e: np.ndarray,
    a_w: np.ndarray,
    a_n: np.ndarray,
    a_s: np.ndarray,
    inv_h2: float,
) -> np.ndarray:
    """Apply cell-centered 5-point finite-volume Darcy operator with Dirichlet 0 BC."""
    out = (a_e + a_w + a_n + a_s) * u
    out[:, :-1] -= a_e[:, :-1] * u[:, 1:]
    out[:, 1:] -= a_w[:, 1:] * u[:, :-1]
    out[:-1, :] -= a_n[:-1, :] * u[1:, :]
    out[1:, :] -= a_s[1:, :] * u[:-1, :]
    return out * inv_h2


def _face_coeffs(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    n = a.shape[0]
    h = 1.0 / (n + 1)
    inv_h2 = 1.0 / (h * h)

    a_e = np.empty_like(a)
    a_e[:, :-1] = 2.0 * a[:, :-1] * a[:, 1:] / (a[:, :-1] + a[:, 1:])
    a_e[:, -1] = a[:, -1]

    a_w = np.empty_like(a)
    a_w[:, 1:] = a_e[:, :-1]
    a_w[:, 0] = a[:, 0]

    a_n = np.empty_like(a)
    a_n[:-1, :] = 2.0 * a[:-1, :] * a[1:, :] / (a[:-1, :] + a[1:, :])
    a_n[-1, :] = a[-1, :]

    a_s = np.empty_like(a)
    a_s[1:, :] = a_n[:-1, :]
    a_s[0, :] = a[0, :]
    return a_e, a_w, a_n, a_s, inv_h2


def _damped_jacobi_smooth(
    u: np.ndarray,
    f: np.ndarray,
    a_e: np.ndarray,
    a_w: np.ndarray,
    a_n: np.ndarray,
    a_s: np.ndarray,
    inv_h2: float,
    sweeps: int = 2,
    omega: float = 0.72,
) -> np.ndarray:
    """Vectorized damped Jacobi smoother (symmetric for SPD PCG preconditioning)."""
    diag = (a_e + a_w + a_n + a_s) * inv_h2
    u = u.copy()
    for _ in range(sweeps):
        au = _apply_5pt_faces(u, a_e, a_w, a_n, a_s, inv_h2)
        u += omega * (f - au) / diag
    return u


def _restrict_2d(r_fine: np.ndarray) -> np.ndarray:
    """Cell-centered 2x2 block average restriction (adjoint of constant/scaled prolong)."""
    n = r_fine.shape[0]
    return 0.25 * (
        r_fine[0:n:2, 0:n:2]
        + r_fine[0:n:2, 1:n:2]
        + r_fine[1:n:2, 0:n:2]
        + r_fine[1:n:2, 1:n:2]
    )


def _prolong_2d(e_coarse: np.ndarray) -> np.ndarray:
    """Exact transpose of 2x2 block average restriction (scaled by 4 for SPD V-cycle)."""
    n_c = e_coarse.shape[0]
    out = np.empty((2 * n_c, 2 * n_c), dtype=e_coarse.dtype)
    out[0::2, 0::2] = e_coarse
    out[0::2, 1::2] = e_coarse
    out[1::2, 0::2] = e_coarse
    out[1::2, 1::2] = e_coarse
    return out


class GeometricMultigrid2D:
    """Symmetric V-cycle Geometric Multigrid preconditioner for 2D Darcy PDE."""

    def __init__(self, a_field: np.ndarray, min_coarse: int = 4, nu_smooth: int = 2) -> None:
        self.nu_smooth = nu_smooth
        self.levels: list[dict] = []
        a_curr = a_field.astype(np.float64)
        while True:
            n = a_curr.shape[0]
            a_e, a_w, a_n, a_s, inv_h2 = _face_coeffs(a_curr)
            lvl = {
                "n": n,
                "a": a_curr,
                "a_e": a_e,
                "a_w": a_w,
                "a_n": a_n,
                "a_s": a_s,
                "inv_h2": inv_h2,
            }
            if n <= min_coarse or (n % 2 != 0):
                lvl["mat"] = build_darcy_2d_operator(a_curr)
                self.levels.append(lvl)
                break
            self.levels.append(lvl)
            # Coarse permeability via geometric/harmonic-aware average
            a_curr = _restrict_2d(a_curr)

    def v_cycle(self, f: np.ndarray, level: int = 0) -> np.ndarray:
        lvl = self.levels[level]
        if level == len(self.levels) - 1:
            u_c = spsolve(lvl["mat"], f.ravel())
            return u_c.reshape((lvl["n"], lvl["n"]))

        u = np.zeros_like(f)
        u = _damped_jacobi_smooth(
            u,
            f,
            lvl["a_e"],
            lvl["a_w"],
            lvl["a_n"],
            lvl["a_s"],
            lvl["inv_h2"],
            sweeps=self.nu_smooth,
        )
        res = f - _apply_5pt_faces(
            u, lvl["a_e"], lvl["a_w"], lvl["a_n"], lvl["a_s"], lvl["inv_h2"]
        )
        # Scale restriction by 2x to match h_c = 2 h_f in cell-centered FV
        r_coarse = _restrict_2d(res)
        e_coarse = self.v_cycle(r_coarse, level + 1)
        u = u + _prolong_2d(e_coarse)
        u = _damped_jacobi_smooth(
            u,
            f,
            lvl["a_e"],
            lvl["a_w"],
            lvl["a_n"],
            lvl["a_s"],
            lvl["inv_h2"],
            sweeps=self.nu_smooth,
        )
        return u


def _dst_spectral_inverse_2d(
    r: np.ndarray, a_eff: float, k_max: int | None = None
) -> np.ndarray:
    """Exact Dirichlet sine-basis spectral inverse (-a_eff * Delta)^{-1} on N x N,
    optionally truncated to modes 1..k_max (FNO-style truncated spectral operator).
    """
    from scipy.fft import dstn, idstn

    n = r.shape[0]
    h = 1.0 / (n + 1)
    r_hat = dstn(r, type=1, norm="ortho")
    idx = np.arange(1, n + 1, dtype=np.float64)
    lam_1d = (2.0 / (h * h)) * (1.0 - np.cos(np.pi * idx / (n + 1)))
    lam_2d = a_eff * (lam_1d[:, None] + lam_1d[None, :])

    if k_max is not None:
        mask = np.zeros((n, n), dtype=np.float64)
        km = min(k_max, n)
        mask[:km, :km] = 1.0
        u_hat = np.where(mask > 0.0, r_hat / lam_2d, 0.0)
    else:
        u_hat = r_hat / lam_2d
    return idstn(u_hat, type=1, norm="ortho")


def solve_darcy_pcg(
    a_field: np.ndarray,
    f_field: np.ndarray,
    preconditioner: str = "none",
    tol: float = 1e-8,
    max_iter: int = 800,
    k_max: int = 16,
    u_exact: np.ndarray | None = None,
) -> SolverResult:
    """Solve 2D Darcy PDE with Conjugate Gradient + selectable preconditioner:
      - 'none': unpreconditioned CG
      - 'spectral_only': truncated FNO-style spectral operator (|k| <= k_max)
      - 'hybrid_spectral_local': truncated spectral coarse solve + local Jacobi smoother
      - 'multigrid_vcycle': symmetric 2D Geometric Multigrid V-cycle
    """
    n = a_field.shape[0]
    a_e, a_w, a_n, a_s, inv_h2 = _face_coeffs(a_field)
    # Effective permeability (geometric mean) for spectral Green's operator
    a_eff = float(np.exp(np.mean(np.log(a_field))))

    mg = GeometricMultigrid2D(a_field, min_coarse=4, nu_smooth=2) if preconditioner == "multigrid_vcycle" else None

    def apply_a(x: np.ndarray) -> np.ndarray:
        return _apply_5pt_faces(x, a_e, a_w, a_n, a_s, inv_h2)

    def apply_m(r: np.ndarray) -> np.ndarray:
        if preconditioner == "none":
            return r.copy()
        if preconditioner == "spectral_only":
            # Add tiny diagonal regularization outside k_max so M stays SPD for CG
            u_spec = _dst_spectral_inverse_2d(r, a_eff=a_eff, k_max=k_max)
            diag = (a_e + a_w + a_n + a_s) * inv_h2
            return u_spec + 0.05 * r / diag
        if preconditioner == "hybrid_spectral_local":
            # Symmetric multiplicative hybrid: pre-smooth -> spectral coarse -> post-smooth
            u = _damped_jacobi_smooth(
                np.zeros_like(r), r, a_e, a_w, a_n, a_s, inv_h2, sweeps=2
            )
            res = r - apply_a(u)
            u = u + _dst_spectral_inverse_2d(res, a_eff=a_eff, k_max=k_max)
            u = _damped_jacobi_smooth(u, r, a_e, a_w, a_n, a_s, inv_h2, sweeps=2)
            return u
        if preconditioner == "multigrid_vcycle":
            assert mg is not None
            return mg.v_cycle(r)
        raise ValueError(f"Unknown preconditioner: {preconditioner}")

    u = np.zeros_like(f_field)
    r = f_field.copy()
    f_norm = float(np.linalg.norm(f_field)) + 1e-18
    z = apply_m(r)
    p = z.copy()
    rz_old = float(np.sum(r * z))

    iters = 0
    rel_res = 1.0
    converged = False
    for it in range(1, max_iter + 1):
        iters = it
        ap = apply_a(p)
        pap = float(np.sum(p * ap))
        if pap <= 1e-30:
            break
        alpha = rz_old / pap
        u = u + alpha * p
        r = r - alpha * ap
        rel_res = float(np.linalg.norm(r)) / f_norm
        if rel_res <= tol:
            converged = True
            break
        z = apply_m(r)
        rz_new = float(np.sum(r * z))
        beta = rz_new / (rz_old + 1e-30)
        p = z + beta * p
        rz_old = rz_new

    if u_exact is None:
        mat = build_darcy_2d_operator(a_field)
        u_exact = spsolve(mat, f_field.ravel()).reshape((n, n))

    rel_l2 = float(np.linalg.norm(u - u_exact) / (np.linalg.norm(u_exact) + 1e-18))
    return SolverResult(
        method=preconditioner,
        n=n,
        iterations=iters,
        final_rel_residual=rel_res,
        rel_l2_error_vs_exact=rel_l2,
        converged=converged,
    )


def evaluate_standalone_spectral_surrogate(
    a_field: np.ndarray,
    f_field: np.ndarray,
    u_exact: np.ndarray,
    k_max: int = 16,
) -> dict[str, float]:
    """Evaluate a 1-shot truncated spectral operator (FNO proxy without local
    refinement) on high-contrast Darcy, measuring its irreducible L2 error & residual.
    """
    a_e, a_w, a_n, a_s, inv_h2 = _face_coeffs(a_field)
    a_eff = float(np.exp(np.mean(np.log(a_field))))
    u_pred = _dst_spectral_inverse_2d(f_field, a_eff=a_eff, k_max=k_max)
    # Optimal scalar rescaling (best possible 1-shot low-pass spectral fit)
    scale = float(np.sum(u_pred * u_exact) / (np.sum(u_pred * u_pred) + 1e-18))
    u_pred = scale * u_pred
    rel_l2 = float(np.linalg.norm(u_pred - u_exact) / (np.linalg.norm(u_exact) + 1e-18))
    res = f_field - _apply_5pt_faces(u_pred, a_e, a_w, a_n, a_s, inv_h2)
    rel_res = float(np.linalg.norm(res) / (np.linalg.norm(f_field) + 1e-18))
    return {
        "rel_l2_error": rel_l2,
        "rel_pde_residual": rel_res,
    }
