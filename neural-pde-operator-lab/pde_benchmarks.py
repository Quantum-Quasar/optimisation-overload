"""Deterministic 1D/2D PDE ground-truth solvers across resolutions N in {32..512}.

Implements:
1. 1D Viscous Burgers Equation (periodic [0, 1)) via pseudo-spectral
   Integrating-Factor RK2 (exact exponential diffusion e^{-nu k^2 dt} +
   2/3-rule dealiased advection) on a fine reference grid (N_ref=512),
   supporting both smooth (nu=1e-2) and sharp shock-formation (nu=2e-3) regimes.
2. 2D Variable-Coefficient Darcy / Elliptic Poisson PDE on [0, 1]^2 (Dirichlet)
   via exact sparse linear solve (scipy.sparse.linalg.spsolve) for smooth and
   high-contrast discontinuous permeability fields.
3. 2D Navier-Stokes Vorticity (periodic [0, 1)^2) via pseudo-spectral
   Crank-Nicolson / Heun with exact 2/3-rule dealiasing.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def spectral_downsample_1d(u_fine: np.ndarray, n_target: int) -> np.ndarray:
    """Restrict a 1D periodic field to n_target points via exact point sampling
    when n_fine is an integer multiple of n_target, or Fourier truncation otherwise.
    """
    n_fine = u_fine.shape[-1]
    if n_fine == n_target:
        return u_fine.copy()
    if n_fine % n_target == 0:
        stride = n_fine // n_target
        return u_fine[..., ::stride].copy()
    u_hat = np.fft.rfft(u_fine, axis=-1)
    k_keep = n_target // 2 + 1
    out_hat = u_hat[..., :k_keep] * (n_target / n_fine)
    return np.fft.irfft(out_hat, n=n_target, axis=-1)


def spectral_downsample_2d(u_fine: np.ndarray, n_target: int) -> np.ndarray:
    """Restrict a 2D periodic field to (n_target, n_target) via exact striding."""
    n_fine = u_fine.shape[-1]
    if n_fine == n_target:
        return u_fine.copy()
    if n_fine % n_target == 0:
        stride = n_fine // n_target
        return u_fine[..., ::stride, ::stride].copy()
    raise ValueError(f"n_fine={n_fine} must be divisible by n_target={n_target}")


def solve_burgers_1d_batch(
    u0: np.ndarray,
    nu: float = 1e-2,
    t_final: float = 0.25,
    dt: float = 1e-3,
) -> np.ndarray:
    """Solve 1D viscous Burgers equation: u_t + 0.5*(u^2)_x = nu * u_xx on [0, 1).

    Uses pseudo-spectral Integrating-Factor RK2 (exact exponential diffusion
    operator exp(-nu * k^2 * dt) + 2/3-rule dealiased quadratic advection),
    which is unconditionally stable for diffusion at any viscosity nu and grid N.
    """
    u0 = np.asarray(u0, dtype=np.float64)
    if u0.ndim == 1:
        u0 = u0[None, :]
        squeeze = True
    else:
        squeeze = False

    n = u0.shape[-1]
    k = 2.0 * np.pi * np.fft.rfftfreq(n, d=1.0 / n)
    ik = 1j * k
    k2 = k * k
    dealias = np.abs(np.fft.rfftfreq(n, d=1.0 / n)) <= (n / 3.0)

    n_steps = max(1, int(round(t_final / dt)))
    h = t_final / n_steps
    exp_full = np.exp(-nu * k2 * h)

    def adv_hat(u_hat: np.ndarray) -> np.ndarray:
        u = np.fft.irfft(u_hat, n=n, axis=-1)
        u2_hat = np.fft.rfft(u * u, axis=-1) * dealias
        return -0.5 * ik * u2_hat

    u_hat = np.fft.rfft(u0, axis=-1)
    for _ in range(n_steps):
        n1 = adv_hat(u_hat)
        # Predictor (IF-Euler)
        u_pred = exp_full * (u_hat + h * n1)
        n2 = adv_hat(u_pred)
        # Corrector (IF-Heun)
        u_hat = exp_full * u_hat + 0.5 * h * (exp_full * n1 + n2)

    u_out = np.fft.irfft(u_hat, n=n, axis=-1)
    return u_out[0] if squeeze else u_out


def generate_burgers_dataset(
    n_samples: int = 36,
    n_ref: int = 512,
    nu: float = 1e-2,
    t_final: float = 0.25,
    dt: float = 1e-3,
    seed: int = 42,
    shock_amp: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic 1D Burgers (u0, u_T) pairs on a fine grid n_ref."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n_ref, endpoint=False)
    u0 = np.zeros((n_samples, n_ref), dtype=np.float64)
    for m in range(1, 5):
        a_m = rng.normal(0.0, shock_amp / (m ** 1.3), size=(n_samples, 1))
        b_m = rng.normal(0.0, shock_amp / (m ** 1.3), size=(n_samples, 1))
        u0 += a_m * np.sin(2.0 * np.pi * m * x[None, :]) + b_m * np.cos(
            2.0 * np.pi * m * x[None, :]
        )
    u_t = solve_burgers_1d_batch(u0, nu=nu, t_final=t_final, dt=dt)
    return u0, u_t


def build_darcy_2d_operator(a_field: np.ndarray) -> sparse.csr_matrix:
    """Assemble 5-point finite-volume matrix for -div(a(x,y) grad u) = f on [0,1]^2
    with homogeneous Dirichlet boundary conditions on an N x N interior grid.
    """
    n = a_field.shape[0]
    h = 1.0 / (n + 1)
    inv_h2 = 1.0 / (h * h)

    a_e = np.empty_like(a_field)
    a_e[:, :-1] = 2.0 * a_field[:, :-1] * a_field[:, 1:] / (a_field[:, :-1] + a_field[:, 1:])
    a_e[:, -1] = a_field[:, -1]

    a_w = np.empty_like(a_field)
    a_w[:, 1:] = a_e[:, :-1]
    a_w[:, 0] = a_field[:, 0]

    a_n = np.empty_like(a_field)
    a_n[:-1, :] = 2.0 * a_field[:-1, :] * a_field[1:, :] / (a_field[:-1, :] + a_field[1:, :])
    a_n[-1, :] = a_field[-1, :]

    a_s = np.empty_like(a_field)
    a_s[1:, :] = a_n[:-1, :]
    a_s[0, :] = a_field[0, :]

    diag = (a_e + a_w + a_n + a_s).ravel() * inv_h2

    east = -a_e.ravel() * inv_h2
    east[n - 1 :: n] = 0.0
    west = -a_w.ravel() * inv_h2
    west[::n] = 0.0

    north = -a_n[:-1, :].ravel() * inv_h2
    south = -a_s[1:, :].ravel() * inv_h2

    size = n * n
    mat = sparse.diags(
        [diag, east[:-1], west[1:], north, south],
        offsets=[0, 1, -1, n, -n],
        shape=(size, size),
        format="csr",
    )
    return mat


def solve_darcy_2d(a_field: np.ndarray, f_field: np.ndarray | None = None) -> np.ndarray:
    """Solve -div(a grad u) = f with homogeneous Dirichlet BC on an N x N grid."""
    n = a_field.shape[0]
    if f_field is None:
        f_field = np.ones((n, n), dtype=np.float64)
    mat = build_darcy_2d_operator(a_field)
    u = spsolve(mat, f_field.ravel())
    return u.reshape((n, n))


def generate_darcy_field(
    n: int,
    seed: int = 0,
    high_contrast: bool = True,
    contrast: float = 12.0,
) -> np.ndarray:
    """Generate a smooth or high-contrast piecewise-constant 2D permeability field."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n, endpoint=False)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    g = np.zeros((n, n), dtype=np.float64)
    for kx in range(1, 4):
        for ky in range(1, 4):
            amp = rng.normal(0.0, 1.0 / (kx * kx + ky * ky))
            phase = rng.uniform(0.0, 2.0 * np.pi)
            g += amp * np.sin(2.0 * np.pi * (kx * xx + ky * yy) + phase)
    if high_contrast:
        return np.where(g >= 0.0, contrast, 1.0)
    return np.exp(0.6 * g)


def solve_navier_stokes_2d_vorticity(
    w0: np.ndarray,
    nu: float = 1e-3,
    t_final: float = 0.5,
    dt: float = 1e-2,
) -> np.ndarray:
    """Solve 2D incompressible Navier-Stokes in vorticity form on periodic [0, 1)^2:
        w_t + u . grad(w) = nu * laplacian(w) + f
    using Crank-Nicolson for diffusion and Heun for advection with 2/3 dealiasing.
    """
    n = w0.shape[0]
    kx = 2.0 * np.pi * np.fft.fftfreq(n, d=1.0 / n)
    ky = 2.0 * np.pi * np.fft.rfftfreq(n, d=1.0 / n)
    kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
    k2 = kxx * kxx + kyy * kyy
    inv_k2 = np.where(k2 > 0.0, 1.0 / np.where(k2 > 0.0, k2, 1.0), 0.0)

    fx = np.abs(np.fft.fftfreq(n, d=1.0 / n)) <= (n / 3.0)
    fy = np.abs(np.fft.rfftfreq(n, d=1.0 / n)) <= (n / 3.0)
    dealias = fx[:, None] & fy[None, :]

    x = np.linspace(0.0, 1.0, n, endpoint=False)
    _, yy = np.meshgrid(x, x, indexing="ij")
    f_phys = 0.1 * (np.sin(2.0 * np.pi * yy) + np.cos(2.0 * np.pi * yy))
    f_hat = np.fft.rfft2(f_phys)

    def advection_hat(w_hat: np.ndarray) -> np.ndarray:
        psi_hat = w_hat * inv_k2
        ux = np.fft.irfft2(1j * kyy * psi_hat, s=(n, n))
        uy = np.fft.irfft2(-1j * kxx * psi_hat, s=(n, n))
        wx = np.fft.irfft2(1j * kxx * w_hat, s=(n, n))
        wy = np.fft.irfft2(1j * kyy * w_hat, s=(n, n))
        return np.fft.rfft2(ux * wx + uy * wy) * dealias

    n_steps = max(1, int(round(t_final / dt)))
    h = t_final / n_steps
    cn_num = 1.0 - 0.5 * h * nu * k2
    cn_den = 1.0 + 0.5 * h * nu * k2

    w_hat = np.fft.rfft2(w0)
    for _ in range(n_steps):
        adv1 = advection_hat(w_hat)
        w_pred = (cn_num * w_hat + h * (f_hat - adv1)) / cn_den
        adv2 = advection_hat(w_pred)
        w_hat = (cn_num * w_hat + h * (f_hat - 0.5 * (adv1 + adv2))) / cn_den

    return np.fft.irfft2(w_hat, s=(n, n))


def generate_navier_stokes_dataset(
    n_samples: int = 22,
    n: int = 64,
    nu: float = 1e-3,
    t_final: float = 0.35,
    dt: float = 1e-2,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic 2D Navier-Stokes (w0, w_T) pairs at resolution n x n."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n, endpoint=False)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    w0_list = []
    wt_list = []
    for _ in range(n_samples):
        w0 = np.zeros((n, n), dtype=np.float64)
        for kx in range(1, 5):
            for ky in range(1, 5):
                amp = rng.normal(0.0, 1.5 / ((kx * kx + ky * ky) ** 0.85))
                phase = rng.uniform(0.0, 2.0 * np.pi)
                w0 += amp * np.sin(2.0 * np.pi * (kx * xx + ky * yy) + phase)
        wt = solve_navier_stokes_2d_vorticity(w0, nu=nu, t_final=t_final, dt=dt)
        w0_list.append(w0)
        wt_list.append(wt)
    return np.stack(w0_list, axis=0), np.stack(wt_list, axis=0)
