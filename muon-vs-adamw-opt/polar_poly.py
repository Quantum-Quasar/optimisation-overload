"""
polar_poly.py — Exact polar factor, BF16 simulator, Jordan Newton-Schulz,
and Remez / Polar-Express optimal odd polynomial schedules.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 bfloat16 round-to-nearest-even simulation on float32 arrays."""
    x32 = np.asarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    # Round-to-nearest-even: add 0x7FFF + lsb_of_bf16
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaNs by not corrupting exponent=0xFF, mantissa!=0
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    out_u32 = np.where(is_nan, u32 | np.uint32(0x00400000), rounded)
    return out_u32.view(np.float32)


def exact_polar_factor(G: np.ndarray) -> np.ndarray:
    """Exact orthogonal polar factor U @ V^T via thin SVD."""
    U, _, Vt = np.linalg.svd(G.astype(np.float64), full_matrices=False)
    return (U @ Vt).astype(np.float32)


def eval_odd_poly(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    x2 = x * x
    return x * (a + x2 * (b + c * x2))


def solve_minimax_odd_quintic(l: float, u: float, n_grid: int = 4000, max_iter: int = 40) -> tuple[float, float, float, float]:
    """
    Remez exchange algorithm for the minimax odd degree-5 polynomial
    p(x) = a*x + b*x^3 + c*x^5 minimizing max_{x in [l, u]} |p(x) - 1|.

    By Chebyshev's equioscillation theorem, the unique optimal polynomial in
    span{x, x^3, x^5} achieves alternating maximum error +/- delta at 4 points
    l = x_0 < x_1 < x_2 < x_3 = u.

    Returns (a, b, c, delta).
    """
    assert 0.0 < l < u, f"Invalid interval [{l}, {u}]"
    # Initial reference points: Chebyshev-spaced on [l, u]
    k = np.arange(4, dtype=np.float64)
    pts = 0.5 * (l + u) - 0.5 * (u - l) * np.cos(np.pi * k / 3.0)
    pts[0] = l
    pts[-1] = u

    grid = np.linspace(l, u, n_grid, dtype=np.float64)
    signs = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)

    a = b = c = delta = 0.0
    for _ in range(max_iter):
        # Solve linear system: a*x_i + b*x_i^3 + c*x_i^5 - (-1)^i * delta = 1
        # Wait: p(x_0) = 1 - delta, p(x_1) = 1 + delta, p(x_2) = 1 - delta, p(x_3) = 1 + delta
        M = np.column_stack([pts, pts**3, pts**5, -signs])
        rhs = np.ones(4, dtype=np.float64)
        sol = np.linalg.solve(M, rhs)
        a, b, c, delta = float(sol[0]), float(sol[1]), float(sol[2]), float(sol[3])

        # Find exact interior extrema of p(x) via p'(x) = a + 3*b*x^2 + 5*c*x^4 = 0
        # Let z = x^2: 5*c*z^2 + 3*b*z + a = 0
        new_pts = [l]
        disc = 9.0 * b * b - 20.0 * a * c
        if abs(c) > 1e-18 and disc > 0.0:
            sqrt_d = np.sqrt(disc)
            z1 = (-3.0 * b - sqrt_d) / (10.0 * c)
            z2 = (-3.0 * b + sqrt_d) / (10.0 * c)
            roots = sorted([np.sqrt(z) for z in (z1, z2) if z > 0.0 and l < np.sqrt(z) < u])
            if len(roots) == 2:
                new_pts.extend(roots)
            else:
                # Fallback to grid search for interior extrema
                err = eval_odd_poly(grid, a, b, c) - 1.0
                i_max = int(np.argmax(err))
                i_min = int(np.argmin(err))
                inner = sorted([float(grid[i_max]), float(grid[i_min])])
                new_pts.extend(inner)
        else:
            err = eval_odd_poly(grid, a, b, c) - 1.0
            i_max = int(np.argmax(err))
            i_min = int(np.argmin(err))
            new_pts.extend(sorted([float(grid[i_max]), float(grid[i_min])]))
        new_pts.append(u)
        new_pts_arr = np.array(new_pts, dtype=np.float64)
        if np.max(np.abs(new_pts_arr - pts)) < 1e-13:
            pts = new_pts_arr
            break
        pts = new_pts_arr

    # Verify true max error on fine grid
    max_err = float(np.max(np.abs(eval_odd_poly(grid, a, b, c) - 1.0)))
    return a, b, c, max_err


def derive_polar_express_schedule(
    num_steps: int,
    l0: float = 1e-2,
    safety_factor: float = 1.0,
    cushion: float = 0.024,
) -> list[tuple[float, float, float]]:
    """
    Derive a K-step Polar-Express (Amsel et al. 2025) optimal odd quintic schedule
    via greedy Remez composition on [l_k, u_k].

    Parameters
    ----------
    num_steps : int
        Number of polynomial iterations (e.g. 3, 4, 5).
    l0 : float
        Initial lower bound on normalized singular values (e.g. 1e-2 or 2e-2).
    safety_factor : float
        >1.0 (e.g. 1.01) divides x by safety_factor on all but the last step
        to prevent BF16 rounding overshoot past u_k=1.0 into divergence.
    cushion : float
        Minimum relative lower-bound cushion (prevents unbounded early slopes).
    """
    coeffs: list[tuple[float, float, float]] = []
    l, u = float(l0), 1.0
    for step in range(num_steps):
        eff_l = max(l, cushion * u)
        a, b, c, delta = solve_minimax_odd_quintic(eff_l, u)

        # Apply safety damping on intermediate steps (scales polynomial argument x -> x/s)
        if safety_factor > 1.0 and step < num_steps - 1:
            s = safety_factor
            a_s = a / s
            b_s = b / (s**3)
            c_s = c / (s**5)
            coeffs.append((a_s, b_s, c_s))
            # Exact new interval after applying p_s to [l, u]
            grid = np.linspace(l, u, 2000)
            vals = eval_odd_poly(grid, a_s, b_s, c_s)
            l = float(np.min(vals))
            u = float(np.max(vals))
        else:
            coeffs.append((a, b, c))
            grid = np.linspace(l, u, 2000)
            vals = eval_odd_poly(grid, a, b, c)
            l = float(np.min(vals))
            u = float(np.max(vals))
            # Keep strictly positive
            l = max(l, 1e-6)
    return coeffs


# Classic schedules
JORDAN_QUINTIC = (3.4445, -4.7750, 2.0315)
CLASSIC_CUBIC = (1.5, -0.5, 0.0)


def get_schedule(name: str) -> list[tuple[float, float, float]]:
    """Return a named odd polynomial schedule [(a_k, b_k, c_k), ...]."""
    if name == "cubic_5":
        return [CLASSIC_CUBIC] * 5
    if name == "cubic_10":
        return [CLASSIC_CUBIC] * 10
    if name == "jordan_3":
        return [JORDAN_QUINTIC] * 3
    if name == "jordan_4":
        return [JORDAN_QUINTIC] * 4
    if name == "jordan_5":
        return [JORDAN_QUINTIC] * 5
    if name == "remez_raw_3":
        return derive_polar_express_schedule(3, l0=1e-3, safety_factor=1.0, cushion=0.001)
    if name == "remez_raw_5":
        return derive_polar_express_schedule(5, l0=1e-3, safety_factor=1.0, cushion=0.001)
    if name == "polar_express_3":
        return derive_polar_express_schedule(3, l0=0.02, safety_factor=1.01, cushion=0.024)
    if name == "polar_express_4":
        return derive_polar_express_schedule(4, l0=0.01, safety_factor=1.01, cushion=0.024)
    if name == "polar_express_5":
        return derive_polar_express_schedule(5, l0=0.005, safety_factor=1.01, cushion=0.024)
    raise ValueError(f"Unknown schedule: {name}")


def newton_schulz_polar(
    G: np.ndarray,
    schedule: list[tuple[float, float, float]],
    use_bf16: bool = False,
    eps: float = 1e-7,
) -> np.ndarray:
    """
    Approximate the polar factor U @ V^T of a 2D matrix G using an odd quintic
    polynomial schedule [(a_k, b_k, c_k), ...].

    Automatically transposes tall matrices (m > n) so the Gram matrix A = X @ X^T
    is always min(m, n) x min(m, n).
    """
    assert G.ndim == 2
    transposed = G.shape[0] > G.shape[1]
    X = G.T if transposed else G
    X = X.astype(np.float32, copy=True)

    # Frobenius norm normalization ensures ||X_0||_2 <= ||X_0||_F = 1
    norm = float(np.linalg.norm(X))
    if norm < eps:
        return np.zeros_like(G, dtype=np.float32)
    X = X / (norm + eps)

    if use_bf16:
        X = to_bf16(X)

    for a, b, c in schedule:
        if use_bf16:
            # Mimic BF16 Tensor Core matmul with FP32 accumulate, BF16 output
            A = to_bf16(X @ X.T)
            if c != 0.0:
                A2 = to_bf16(A @ A)
                B = to_bf16(np.float32(b) * A + np.float32(c) * A2)
            else:
                B = to_bf16(np.float32(b) * A)
            X = to_bf16(np.float32(a) * X + to_bf16(B @ X))
        else:
            A = X @ X.T
            if c != 0.0:
                B = b * A + c * (A @ A)
            else:
                B = b * A
            X = a * X + B @ X

    return (X.T if transposed else X).astype(np.float32)


def polar_step_flops(m: int, n: int, schedule: list[tuple[float, float, float]]) -> int:
    """Exact GEMM FLOPs (2*M*N*K per matmul) for newton_schulz_polar."""
    r, c_dim = (n, m) if m > n else (m, n)
    total = 0
    for _, _, c in schedule:
        # A = X @ X.T: (r x c_dim) @ (c_dim x r) -> 2 * r * r * c_dim
        total += 2 * r * r * c_dim
        if c != 0.0:
            # A2 = A @ A: (r x r) @ (r x r) -> 2 * r^3
            total += 2 * r * r * r
        # B @ X: (r x r) @ (r x c_dim) -> 2 * r * r * c_dim
        total += 2 * r * r * c_dim
    return total
