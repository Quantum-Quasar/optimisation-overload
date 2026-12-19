"""Polar Express (Amsel et al., 2025) Minimax Odd-Polynomial Polar Decomposition Simulator.

Compares:
  1. Exact SVD Polar Factor (U @ V^T) — ground truth
  2. Standard Cubic Newton-Schulz: p(x) = (3x - x^3) / 2
  3. Standard Quintic Newton-Schulz: p(x) = (15x - 10x^3 + 3x^5) / 8
  4. Muon 5-Step Quintic (Jordan et al., 2024): p(x) = 3.4445x - 4.7750x^3 + 2.0315x^5 (naive GEMM)
  5. PolarExpress-SYRK (Ours): Per-iteration Remez minimax degree-5 odd polynomial
     with symmetric Gram A = X X^T and A^2 = A A^T via BLAS DSYRK + DSYMM.

Benchmarks iteration count, total GEMM FLOPs, singular-value contraction to [1-eps, 1+eps],
and wall-clock runtime across ill-conditioned matrices kappa in {10, 10^2, 10^3, 10^4}.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import blas


MUON_COEFFS = (3.4445, -4.7750, 2.0315)
NS3_COEFFS = (1.5, -0.5, 0.0)
NS5_COEFFS = (15.0 / 8.0, -10.0 / 8.0, 3.0 / 8.0)


@dataclass(frozen=True)
class PolyStep:
    """Single iteration minimax odd quintic polynomial p(x) = a*x + b*x^3 + c*x^5."""

    a: float
    b: float
    c: float
    ell_in: float
    u_in: float
    max_err: float


@dataclass(frozen=True)
class MethodResult:
    """Convergence, FLOP, and timing metrics for a polar decomposition method."""

    method: str
    kappa: float
    shape: Tuple[int, int]
    iters: int
    spectral_error: float
    sv_min: float
    sv_max: float
    total_flops: int
    wall_ms: float
    converged: bool


def eval_odd_quintic(a: float, b: float, c: float, x: np.ndarray | float) -> np.ndarray | float:
    x2 = x * x
    return x * (a + x2 * (b + c * x2))


def remez_odd_quintic(ell: float, u: float, max_iter: int = 30, tol: float = 1e-14) -> PolyStep:
    """Exact Remez exchange algorithm for minimax degree-5 odd polynomial approximating 1 on [ell, u].

    Solves min_{a,b,c} max_{x in [ell, u]} |1 - (a*x + b*x^3 + c*x^5)|
    using analytical interior extrema of p'(x) = a + 3*b*x^2 + 5*c*x^4 = 0.
    """
    if not (0.0 < ell < u):
        raise ValueError(f"Require 0 < ell < u, got [{ell}, {u}]")

    # Near-unit tight interval: standard Quintic NS is exact to machine precision without Vandermonde loss
    if (u - ell) / u < 1e-6:
        a, b, c = NS5_COEFFS
        grid = np.linspace(ell, u, 256)
        err = float(np.max(np.abs(1.0 - eval_odd_quintic(a, b, c, grid))))
        return PolyStep(a=a, b=b, c=c, ell_in=ell, u_in=u, max_err=err)

    # Initial Chebyshev-spaced interior nodes on [ell, u]
    # Use log-blended nodes for high condition number so Vandermonde is well-conditioned
    x1 = ell + 0.25 * (u - ell) if (u / ell < 20.0) else np.sqrt(ell * np.sqrt(ell * u))
    x2 = ell + 0.75 * (u - ell) if (u / ell < 20.0) else np.sqrt(u * np.sqrt(ell * u))
    nodes = np.array([ell, x1, x2, u], dtype=np.float64)
    signs = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)

    a = b = c = E = 0.0
    for _ in range(max_iter):
        # Solve a*x_i + b*x_i^3 + c*x_i^5 + (-1)^i * E = 1
        M = np.column_stack([nodes, nodes**3, nodes**5, signs])
        sol = np.linalg.solve(M, np.ones(4, dtype=np.float64))
        a, b, c, E = float(sol[0]), float(sol[1]), float(sol[2]), float(sol[3])

        # Exact interior extrema: 5*c*z^2 + 3*b*z + a = 0 where z = x^2
        disc = 9.0 * b * b - 20.0 * a * c
        if disc <= 0.0 or abs(c) < 1e-30:
            break
        sqrt_disc = np.sqrt(disc)
        z_roots = sorted([(-3.0 * b - sqrt_disc) / (10.0 * c), (-3.0 * b + sqrt_disc) / (10.0 * c)])
        if z_roots[0] <= ell * ell or z_roots[1] >= u * u:
            break
        new_nodes = np.array([ell, np.sqrt(z_roots[0]), np.sqrt(z_roots[1]), u], dtype=np.float64)
        res = np.abs(1.0 - eval_odd_quintic(a, b, c, new_nodes))
        nodes = new_nodes
        if (float(np.max(res)) - float(np.min(res))) <= tol * max(1.0, float(np.max(res))):
            break

    # Verify true max error across endpoints + analytical extrema
    true_err = float(np.max(np.abs(1.0 - eval_odd_quintic(a, b, c, nodes))))
    return PolyStep(a=a, b=b, c=c, ell_in=ell, u_in=u, max_err=true_err)


def compute_polar_express_schedule(
    ell0: float, max_steps: int = 10, target_err: float = 1e-7
) -> List[PolyStep]:
    """Compute greedy globally-optimal Polar Express degree-5 polynomial schedule from [ell0, 1]."""
    schedule: List[PolyStep] = []
    ell, u = float(ell0), 1.0
    for _ in range(max_steps):
        step = remez_odd_quintic(ell, u)
        schedule.append(step)
        if step.max_err <= target_err:
            break
        ell = max(1e-15, 1.0 - step.max_err)
        u = 1.0 + step.max_err
    return schedule


def quintic_step_naive_flops(m: int, n: int) -> int:
    """Naive general GEMM FLOPs for A = X X^T (2 m^2 n), A^2 = A A (2 m^3), (aI + bA + cA^2) X (2 m^2 n)."""
    r, c = (m, n) if m <= n else (n, m)
    return 4 * r * r * c + 2 * r * r * r


def quintic_step_syrk_flops(m: int, n: int) -> int:
    """Symmetric Gram (SYRK) FLOPs: A = dsyrk(X) (m^2 n), A^2 = dsyrk(A) (m^3), M @ X (2 m^2 n)."""
    r, c = (m, n) if m <= n else (n, m)
    return 3 * r * r * c + r * r * r


def cubic_step_naive_flops(m: int, n: int) -> int:
    """Naive general GEMM FLOPs for A = X X^T (2 m^2 n) and (aI + bA) X (2 m^2 n)."""
    r, c = (m, n) if m <= n else (n, m)
    return 4 * r * r * c


def quintic_step_naive(X: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Standard general-GEMM quintic step: a*X + b*(X X^T)X + c*(X X^T)^2 X."""
    transposed = X.shape[0] > X.shape[1]
    W = X.T if transposed else X
    A = W @ W.T
    A2 = A @ A
    M = b * A + c * A2
    M.flat[:: M.shape[0] + 1] += a
    out = M @ W
    return out.T if transposed else out


def quintic_step_syrk(X: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """SYRK-optimized quintic step eliminating redundant half-GEMMs on symmetric A = X X^T and A^2.

    Uses BLAS DSYRK for both A = W W^T (half FLOPs: m^2 n) and fused M = c A^2 + b A (half FLOPs: m^3)
    into a Fortran-contiguous buffer, followed by BLAS DSYMM for M W (2 m^2 n FLOPs).
    """
    transposed = X.shape[0] > X.shape[1]
    W = X.T if transposed else X
    if not (W.flags.f_contiguous and W.dtype == np.float64):
        W = np.asfortranarray(W, dtype=np.float64)
    r = W.shape[0]
    # 1. Symmetric Gram A = W @ W.T (upper triangle only; lower triangle is zero-initialized by SciPy)
    A_upper = blas.dsyrk(1.0, W, trans=0, lower=0)
    # Mirror upper triangle into a Fortran-contiguous symmetric buffer (O(r^2), zero extra BLAS copy)
    A_full = np.empty((r, r), dtype=np.float64, order="F")
    np.add(A_upper, A_upper.T, out=A_full)
    A_full.flat[:: r + 1] *= 0.5
    # 2. Fused symmetric squaring: M_upper = c * (A_full @ A_full.T) + b * A_upper (half FLOPs: r^3)
    M_upper = blas.dsyrk(c, A_full, beta=b, c=A_upper, trans=0, lower=0, overwrite_c=1)
    M_upper.flat[:: r + 1] += a
    # 3. Symmetric matrix multiply out = M_upper @ W (returns F-contiguous array for next iteration)
    out = blas.dsymm(1.0, M_upper, W, side=0, lower=0)
    return out.T if transposed else out


def cubic_step_naive(X: np.ndarray, a: float = 1.5, b: float = -0.5) -> np.ndarray:
    transposed = X.shape[0] > X.shape[1]
    W = X.T if transposed else X
    A = W @ W.T
    M = b * A
    M.flat[:: M.shape[0] + 1] += a
    out = M @ W
    return out.T if transposed else out


def make_ill_conditioned_matrix(m: int, n: int, kappa: float, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Generate deterministic m x n matrix with log-spaced singular values in [1/kappa, 1] and exact polar factor."""
    rng = np.random.default_rng(seed)
    k = min(m, n)
    G1 = rng.standard_normal((m, k))
    G2 = rng.standard_normal((n, k))
    U, _ = np.linalg.qr(G1, mode="reduced")
    V, _ = np.linalg.qr(G2, mode="reduced")
    sigmas = np.geomspace(1.0, 1.0 / kappa, k)
    X = (U * sigmas) @ V.T
    polar_exact = U @ V.T
    return X, polar_exact


def _eval_polar_error(X: np.ndarray, polar_exact: np.ndarray) -> Tuple[float, float, float]:
    err = float(np.linalg.norm(X - polar_exact, ord=2))
    s = np.linalg.svd(X, compute_uv=False)
    return err, float(s[-1]), float(s[0])


def run_method_to_tol(
    method: str,
    X0: np.ndarray,
    polar_exact: np.ndarray,
    kappa: float,
    tol: float = 1e-2,
    max_iters: int = 30,
    fixed_iters: int | None = None,
) -> MethodResult:
    """Run specified orthogonalization method until spectral error <= tol (or fixed_iters)."""
    m, n = X0.shape
    schedule = (
        compute_polar_express_schedule(1.0 / kappa, max_steps=max_iters, target_err=tol * 0.1)
        if method == "PolarExpress-SYRK"
        else []
    )
    t0 = time.perf_counter()

    if method == "Exact SVD":
        U, _, Vt = np.linalg.svd(X0, full_matrices=False)
        X = U @ Vt
        wall_ms = (time.perf_counter() - t0) * 1000.0
        err, smin, smax = _eval_polar_error(X, polar_exact)
        # Standard Golub-Van Loan Golub-Kahan SVD FLOPs ~ 14*m*n^2 + 8*n^3 (for m>=n)
        r, c = max(m, n), min(m, n)
        svd_flops = 14 * r * c * c + 8 * c * c * c
        return MethodResult(method, kappa, (m, n), 1, err, smin, smax, svd_flops, wall_ms, err <= tol)

    X = X0.copy()
    flops = 0
    iters = 0

    if method == "PolarExpress-SYRK":
        limit = fixed_iters if fixed_iters is not None else len(schedule)
        for step in schedule[:limit]:
            X = quintic_step_syrk(X, step.a, step.b, step.c)
            flops += quintic_step_syrk_flops(m, n)
            iters += 1
            if fixed_iters is None and step.max_err <= tol:
                break
        # If fixed_iters exceeds schedule length, pad with Quintic NS
        while fixed_iters is not None and iters < fixed_iters:
            X = quintic_step_syrk(X, *NS5_COEFFS)
            flops += quintic_step_syrk_flops(m, n)
            iters += 1
    elif method == "Muon 5-Step Quintic":
        limit = fixed_iters if fixed_iters is not None else 5
        for _ in range(limit):
            X = quintic_step_naive(X, *MUON_COEFFS)
            flops += quintic_step_naive_flops(m, n)
            iters += 1
    elif method == "Cubic Newton-Schulz":
        limit = fixed_iters if fixed_iters is not None else max_iters
        # Track analytical scalar lower bound for stopping without extra SVD overhead inside loop
        s_lo = 1.0 / kappa
        for _ in range(limit):
            X = cubic_step_naive(X, *NS3_COEFFS[:2])
            flops += cubic_step_naive_flops(m, n)
            iters += 1
            s_lo = 1.5 * s_lo - 0.5 * (s_lo**3)
            if fixed_iters is None and abs(1.0 - s_lo) <= tol:
                break
    elif method == "Quintic Newton-Schulz":
        limit = fixed_iters if fixed_iters is not None else max_iters
        s_lo = 1.0 / kappa
        for _ in range(limit):
            X = quintic_step_naive(X, *NS5_COEFFS)
            flops += quintic_step_naive_flops(m, n)
            iters += 1
            s_lo = float(eval_odd_quintic(*NS5_COEFFS, s_lo))
            if fixed_iters is None and abs(1.0 - s_lo) <= tol:
                break
    else:
        raise ValueError(f"Unknown method: {method}")

    wall_ms = (time.perf_counter() - t0) * 1000.0
    err, smin, smax = _eval_polar_error(X, polar_exact)
    return MethodResult(method, kappa, (m, n), iters, err, smin, smax, flops, wall_ms, err <= tol)


def run_kappa_sweep(
    shape: Tuple[int, int] = (256, 256),
    kappas: Tuple[float, ...] = (10.0, 100.0, 1000.0, 10000.0),
    tol: float = 1e-2,
    seed: int = 42,
) -> Dict[float, Dict[str, MethodResult]]:
    """Run all methods across ill-conditioned matrices kappa in {10, 10^2, 10^3, 10^4}."""
    results: Dict[float, Dict[str, MethodResult]] = {}
    for i, kappa in enumerate(kappas):
        X0, polar_exact = make_ill_conditioned_matrix(shape[0], shape[1], kappa, seed=seed + i)
        results[kappa] = {
            "svd": run_method_to_tol("Exact SVD", X0, polar_exact, kappa, tol=tol),
            "cubic_ns": run_method_to_tol("Cubic Newton-Schulz", X0, polar_exact, kappa, tol=tol),
            "quintic_ns": run_method_to_tol("Quintic Newton-Schulz", X0, polar_exact, kappa, tol=tol),
            "muon_5": run_method_to_tol("Muon 5-Step Quintic", X0, polar_exact, kappa, tol=tol, fixed_iters=5),
            "polar_express": run_method_to_tol("PolarExpress-SYRK", X0, polar_exact, kappa, tol=tol),
        }
    return results


def run_wallclock_benchmark(
    n: int = 512, kappa: float = 1000.0, repeats: int = 5, seed: int = 77
) -> Dict[str, Tuple[float, float, int, int]]:
    """Wall-clock median latency (ms), spectral error, iters, and FLOPs on n x n matrix (kappa=10^3)."""
    X0, polar_exact = make_ill_conditioned_matrix(n, n, kappa, seed=seed)
    methods = [
        ("Exact SVD", None),
        ("Muon 5-Step Quintic", 5),
        ("Cubic Newton-Schulz", None),
        ("Quintic Newton-Schulz", None),
        ("PolarExpress-SYRK", None),
    ]
    out: Dict[str, Tuple[float, float, int, int]] = {}
    for name, fixed in methods:
        times = []
        last_res = None
        for _ in range(repeats):
            res = run_method_to_tol(name, X0, polar_exact, kappa, tol=1e-2, fixed_iters=fixed)
            times.append(res.wall_ms)
            last_res = res
        assert last_res is not None
        out[name] = (float(np.median(times)), last_res.spectral_error, last_res.iters, last_res.total_flops)
    return out


def main() -> None:
    print("=== PolarExpress-SYRK vs Baselines (256x256, target spectral error <= 1e-2) ===\n")
    sweep = run_kappa_sweep(shape=(256, 256), kappas=(10.0, 100.0, 1000.0, 10000.0), tol=1e-2)
    header = (
        f"{'kappa':>7} | {'Method':<22} | {'Iters':>5} | {'Spec Err':>10} | "
        f"{'SV Range':<17} | {'FLOPs (M)':>9} | {'Conv'}"
    )
    print(header)
    print("-" * len(header))
    for kappa, row in sweep.items():
        for key in ("polar_express", "muon_5", "quintic_ns", "cubic_ns", "svd"):
            r = row[key]
            sv_str = f"[{r.sv_min:.4f}, {r.sv_max:.4f}]"
            print(
                f"{kappa:7.0f} | {r.method:<22} | {r.iters:5d} | {r.spectral_error:10.3e} | "
                f"{sv_str:<17} | {r.total_flops/1e6:9.1f} | {'YES' if r.converged else 'NO'}"
            )
        print("-" * len(header))

    print("\n=== Wall-Clock Benchmark (512x512, kappa=1000, tol=1e-2, median of 5 runs) ===")
    wc = run_wallclock_benchmark(n=512, kappa=1000.0, repeats=5)
    muon_ms = wc["Muon 5-Step Quintic"][0]
    svd_ms = wc["Exact SVD"][0]
    for name, (ms, err, iters, flops) in wc.items():
        print(
            f"  {name:<22}: {ms:6.2f} ms | iters={iters:2d} | err={err:.3e} | "
            f"FLOPs={flops/1e9:5.2f}G | vs SVD={svd_ms/ms:5.2f}x | vs Muon={muon_ms/ms:4.2f}x"
        )


if __name__ == "__main__":
    main()
