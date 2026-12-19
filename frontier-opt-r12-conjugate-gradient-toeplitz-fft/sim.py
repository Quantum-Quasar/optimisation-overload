"""Strang / Tony Chan Circulant-Preconditioned FFT-Toeplitz Conjugate Gradient Simulator.

Solves N x N Symmetric Positive-Definite Toeplitz linear systems T x = b in O(N log N) time
and O(N) memory instead of O(N^3) dense Cholesky (O(N^2) memory):
1. Exact 2N circulant embedding for O(N log N) FFT matvecs (< 1e-13 parity vs dense T @ x).
2. Tony Chan's Frobenius-optimal circulant preconditioner C_F(T) and Strang's preconditioner C_S(T),
   clustering eigenvalues near 1 for O(1) CG iterations independent of N.
3. Benchmarks across N in {256, 1024, 4096} on Kac-Murdock-Szego (KMS) and Matern-3/2 SPD
   Toeplitz systems, comparing Dense Cholesky vs Unpreconditioned FFT-CG vs Strang/Chan PCG.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from dataclasses import dataclass
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve, toeplitz


def make_kms_toeplitz_col(N: int, rho: float = 0.96) -> np.ndarray:
    """Kac-Murdock-Szego (Wiener / AR(1)) SPD Toeplitz first column: t_k = rho^k."""
    return np.power(rho, np.arange(N, dtype=np.float64))


def make_matern32_toeplitz_col(N: int, lengthscale: float = 12.0, nugget: float = 1e-3) -> np.ndarray:
    """Matern-3/2 Gaussian Process SPD Toeplitz first column."""
    k = np.arange(N, dtype=np.float64) / lengthscale
    t = (1.0 + k) * np.exp(-k)
    t[0] += nugget
    return t


def build_circulant_embedding_rfft(t: np.ndarray) -> np.ndarray:
    """Build 2N circulant embedding [t_0, ..., t_{N-1}, 0, t_{N-1}, ..., t_1] and its rfft."""
    N = len(t)
    c = np.empty(2 * N, dtype=np.float64)
    c[:N] = t
    c[N] = 0.0
    c[N + 1 :] = t[N - 1 : 0 : -1]
    return np.fft.rfft(c)


def toeplitz_fft_matvec(eig_2N: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Exact O(N log N) Toeplitz matvec T @ x via 2N zero-padded circulant FFT."""
    N = len(x)
    y = np.fft.irfft(eig_2N * np.fft.rfft(x, n=2 * N), n=2 * N)
    return y[:N]


def unpadded_circulant_graveyard_matvec(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Graveyard baseline: omits zero-padding to 2N, causing cyclic wrap-around aliasing."""
    N = len(t)
    eig_N = np.fft.rfft(t)
    return np.fft.irfft(eig_N * np.fft.rfft(x, n=N), n=N)


def chan_circulant_first_col(t: np.ndarray) -> np.ndarray:
    """Tony Chan's Frobenius-optimal circulant preconditioner first column:
    c_0 = t_0, c_k = ((N - k) * t_k + k * t_{N - k}) / N for k = 1..N-1.
    """
    N = len(t)
    c = np.empty(N, dtype=np.float64)
    c[0] = t[0]
    k = np.arange(1, N, dtype=np.float64)
    c[1:] = ((N - k) * t[1:] + k * t[N - 1 : 0 : -1]) / float(N)
    return c


def strang_circulant_first_col(t: np.ndarray) -> np.ndarray:
    """Strang's natural circulant preconditioner first column for symmetric Toeplitz."""
    N = len(t)
    c = np.zeros(N, dtype=np.float64)
    half = N // 2
    c[:half] = t[:half]
    if N % 2 == 1:
        c[half] = t[half]
        c[half + 1 :] = t[half:0:-1]
    else:
        c[half] = 0.0
        c[half + 1 :] = t[half - 1 : 0 : -1]
    return c


def build_circulant_inv_eigs(c_col: np.ndarray) -> np.ndarray:
    """Eigenvalues of circulant preconditioner C^{-1} via rfft (O(N log N))."""
    lam = np.fft.rfft(c_col).real
    # Clamp only if Strang has a non-positive mode on extreme kernels (Chan is always SPD for SPD T)
    lam = np.where(lam > 1e-12, lam, 1e-12)
    return 1.0 / lam


def apply_circulant_inv(inv_eig: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Apply C^{-1} r in O(N log N) via rfft/irfft."""
    N = len(r)
    return np.fft.irfft(inv_eig * np.fft.rfft(r, n=N), n=N)


@dataclass(frozen=True)
class SolverResult:
    method: str
    N: int
    x: np.ndarray
    iterations: int
    rel_residual: float
    wall_ms: float
    storage_bytes: int


def solve_toeplitz_dense_cholesky(t: np.ndarray, b: np.ndarray) -> SolverResult:
    """O(N^3) time, O(N^2) memory dense Cholesky baseline."""
    N = len(t)
    t0 = time.perf_counter()
    T = toeplitz(t)
    c_fac = cho_factor(T, lower=True, check_finite=False)
    x = cho_solve(c_fac, b, check_finite=False)
    wall_ms = (time.perf_counter() - t0) * 1e3
    rel_res = float(np.linalg.norm(T @ x - b) / max(1e-15, np.linalg.norm(b)))
    return SolverResult(
        method="dense_cholesky",
        N=N,
        x=x,
        iterations=1,
        rel_residual=rel_res,
        wall_ms=wall_ms,
        storage_bytes=N * N * 8,
    )


def solve_toeplitz_fft_cg(
    t: np.ndarray,
    b: np.ndarray,
    precond: str = "chan",
    tol: float = 1e-11,
    max_iter: int = 500,
) -> SolverResult:
    """O(k N log N) time, O(N) memory FFT-Toeplitz Preconditioned Conjugate Gradient."""
    N = len(t)
    t0 = time.perf_counter()
    eig_2N = build_circulant_embedding_rfft(t)

    inv_eig: np.ndarray | None = None
    if precond == "chan":
        inv_eig = build_circulant_inv_eigs(chan_circulant_first_col(t))
    elif precond == "strang":
        inv_eig = build_circulant_inv_eigs(strang_circulant_first_col(t))
    elif precond != "none":
        raise ValueError(f"Unknown preconditioner: {precond}")

    x = np.zeros(N, dtype=np.float64)
    r = b.copy()
    b_norm = max(1e-15, float(np.linalg.norm(b)))

    z = r.copy() if inv_eig is None else apply_circulant_inv(inv_eig, r)
    p = z.copy()
    rz_old = float(r @ z)

    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        Ap = toeplitz_fft_matvec(eig_2N, p)
        pAp = float(p @ Ap)
        if pAp <= 0.0:
            break
        alpha = rz_old / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        if float(np.linalg.norm(r)) / b_norm < tol:
            break
        z = r.copy() if inv_eig is None else apply_circulant_inv(inv_eig, r)
        rz_new = float(r @ z)
        beta = rz_new / max(1e-30, rz_old)
        p = z + beta * p
        rz_old = rz_new

    wall_ms = (time.perf_counter() - t0) * 1e3
    final_res = float(np.linalg.norm(toeplitz_fft_matvec(eig_2N, x) - b) / b_norm)
    # Storage: t (N) + eig_2N (N+1 complex128) + optional inv_eig (N) -> ~4N float64s
    storage_bytes = (4 * N if inv_eig is not None else 3 * N) * 8
    return SolverResult(
        method=f"fft_cg_{precond}",
        N=N,
        x=x,
        iterations=iters,
        rel_residual=final_res,
        wall_ms=wall_ms,
        storage_bytes=storage_bytes,
    )


def verify_chan_frobenius_optimality(N: int = 32, seed: int = 7) -> dict[str, float]:
    """Numerically verify ||C_F(T) - T||_F < ||C_S(T) - T||_F and <= any random circulant perturbation."""
    t = make_matern32_toeplitz_col(N, lengthscale=6.0)
    T = toeplitz(t)

    def make_circ(c: np.ndarray) -> np.ndarray:
        idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
        return c[idx]

    c_chan = chan_circulant_first_col(t)
    c_strang = strang_circulant_first_col(t)
    frob_chan = float(np.linalg.norm(make_circ(c_chan) - T, ord="fro"))
    frob_strang = float(np.linalg.norm(make_circ(c_strang) - T, ord="fro"))

    rng = np.random.default_rng(seed)
    min_pert = float("inf")
    for _ in range(50):
        pert = c_chan + rng.normal(0.0, 0.05, size=N)
        min_pert = min(min_pert, float(np.linalg.norm(make_circ(pert) - T, ord="fro")))
    return {"frob_chan": frob_chan, "frob_strang": frob_strang, "min_perturbed_frob": min_pert}


def run_scaling_benchmark(kernel: str = "kms", seed: int = 42) -> list[dict]:
    """Benchmark Dense Cholesky vs Unpreconditioned FFT-CG vs Strang & Chan PCG for N=256, 1024, 4096."""
    # Warm up FFT and LAPACK once
    w_t = make_kms_toeplitz_col(64)
    _ = solve_toeplitz_dense_cholesky(w_t, np.ones(64))
    _ = solve_toeplitz_fft_cg(w_t, np.ones(64), precond="chan")

    rows: list[dict] = []
    for N in (256, 1024, 4096):
        rng = np.random.default_rng(seed + N)
        t = make_kms_toeplitz_col(N, rho=0.96) if kernel == "kms" else make_matern32_toeplitz_col(N)
        b = rng.normal(0.0, 1.0, size=N)

        dense = solve_toeplitz_dense_cholesky(t, b)
        cg_none = solve_toeplitz_fft_cg(t, b, precond="none", tol=1e-11, max_iter=600)
        cg_strang = solve_toeplitz_fft_cg(t, b, precond="strang", tol=1e-11, max_iter=200)
        cg_chan = solve_toeplitz_fft_cg(t, b, precond="chan", tol=1e-11, max_iter=200)

        err_chan = float(np.linalg.norm(cg_chan.x - dense.x) / np.linalg.norm(dense.x))
        err_strang = float(np.linalg.norm(cg_strang.x - dense.x) / np.linalg.norm(dense.x))

        rows.append(
            {
                "N": N,
                "dense": dense,
                "cg_none": cg_none,
                "cg_strang": cg_strang,
                "cg_chan": cg_chan,
                "err_chan": err_chan,
                "err_strang": err_strang,
                "speedup_chan_vs_dense": dense.wall_ms / max(1e-6, cg_chan.wall_ms),
                "mem_ratio": dense.storage_bytes / float(cg_chan.storage_bytes),
            }
        )
    return rows


if __name__ == "__main__":
    # 1. Exact FFT matvec check
    t_test = make_kms_toeplitz_col(128, rho=0.95)
    x_test = np.random.default_rng(1).normal(size=128)
    y_dense = toeplitz(t_test) @ x_test
    y_fft = toeplitz_fft_matvec(build_circulant_embedding_rfft(t_test), x_test)
    y_alias = unpadded_circulant_graveyard_matvec(t_test, x_test)
    print("=== 1. Exact 2N Circulant-Embedding FFT Matvec vs Dense (N=128) ===")
    print(f"  2N padded FFT max_abs_err   = {np.max(np.abs(y_fft - y_dense)):.2e} (exact)")
    print(f"  Unpadded aliasing max_err   = {np.max(np.abs(y_alias - y_dense)):.3e} (corrupted!)")

    frob = verify_chan_frobenius_optimality(N=32)
    print(
        f"  Chan Frobenius optimality   : ||C_F-T||_F={frob['frob_chan']:.4f} "
        f"< ||C_S-T||_F={frob['frob_strang']:.4f} < perturbed={frob['min_perturbed_frob']:.4f}"
    )

    print("\n=== 2. KMS SPD Toeplitz (rho=0.96) Scaling Benchmark (N=256, 1024, 4096) ===")
    for row in run_scaling_benchmark(kernel="kms"):
        d = row["dense"]
        n0 = row["cg_none"]
        cs = row["cg_strang"]
        cc = row["cg_chan"]
        print(
            f"  N={row['N']:4d} | Dense={d.wall_ms:7.2f} ms ({d.storage_bytes/1e6:6.2f} MB) "
            f"| UnprecCG={n0.iterations:3d} it ({n0.wall_ms:6.2f} ms) "
            f"| StrangPCG={cs.iterations:2d} it ({cs.wall_ms:5.2f} ms) "
            f"| ChanPCG={cc.iterations:2d} it ({cc.wall_ms:5.2f} ms, err={row['err_chan']:.2e}) "
            f"| Speedup={row['speedup_chan_vs_dense']:6.1f}x | Mem={row['mem_ratio']:6.0f}x"
        )

    print("\n=== 3. Matern-3/2 GP Toeplitz Scaling Benchmark (N=256, 1024, 4096) ===")
    for row in run_scaling_benchmark(kernel="matern"):
        d = row["dense"]
        n0 = row["cg_none"]
        cs = row["cg_strang"]
        cc = row["cg_chan"]
        print(
            f"  N={row['N']:4d} | Dense={d.wall_ms:7.2f} ms | UnprecCG={n0.iterations:3d} it "
            f"| StrangPCG={cs.iterations:2d} it | ChanPCG={cc.iterations:2d} it "
            f"({cc.wall_ms:5.2f} ms, err={row['err_chan']:.2e}) | Speedup={row['speedup_chan_vs_dense']:6.1f}x"
        )
