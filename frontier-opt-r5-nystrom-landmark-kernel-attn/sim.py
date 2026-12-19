"""
Pivoted-Cholesky Nyström Kernel Attention with Iterative Moore-Penrose Pseudoinverse
(frontier-opt-r5-nystrom-landmark-kernel-attn)

Compares:
  1. Exact O(N^2 d) RBF Kernel Attention (materializes N x N kernel matrix)
  2. Uniform-Landmark Nyström Attention: K ~ C W^+ C^T  [O(N m d + m^3)]
  3. Pivoted-Cholesky Adaptive-Landmark Nyström Attention [O(N m d + N m^2 + m^3)]

Never materializes the N x N matrix in Nyström paths; uses GEMM-only iterative
Newton-Schulz Moore-Penrose pseudoinverse Z_{k+1} = Z_k (2 I - W Z_k).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Data & Kernel Generators (Realistic Multi-Cluster + Outlier/Needle Tokens)
# ---------------------------------------------------------------------------

def make_clustered_tokens(
    N: int,
    d: int = 64,
    n_clusters: int = 8,
    n_outliers: int = 12,
    seed: int = 20261218,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Generate realistic token representations X (N, d) and values V (N, d):
      - Majority of tokens lie in `n_clusters` tight semantic clusters
      - `n_outliers` rare "needle / attention-sink" tokens sit in distinct directions
    Returns (X, V, sigma) where sigma is the RBF bandwidth.
    """
    rng = np.random.default_rng(seed + N)
    centers = rng.standard_normal((n_clusters, d)) * 1.4
    n_bg = N - n_outliers
    assign = rng.integers(0, n_clusters, size=n_bg)
    X_bg = centers[assign] + rng.standard_normal((n_bg, d)) * 0.25

    # Place rare needle/outlier tokens at well-separated positions
    X_out = rng.standard_normal((n_outliers, d)) * 2.2
    X = np.vstack([X_bg, X_out])
    # Shuffle deterministically so uniform striding cannot cheat by position
    perm = rng.permutation(N)
    X = X[perm]
    V = rng.standard_normal((N, d))
    sigma = float(np.sqrt(d)) * 0.65
    return X, V, sigma


def rbf_kernel_matrix(X: np.ndarray, Y: np.ndarray, sigma: float) -> np.ndarray:
    """Compute RBF kernel block K(X, Y) = exp(-||x - y||^2 / (2 sigma^2))."""
    x2 = np.sum(X * X, axis=1, keepdims=True)
    y2 = np.sum(Y * Y, axis=1, keepdims=True).T
    sqdist = np.maximum(0.0, x2 + y2 - 2.0 * (X @ Y.T))
    return np.exp(-sqdist / (2.0 * sigma * sigma))


# ---------------------------------------------------------------------------
# 2. Iterative Moore-Penrose Pseudoinverse (GEMM-Only Newton-Schulz)
# ---------------------------------------------------------------------------

def iterative_moore_penrose_pinv(
    W: np.ndarray,
    tol: float = 1e-12,
    max_iters: int = 60,
    ridge: float = 1e-9,
    scale: bool = True,
) -> Tuple[np.ndarray, int, float]:
    """
    GEMM-only Newton-Schulz iteration for Moore-Penrose pseudoinverse W^+:
        Z_0 = W^T / ||W||_F^2   (guarantees 0 < sigma_max(W Z_0) <= 1)
        Z_{k+1} = Z_k (2 I - W Z_k)
    Converges quadratically: ||I - W Z_{k+1}|| <= ||I - W Z_k||^2 on range(W).
    """
    m = W.shape[0]
    I = np.eye(m, dtype=np.float64)
    W_reg = W + ridge * I if ridge > 0.0 else W
    if scale:
        frob2 = float(np.sum(W_reg * W_reg))
        Z = W_reg.T / max(frob2, 1e-30)
    else:
        Z = I.copy()

    resid = float("inf")
    iters = 0
    for k in range(1, max_iters + 1):
        iters = k
        WZ = W_reg @ Z
        # Moore-Penrose residual ||W Z W - W||_F / ||W||_F (works even for rank-deficient W!)
        diff = WZ @ W_reg - W_reg
        denom = max(float(np.linalg.norm(W_reg, ord="fro")), 1e-30)
        resid = float(np.linalg.norm(diff, ord="fro")) / denom
        if not np.isfinite(resid):
            return Z, iters, resid
        if resid < tol:
            break
        Z = Z @ (2.0 * I - WZ)
    return Z, iters, resid


# ---------------------------------------------------------------------------
# 3. Matrix-Free Pivoted-Cholesky Adaptive Landmark Selection
# ---------------------------------------------------------------------------

def pivoted_cholesky_landmarks(
    X: np.ndarray,
    sigma: float,
    m: int,
    min_pivot: float = 1e-12,
) -> Tuple[np.ndarray, List[float]]:
    """
    Matrix-free Pivoted Cholesky landmark selection in O(N m d + N m^2) time, O(N m) memory.
    Never materializes the N x N kernel matrix K!
    Returns (selected_indices, schur_trace_history).
    """
    N = X.shape[0]
    x2 = np.sum(X * X, axis=1)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)

    # RBF diagonal is identically K_{ii} = 1.0
    diag = np.ones(N, dtype=np.float64)
    L = np.zeros((N, m), dtype=np.float64)
    pivots: List[int] = []
    traces: List[float] = [float(np.sum(diag))]

    for t in range(m):
        p = int(np.argmax(diag))
        dp = float(diag[p])
        if dp <= min_pivot:
            break
        pivots.append(p)

        # Compute ONLY single column k_p = K(:, p) on the fly in O(N d)
        sqdist = np.maximum(0.0, x2 + x2[p] - 2.0 * (X @ X[p]))
        col = np.exp(-sqdist * inv_2s2)

        if t > 0:
            col = col - L[:, :t] @ L[p, :t]
        L[:, t] = col / np.sqrt(dp)
        diag = np.maximum(0.0, diag - L[:, t] * L[:, t])
        diag[p] = 0.0  # Exact pivot annihilation
        traces.append(float(np.sum(diag)))

    return np.array(pivots, dtype=np.int64), traces


# ---------------------------------------------------------------------------
# 4. Exact vs Uniform Nyström vs Pivoted-Cholesky Nyström Attention
# ---------------------------------------------------------------------------

def exact_kernel_attention(X: np.ndarray, V: np.ndarray, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact O(N^2 d) RBF kernel attention O = D^{-1} K V."""
    K = rbf_kernel_matrix(X, X, sigma)
    row_sum = np.maximum(np.sum(K, axis=1, keepdims=True), 1e-12)
    O = (K @ V) / row_sum
    return O, K


def nystrom_apply(
    X: np.ndarray,
    V: np.ndarray,
    sigma: float,
    landmarks: np.ndarray,
    ridge: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Applies Nyström kernel attention O = D^{-1} C W^+ C^T V in O(N m d + m^3)
    without ever materializing the N x N matrix K.
    """
    X_m = X[landmarks]
    C = rbf_kernel_matrix(X, X_m, sigma)        # (N, m)
    W = C[landmarks, :]                         # (m, m) symmetric PSD
    W_pinv, ns_iters, _ = iterative_moore_penrose_pinv(W, tol=1e-12, max_iters=60, ridge=ridge)

    # Row-sum normalization z = C (W^+ (C^T 1))
    ones = np.ones((X.shape[0], 1), dtype=np.float64)
    z = C @ (W_pinv @ (C.T @ ones))
    z = np.maximum(z, 1e-12)

    # Output numerator Y = C (W^+ (C^T V))
    Y = C @ (W_pinv @ (C.T @ V))
    O = Y / z
    return O, C, W_pinv, ns_iters


def nystrom_uniform_attention(
    X: np.ndarray, V: np.ndarray, sigma: float, m: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Uniformly strided landmark Nyström attention."""
    N = X.shape[0]
    landmarks = np.linspace(0, N - 1, num=m, dtype=np.int64)
    return nystrom_apply(X, V, sigma, landmarks)


def nystrom_pivoted_attention(
    X: np.ndarray, V: np.ndarray, sigma: float, m: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, List[float]]:
    """Pivoted-Cholesky adaptive-landmark Nyström attention."""
    landmarks, traces = pivoted_cholesky_landmarks(X, sigma, m)
    O, C, W_pinv, ns_iters = nystrom_apply(X, V, sigma, landmarks)
    return O, C, W_pinv, ns_iters, traces


# ---------------------------------------------------------------------------
# 5. Experiment A: Exact Rank-r PSD Recovery Test (rank(K) <= m)
# ---------------------------------------------------------------------------

def verify_exact_low_rank_recovery(N: int = 256, r: int = 16, seed: int = 42) -> float:
    """
    Constructs exact rank-r PSD matrix K = U U^T and verifies that
    Pivoted-Cholesky Nyström + iterative Moore-Penrose recovers K to < 1e-12.
    """
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((N, r))
    K = U @ U.T

    # Matrix-free pivoted Cholesky on K
    diag = np.diag(K).copy()
    L = np.zeros((N, r), dtype=np.float64)
    pivots: List[int] = []
    for t in range(r):
        p = int(np.argmax(diag))
        dp = float(diag[p])
        pivots.append(p)
        col = K[:, p].copy()
        if t > 0:
            col = col - L[:, :t] @ L[p, :t]
        L[:, t] = col / np.sqrt(dp)
        diag = np.maximum(0.0, diag - L[:, t] * L[:, t])
        diag[p] = 0.0

    idx = np.array(pivots, dtype=np.int64)
    C = K[:, idx]
    W = K[np.ix_(idx, idx)]
    W_pinv, _, _ = iterative_moore_penrose_pinv(W, tol=1e-13, max_iters=80, ridge=0.0)
    K_hat = C @ W_pinv @ C.T
    rel_frob = float(np.linalg.norm(K - K_hat, ord="fro") / np.linalg.norm(K, ord="fro"))
    return rel_frob


# ---------------------------------------------------------------------------
# 6. Experiment B & C: Accuracy vs m and Scaling Collapse across N = 512..8192
# ---------------------------------------------------------------------------

@dataclass
class AccuracyRow:
    m: int
    unif_k_err: float
    piv_k_err: float
    unif_out_err: float
    piv_out_err: float
    out_err_gain: float


@dataclass
class ScaleRow:
    N: int
    m: int
    asymp_ratio: float
    flop_ratio: float
    mem_ratio: float
    exact_mem_mb: float
    nyst_mem_mb: float
    exact_ms: float | None
    nyst_ms: float
    wall_speedup: float | None


def run_accuracy_vs_m(
    N: int = 1024, d: int = 64, m_list: Tuple[int, ...] = (8, 16, 24, 32, 64)
) -> Tuple[List[AccuracyRow], List[float]]:
    X, V, sigma = make_clustered_tokens(N, d=d)
    O_exact, K_exact = exact_kernel_attention(X, V, sigma)
    k_norm = float(np.linalg.norm(K_exact, ord="fro"))
    o_norm = float(np.linalg.norm(O_exact, ord="fro"))

    rows: List[AccuracyRow] = []
    last_traces: List[float] = []
    for m in m_list:
        O_u, C_u, Wp_u, _ = nystrom_uniform_attention(X, V, sigma, m)
        K_u = C_u @ Wp_u @ C_u.T
        u_k_err = float(np.linalg.norm(K_exact - K_u, ord="fro")) / k_norm
        u_o_err = float(np.linalg.norm(O_exact - O_u, ord="fro")) / o_norm

        O_p, C_p, Wp_p, _, traces = nystrom_pivoted_attention(X, V, sigma, m)
        K_p = C_p @ Wp_p @ C_p.T
        p_k_err = float(np.linalg.norm(K_exact - K_p, ord="fro")) / k_norm
        p_o_err = float(np.linalg.norm(O_exact - O_p, ord="fro")) / o_norm
        last_traces = traces

        rows.append(
            AccuracyRow(
                m=m,
                unif_k_err=u_k_err,
                piv_k_err=p_k_err,
                unif_out_err=u_o_err,
                piv_out_err=p_o_err,
                out_err_gain=u_o_err / max(p_o_err, 1e-15),
            )
        )
    return rows, last_traces


def analytical_exact_flops(N: int, d: int) -> float:
    """Exact RBF attention FLOPs: 2 N^2 d (pairwise dist) + 2 N^2 d (K @ V)."""
    return 4.0 * float(N) * float(N) * float(d)


def analytical_nystrom_flops(N: int, m: int, d: int, ns_iters: int = 25) -> float:
    """Nyström attention FLOPs: 4 N m d (C build + C @ (W^+ C^T V)) + 2 m^2 d + 4 K m^3."""
    Nf, mf, df = float(N), float(m), float(d)
    return 4.0 * Nf * mf * df + 2.0 * mf * mf * df + 4.0 * float(ns_iters) * (mf ** 3)


def run_scaling_benchmark(
    N_list: Tuple[int, ...] = (512, 1024, 2048, 4096, 8192),
    m: int = 64,
    d: int = 64,
    max_exact_N: int = 4096,
) -> List[ScaleRow]:
    # Warm-up BLAS
    Xw, Vw, sw = make_clustered_tokens(256, d=d)
    _ = exact_kernel_attention(Xw, Vw, sw)
    _ = nystrom_pivoted_attention(Xw, Vw, sw, m=16)

    rows: List[ScaleRow] = []
    for N in N_list:
        X, V, sigma = make_clustered_tokens(N, d=d)

        t0 = time.perf_counter()
        _, _, _, ns_iters, _ = nystrom_pivoted_attention(X, V, sigma, m)
        nyst_ms = (time.perf_counter() - t0) * 1e3

        exact_ms: float | None = None
        wall_speedup: float | None = None
        if N <= max_exact_N:
            t0 = time.perf_counter()
            _ = exact_kernel_attention(X, V, sigma)
            exact_ms = (time.perf_counter() - t0) * 1e3
            wall_speedup = exact_ms / max(nyst_ms, 1e-6)

        exact_bytes = 8 * N * N
        nyst_bytes = 8 * (N * m + m * m)
        rows.append(
            ScaleRow(
                N=N,
                m=m,
                asymp_ratio=N / float(m),
                flop_ratio=analytical_exact_flops(N, d) / analytical_nystrom_flops(N, m, d, ns_iters),
                mem_ratio=exact_bytes / float(nyst_bytes),
                exact_mem_mb=exact_bytes / (1024.0 ** 2),
                nyst_mem_mb=nyst_bytes / (1024.0 ** 2),
                exact_ms=exact_ms,
                nyst_ms=nyst_ms,
                wall_speedup=wall_speedup,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 7. Graveyard Diagnostic Probes
# ---------------------------------------------------------------------------

def probe_unscaled_pinv_divergence() -> Dict[float, bool]:
    """Unscaled Z_{k+1} = Z_k (2 I - W Z_k) with Z_0 = I diverges when sigma_max(W) >= 2.0."""
    out: Dict[float, bool] = {}
    with np.errstate(over="ignore", invalid="ignore"):
        for s_max in (0.5, 1.5, 1.9, 2.05, 4.0):
            W = np.diag([0.5, s_max])
            _, _, resid = iterative_moore_penrose_pinv(W, tol=1e-12, max_iters=25, ridge=0.0, scale=False)
            out[s_max] = (not np.isfinite(resid)) or (resid > 1e-3)
    return out


def probe_pinv_truncation(m: int = 32) -> Dict[int, float]:
    """Shows pseudoinverse relative error vs Newton-Schulz iteration budget K."""
    X, _, sigma = make_clustered_tokens(256, d=32)
    piv, _ = pivoted_cholesky_landmarks(X, sigma, m)
    W = rbf_kernel_matrix(X[piv], X[piv], sigma)
    exact_pinv = np.linalg.pinv(W + 1e-8 * np.eye(m))
    denom = float(np.linalg.norm(exact_pinv, ord="fro"))
    errs: Dict[int, float] = {}
    for k in (4, 8, 12, 20, 35):
        Z, _, _ = iterative_moore_penrose_pinv(W, tol=0.0, max_iters=k, ridge=1e-8)
        errs[k] = float(np.linalg.norm(exact_pinv - Z, ord="fro")) / denom
    return errs


def print_report(
    low_rank_err: float,
    acc_rows: List[AccuracyRow],
    scale_rows: List[ScaleRow],
) -> None:
    print(f"Exact Rank-16 PSD Recovery Relative Frobenius Error (N=256, m=16): {low_rank_err:.2e}\n")
    print("Accuracy vs Landmark Count m (N=1024, d=64, 8 clusters + 12 needle outliers):")
    print(f"{'m':>4} | {'Unif_K_Err':>11} {'Piv_K_Err':>11} | {'Unif_O_Err':>11} {'Piv_O_Err':>11} | {'Err_Reduction':>13}")
    print("-" * 74)
    for r in acc_rows:
        print(
            f"{r.m:>4} | {r.unif_k_err:>11.3e} {r.piv_k_err:>11.3e} | "
            f"{r.unif_out_err:>11.3e} {r.piv_out_err:>11.3e} | {r.out_err_gain:>12.1f}x"
        )

    print("\nScaling Collapse (m=64, d=64, N=512..8192):")
    print(
        f"{'N':>5} | {'N/m':>6} {'FLOP_x':>8} {'Mem_x':>8} | "
        f"{'ExactMem':>10} {'NystMem':>9} | {'Exact_ms':>9} {'Nyst_ms':>8} {'Wall_x':>7}"
    )
    print("-" * 86)
    for r in scale_rows:
        em = f"{r.exact_ms:8.1f}ms" if r.exact_ms is not None else "  skipped"
        ws = f"{r.wall_speedup:6.1f}x" if r.wall_speedup is not None else "    N/A"
        print(
            f"{r.N:>5} | {r.asymp_ratio:>5.0f}x {r.flop_ratio:>7.1f}x {r.mem_ratio:>7.1f}x | "
            f"{r.exact_mem_mb:>7.2f} MB {r.nyst_mem_mb:>6.2f} MB | {em:>9} {r.nyst_ms:>7.1f}ms {ws:>7}"
        )


if __name__ == "__main__":
    lr_err = verify_exact_low_rank_recovery()
    acc, _ = run_accuracy_vs_m()
    scale = run_scaling_benchmark()
    print_report(lr_err, acc, scale)
    print("\nUnscaled NS Pinv Divergence (sigma_max -> diverged):", probe_unscaled_pinv_divergence())
    print("NS Pinv Truncation Error (m=32, K -> rel_err):",
          {k: f"{v:.2e}" for k, v in probe_pinv_truncation(32).items()})
