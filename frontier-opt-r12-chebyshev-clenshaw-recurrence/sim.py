#!/usr/bin/env python3
"""
Clenshaw 3-Term Recurrence for Chebyshev Polynomials & Spectral GNN Filters (ChebNet).

Demonstrates:
1. Scalar polynomial evaluation sum_{k=0}^n c_k T_k(x):
   (a) Naive monomial conversion (T_k -> power basis + Horner): catastrophic float64
       cancellation blowup at n = 40..60 due to ~2^n / ~10^{17} alternating coefficients.
   (b) Naive O(n^2) per-term Chebyshev recomputation (tracks op counts).
   (c) Forward 3-term Chebyshev summation (O(n) flops, O(n) basis array).
   (d) Backward Clenshaw recurrence (O(n) flops = exact n mults, O(1) 2-register workspace).
2. Matrix-Vector ChebNet spectral graph filter Y = sum_{k=0}^K theta_k T_k(L_tilde) X:
   - Exact O(N^3) dense Laplacian eigendecomposition oracle.
   - O(K |E| F) sparse matrix-vector Clenshaw filter with exact K SpMMs and 2 extra buffers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Scalar Chebyshev & Clenshaw Implementations
# ---------------------------------------------------------------------------

def cheb_trig_oracle(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Reference evaluation via T_k(x) = cos(k * arccos(x)) on [-1, 1]."""
    theta = np.arccos(np.clip(x, -1.0, 1.0))
    ks = np.arange(len(coeffs), dtype=np.float64)[:, None]
    return np.sum(coeffs[:, None] * np.cos(ks * theta[None, :]), axis=0)


def cheb_forward_eval(coeffs: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Forward 3-term Chebyshev summation with full basis storage.
    Returns (values, mult_ops_per_point, workspace_slots).
    """
    n = len(coeffs) - 1
    if n < 0:
        return np.zeros_like(x, dtype=np.float64), 0, 0
    basis = np.empty((n + 1, len(x)), dtype=np.float64)
    basis[0] = 1.0
    if n >= 1:
        basis[1] = x
    mults = 0
    for k in range(2, n + 1):
        basis[k] = 2.0 * x * basis[k - 1] - basis[k - 2]
        mults += 1
    out = np.zeros_like(x, dtype=np.float64)
    for k in range(n + 1):
        out += coeffs[k] * basis[k]
        mults += 1
    return out, mults, n + 1


def cheb_naive_recompute_eval(coeffs: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, int]:
    """Naive O(n^2) evaluation: recomputes each T_k(x) from scratch."""
    n = len(coeffs) - 1
    out = np.zeros_like(x, dtype=np.float64)
    mults = 0
    for k in range(n + 1):
        if k == 0:
            tk = np.ones_like(x, dtype=np.float64)
        elif k == 1:
            tk = x.copy()
        else:
            t_prev2 = np.ones_like(x, dtype=np.float64)
            t_prev1 = x.copy()
            for _ in range(2, k + 1):
                tk = 2.0 * x * t_prev1 - t_prev2
                t_prev2, t_prev1 = t_prev1, tk
                mults += 1
        out += coeffs[k] * tk
        mults += 1
    return out, mults


def cheb_clenshaw_eval(coeffs: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Backward Clenshaw 3-term recurrence in exact n mults and O(1) workspace (2 registers).
    Returns (values, mult_ops_per_point, workspace_slots).
    """
    n = len(coeffs) - 1
    if n < 0:
        return np.zeros_like(x, dtype=np.float64), 0, 0
    if n == 0:
        return np.full_like(x, coeffs[0], dtype=np.float64), 0, 2

    two_x = 2.0 * x
    # First step k = n has b_{n+1} = b_{n+2} = 0, so b_n = c_n directly (0 mults)
    b1 = np.full_like(x, coeffs[n], dtype=np.float64)
    b2 = np.zeros_like(x, dtype=np.float64)
    mults = 0
    for k in range(n - 1, 0, -1):
        b_new = coeffs[k] + two_x * b1 - b2
        b2 = b1
        b1 = b_new
        mults += 1
    out = coeffs[0] + x * b1 - b2
    mults += 1
    return out, mults, 2


def cheb_to_monomial_coeffs(coeffs: np.ndarray) -> np.ndarray:
    """Convert Chebyshev series sum c_k T_k(x) to power basis sum a_j x^j in float64."""
    n = len(coeffs) - 1
    if n < 0:
        return np.zeros(1, dtype=np.float64)
    t_prev2 = np.zeros(n + 1, dtype=np.float64)
    t_prev1 = np.zeros(n + 1, dtype=np.float64)
    t_prev2[0] = 1.0
    mono = coeffs[0] * t_prev2
    if n >= 1:
        t_prev1[1] = 1.0
        mono = mono + coeffs[1] * t_prev1
    for k in range(2, n + 1):
        t_cur = np.zeros(n + 1, dtype=np.float64)
        t_cur[1:] = 2.0 * t_prev1[:-1]
        t_cur -= t_prev2
        mono = mono + coeffs[k] * t_cur
        t_prev2, t_prev1 = t_prev1, t_cur
    return mono


def horner_eval(mono_coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate power-basis polynomial sum a_j x^j via Horner's method."""
    acc = np.zeros_like(x, dtype=np.float64)
    for a in mono_coeffs[::-1]:
        acc = acc * x + a
    return acc


def cheb_monomial_eval(coeffs: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, float]:
    """Convert to monomial basis and evaluate with Horner; returns (vals, max_abs_coeff)."""
    mono = cheb_to_monomial_coeffs(coeffs)
    return horner_eval(mono, x), float(np.max(np.abs(mono)))


# ---------------------------------------------------------------------------
# 2. Sparse Graph & ChebNet Spectral Filter Benchmark
# ---------------------------------------------------------------------------

@dataclass
class CSRMatrix:
    """Lightweight deterministic CSR sparse matrix (zero external deps beyond NumPy)."""
    n: int
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray

    @property
    def nnz(self) -> int:
        return int(len(self.data))

    def matmul(self, X: np.ndarray) -> np.ndarray:
        """Compute Y = A @ X for dense X of shape (n, F) in O(nnz * F) ops."""
        rows = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(self.indptr))
        contrib = self.data[:, None] * X[self.indices]
        out = np.zeros_like(X, dtype=np.float64)
        np.add.at(out, rows, contrib)
        return out


def build_sparse_graph_laplacian(n_nodes: int = 600, avg_deg: int = 8, seed: int = 42) -> Tuple[CSRMatrix, np.ndarray]:
    """Build a connected sparse symmetric graph (ring + random chords) and return
    both CSR and dense forms of the rescaled normalized Laplacian L_tilde = L - I
    whose eigenvalues lie strictly in [-1, 1].
    """
    rng = np.random.default_rng(seed)
    adj_sets: List[set] = [set() for _ in range(n_nodes)]
    for i in range(n_nodes):
        j = (i + 1) % n_nodes
        adj_sets[i].add(j)
        adj_sets[j].add(i)
    target_edges = (n_nodes * avg_deg) // 2
    current_edges = n_nodes
    while current_edges < target_edges:
        u = int(rng.integers(0, n_nodes))
        v = int(rng.integers(0, n_nodes))
        if u != v and v not in adj_sets[u]:
            adj_sets[u].add(v)
            adj_sets[v].add(u)
            current_edges += 1

    deg = np.array([len(s) for s in adj_sets], dtype=np.float64)
    inv_sqrt_deg = 1.0 / np.sqrt(deg)

    indptr = [0]
    indices: List[int] = []
    data: List[float] = []
    dense = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for u in range(n_nodes):
        for v in sorted(adj_sets[u]):
            val = -inv_sqrt_deg[u] * inv_sqrt_deg[v]
            indices.append(v)
            data.append(val)
            dense[u, v] = val
        indptr.append(len(indices))

    csr = CSRMatrix(
        n=n_nodes,
        indptr=np.array(indptr, dtype=np.int64),
        indices=np.array(indices, dtype=np.int64),
        data=np.array(data, dtype=np.float64),
    )
    return csr, dense


def chebnet_eigendecomp_filter(L_dense: np.ndarray, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Exact O(N^3) spectral graph filter via dense eigendecomposition."""
    eigvals, U = np.linalg.eigh(L_dense)
    g_lam, _, _ = cheb_clenshaw_eval(theta, eigvals)
    return U @ (g_lam[:, None] * (U.T @ X))


def chebnet_clenshaw_filter(L_csr: CSRMatrix, X: np.ndarray, theta: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Matrix-vector backward Clenshaw ChebNet filter in exact K SpMMs and 2 extra buffers.
    Returns (Y, spmm_count, extra_matrix_buffers).
    """
    K = len(theta) - 1
    if K < 0:
        return np.zeros_like(X, dtype=np.float64), 0, 0
    if K == 0:
        return theta[0] * X, 0, 2

    # First step k = K has B_{K+1} = B_{K+2} = 0, so B_K = theta[K] * X (0 SpMMs)
    B1 = theta[K] * X
    B2 = np.zeros_like(X, dtype=np.float64)
    spmm_count = 0
    for k in range(K - 1, 0, -1):
        LB1 = L_csr.matmul(B1)
        spmm_count += 1
        B_new = theta[k] * X + 2.0 * LB1 - B2
        B2 = B1
        B1 = B_new
    Y = theta[0] * X + L_csr.matmul(B1) - B2
    spmm_count += 1
    return Y, spmm_count, 2


def run_benchmarks() -> Dict[str, object]:
    """Execute scalar stability, op-count, and ChebNet spectral filter benchmarks."""
    rng = np.random.default_rng(2026)
    x_grid = np.linspace(-1.0, 1.0, 1001)

    scalar_rows = []
    for deg in [10, 20, 30, 40, 50, 60]:
        ks = np.arange(deg + 1, dtype=np.float64)
        coeffs = ((-1.0) ** ks) / (1.0 + 0.15 * ks)
        oracle = cheb_trig_oracle(coeffs, x_grid)
        y_clen, clen_mults, clen_ws = cheb_clenshaw_eval(coeffs, x_grid)
        y_fwd, fwd_mults, fwd_ws = cheb_forward_eval(coeffs, x_grid)
        y_naive, naive_mults = cheb_naive_recompute_eval(coeffs, x_grid)
        y_mono, max_mono_coeff = cheb_monomial_eval(coeffs, x_grid)

        err_clen = float(np.max(np.abs(y_clen - oracle)))
        err_fwd = float(np.max(np.abs(y_fwd - oracle)))
        err_clen_vs_fwd = float(np.max(np.abs(y_clen - y_fwd)))
        err_naive = float(np.max(np.abs(y_naive - oracle)))
        err_mono = float(np.max(np.abs(y_mono - oracle)))
        stability_ratio = err_mono / max(err_clen, 1e-16)

        scalar_rows.append({
            "deg": deg,
            "err_clen": err_clen,
            "err_fwd": err_fwd,
            "err_clen_vs_fwd": err_clen_vs_fwd,
            "err_naive": err_naive,
            "err_mono": err_mono,
            "max_mono_coeff": max_mono_coeff,
            "stability_ratio": stability_ratio,
            "clen_mults": clen_mults,
            "fwd_mults": fwd_mults,
            "naive_mults": naive_mults,
            "clen_ws": clen_ws,
            "fwd_ws": fwd_ws,
        })

    N = 600
    avg_deg = 8
    F = 16
    K = 15
    L_csr, L_dense = build_sparse_graph_laplacian(n_nodes=N, avg_deg=avg_deg, seed=42)
    X = rng.standard_normal((N, F))
    ks = np.arange(K + 1, dtype=np.float64)
    theta = np.exp(-0.25 * ks) * np.cos(0.6 * ks)

    t0 = time.perf_counter()
    Y_eig = chebnet_eigendecomp_filter(L_dense, X, theta)
    t_eig = time.perf_counter() - t0

    _ = chebnet_clenshaw_filter(L_csr, X, theta)
    t1 = time.perf_counter()
    Y_clen, spmm_count, extra_bufs = chebnet_clenshaw_filter(L_csr, X, theta)
    t_clen = time.perf_counter() - t1

    chebnet_max_err = float(np.max(np.abs(Y_clen - Y_eig)))
    chebnet_speedup = t_eig / max(t_clen, 1e-9)

    return {
        "scalar_rows": scalar_rows,
        "chebnet": {
            "N": N,
            "nnz": L_csr.nnz,
            "F": F,
            "K": K,
            "t_eig_ms": t_eig * 1000.0,
            "t_clen_ms": t_clen * 1000.0,
            "speedup": chebnet_speedup,
            "max_err": chebnet_max_err,
            "spmm_count": spmm_count,
            "extra_bufs": extra_bufs,
        },
    }


def main() -> None:
    res = run_benchmarks()
    print("=== Scalar Chebyshev Evaluation: Clenshaw vs Forward vs Naive vs Monomial ===")
    header = (
        f"{'Deg':>4} | {'Clenshaw Err':>12} | {'Fwd Err':>10} | {'Monomial Err':>12} | "
        f"{'Max |a_j|':>11} | {'Stab Gain':>11} | {'Clen/Naive Ops':>14} | {'WS (Clen/Fwd)':>13}"
    )
    print(header)
    print("-" * len(header))
    for r in res["scalar_rows"]:
        print(
            f"{r['deg']:>4d} | {r['err_clen']:>12.3e} | {r['err_fwd']:>10.3e} | "
            f"{r['err_mono']:>12.3e} | {r['max_mono_coeff']:>11.3e} | "
            f"{r['stability_ratio']:>10.2e}x | {r['clen_mults']:>4d} / {r['naive_mults']:<7d} | "
            f"{r['clen_ws']:>4d} / {r['fwd_ws']:<6d}"
        )

    c = res["chebnet"]
    print("\n=== ChebNet Spectral Graph Filter: O(K |E| F) Clenshaw vs O(N^3) Eigendecomposition ===")
    print(
        f"Graph: N={c['N']}, nnz(|E|)={c['nnz']}, F={c['F']}, K={c['K']} | "
        f"Eigendecomp: {c['t_eig_ms']:.2f} ms | Clenshaw-SpMM: {c['t_clen_ms']:.2f} ms | "
        f"Speedup: {c['speedup']:.2f}x | Max |Y_clen - Y_eig|: {c['max_err']:.3e} | "
        f"SpMMs: {c['spmm_count']} | Extra Buffers: {c['extra_bufs']}"
    )


if __name__ == "__main__":
    main()
