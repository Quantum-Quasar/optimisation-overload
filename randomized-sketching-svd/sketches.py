"""Core Randomized Numerical Linear Algebra (RandNLA) sketching & SVD primitives.

Implements:
- Exact truncated SVD (Eckart-Young optimal oracle)
- Fast Walsh-Hadamard Transform (FWHT) and Subsampled Randomized Hadamard Transform (SRHT)
- CountSketch (O(nnz) sparse hash sketch)
- Gaussian Johnson-Lindenstrauss (JL) sketch
- Halko-Martinsson-Tropp (HMT) Randomized SVD with subspace power iterations (Algorithm 4.4)
- HMT theoretical error bounds (Theorems 10.5, 10.6, Corollary 10.10)
- Exact and fast RandNLA approximate leverage scores
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy import sparse


MatrixLike = Union[np.ndarray, sparse.spmatrix]


def exact_truncated_svd(
    A: np.ndarray, k: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact rank-k truncated SVD (Eckart-Young optimal oracle)."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    k_eff = min(k, len(s))
    return U[:, :k_eff], s[:k_eff], Vt[:k_eff, :]


def reconstruct_low_rank(
    U: np.ndarray, s: np.ndarray, Vt: np.ndarray
) -> np.ndarray:
    """Reconstruct dense matrix U @ diag(s) @ Vt."""
    return (U * s[np.newaxis, :]) @ Vt


def next_power_of_two(n: int) -> int:
    """Return smallest power of two >= n."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def fwht_last_axis(X: np.ndarray) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform along the last axis.

    Computes X @ H_norm where H_norm = H_N / sqrt(N) is symmetric orthogonal
    (H_norm @ H_norm.T = I_N). Complexity: O(m * N log N) for shape (m, N).
    """
    Y = np.array(X, dtype=np.float64, copy=True)
    n = Y.shape[-1]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT length must be a power of 2, got {n}")
    h = 1
    while h < n:
        shape = Y.shape[:-1] + (n // (2 * h), 2, h)
        V = Y.reshape(shape)
        a = V[..., 0, :].copy()
        b = V[..., 1, :]
        V[..., 0, :] = a + b
        V[..., 1, :] = a - b
        h *= 2
    Y *= 1.0 / math.sqrt(n)
    return Y


def gaussian_sketch_right(
    A: MatrixLike, s: int, rng: np.random.Generator
) -> np.ndarray:
    """Compute Y = A @ Omega where Omega ~ N(0, 1/s)^{n x s}."""
    n = A.shape[1]
    Omega = rng.standard_normal((n, s)) / math.sqrt(s)
    Y = A @ Omega
    if sparse.issparse(Y):
        return Y.toarray()
    return np.asarray(Y, dtype=np.float64)


def srht_sketch_right(
    A: MatrixLike, s: int, rng: np.random.Generator
) -> np.ndarray:
    """Subsampled Randomized Hadamard Transform (SRHT) sketch Y = A @ Omega.

    Omega = sqrt(n_pad / s) * D * H_norm * P, where:
      - D is a random Rademacher diagonal sign flip (+1/-1) on the n columns,
      - H_norm is the normalized n_pad x n_pad Walsh-Hadamard matrix (n_pad = 2^ceil(log2(n))),
      - P uniformly subsamples s columns without replacement (or with replacement if s > n_pad).
    Satisfies E[Omega @ Omega.T] = I_n. Complexity: O(m * n_pad * log(n_pad)).
    """
    if sparse.issparse(A):
        A_dense = A.toarray()
    else:
        A_dense = np.asarray(A, dtype=np.float64)
    m, n = A_dense.shape
    n_pad = next_power_of_two(n)
    signs = rng.choice(np.array([-1.0, 1.0]), size=n)

    if n_pad == n:
        X = A_dense * signs[np.newaxis, :]
    else:
        X = np.zeros((m, n_pad), dtype=np.float64)
        X[:, :n] = A_dense * signs[np.newaxis, :]

    H_X = fwht_last_axis(X)
    replace = s > n_pad
    idx = rng.choice(n_pad, size=s, replace=replace)
    scale = math.sqrt(n_pad / s)
    return H_X[:, idx] * scale


def countsketch_sparse_matrix(
    n: int, s: int, rng: np.random.Generator
) -> sparse.csc_matrix:
    """Build sparse n x s CountSketch matrix S with 1 non-zero (+1/-1) per row.

    Satisfies E[S @ S.T] = I_n.
    """
    buckets = rng.integers(0, s, size=n)
    signs = rng.choice(np.array([-1.0, 1.0]), size=n)
    rows = np.arange(n, dtype=np.int64)
    return sparse.csc_matrix((signs, (rows, buckets)), shape=(n, s))


def countsketch_right(
    A: MatrixLike, s: int, rng: np.random.Generator
) -> np.ndarray:
    """Compute CountSketch Y = A @ S in O(nnz(A)) time."""
    n = A.shape[1]
    S = countsketch_sparse_matrix(n, s, rng)
    if sparse.issparse(A):
        return (A @ S).toarray()
    # For dense A (m x n), S.T (s x n CSR) @ A.T (n x m) is a tight C++ loop in SciPy
    S_T = S.T.tocsr()
    return np.ascontiguousarray((S_T @ np.asarray(A, dtype=np.float64).T).T)


def hmt_randomized_svd(
    A: MatrixLike,
    k: int,
    p: int = 8,
    q: int = 0,
    sketch: str = "gaussian",
    rng: Optional[np.random.Generator] = None,
    warm_start_Q: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halko-Martinsson-Tropp (2011) Randomized SVD (Algorithm 4.4 + 5.1).

    Parameters
    ----------
    A : (m, n) array or sparse matrix
    k : target rank
    p : oversampling parameter (sketch dimension l = min(k + p, m, n))
    q : number of subspace power iterations (with QR orthonormalization at each step)
    sketch : {"gaussian", "srht", "countsketch"}
    rng : numpy random Generator
    warm_start_Q : optional (m, l_0) initial subspace basis (e.g., from previous training step)

    Returns
    -------
    U_k : (m, k)
    s_k : (k,)
    Vt_k : (k, n)
    """
    if rng is None:
        rng = np.random.default_rng(0)

    m, n = A.shape
    k_eff = min(k, m, n)
    ell = min(k + p, m, n)

    if warm_start_Q is not None:
        Q_init = np.asarray(warm_start_Q, dtype=np.float64)
        if Q_init.shape[1] < ell:
            # Pad with random sketch columns to reach ell
            extra = ell - Q_init.shape[1]
            Y_extra = gaussian_sketch_right(A, extra, rng)
            Y0 = np.hstack([Q_init, Y_extra])
        else:
            Y0 = Q_init[:, :ell]
        Q, _ = np.linalg.qr(Y0, mode="reduced")
        # Perform at least 1 power step if q == 0? No: honor q explicitly,
        # but for warm-start subspace iteration the caller passes q >= 1.
    else:
        if sketch == "gaussian":
            Y = gaussian_sketch_right(A, ell, rng)
        elif sketch == "srht":
            Y = srht_sketch_right(A, ell, rng)
        elif sketch == "countsketch":
            Y = countsketch_right(A, ell, rng)
        else:
            raise ValueError(f"Unknown sketch type: {sketch}")
        Q, _ = np.linalg.qr(Y, mode="reduced")

    # Algorithm 4.4: Randomized Subspace Iteration with QR stabilization
    for _ in range(q):
        Z = A.T @ Q
        if sparse.issparse(Z):
            Z = Z.toarray()
        Z, _ = np.linalg.qr(Z, mode="reduced")
        Y = A @ Z
        if sparse.issparse(Y):
            Y = Y.toarray()
        Q, _ = np.linalg.qr(Y, mode="reduced")

    # Stage B: Project onto low-dimensional subspace and compute exact small SVD
    B = Q.T @ A
    if sparse.issparse(B):
        B = B.toarray()
    U_tilde, s_all, Vt_all = np.linalg.svd(B, full_matrices=False)
    U = Q @ U_tilde
    return U[:, :k_eff], s_all[:k_eff], Vt_all[:k_eff, :]


def hmt_theoretical_bounds(
    singular_values: np.ndarray, k: int, p: int, q: int = 0
) -> Dict[str, float]:
    """Compute Eckart-Young optimal errors and HMT (2011) theoretical expected bounds.

    - Optimal Frobenius error: ||A - A_k||_F = sqrt(sum_{j>k} sigma_j^2)
    - Optimal Spectral error: ||A - A_k||_2 = sigma_{k+1}
    - HMT Theorem 10.5 (q=0, p>=2):
        E[||A - QQ^T A||_F] <= sqrt(1 + k / (p - 1)) * ||A - A_k||_F
    - HMT Theorem 10.6 (q=0, p>=2) & Corollary 10.10 (q>=0, p>=2):
        E[||A - QQ^T A||_2] <= [ (1 + sqrt(k/(p-1))) * sigma_{k+1}^{2q+1}
                                 + (e * sqrt(k+p) / p) * (sum_{j>k} sigma_j^{2(2q+1)})^{1/2} ]^{1/(2q+1)}
    """
    sv = np.asarray(singular_values, dtype=np.float64)
    tail = sv[k:]
    if len(tail) == 0:
        return {
            "opt_frob": 0.0,
            "opt_spec": 0.0,
            "hmt_frob_bound_q0": 0.0,
            "hmt_spec_bound": 0.0,
            "hmt_frob_factor_q0": 1.0,
            "hmt_spec_factor": 1.0,
        }

    opt_frob = float(np.linalg.norm(tail))
    opt_spec = float(tail[0])

    if p < 2:
        return {
            "opt_frob": opt_frob,
            "opt_spec": opt_spec,
            "hmt_frob_bound_q0": float("inf"),
            "hmt_spec_bound": float("inf"),
            "hmt_frob_factor_q0": float("inf"),
            "hmt_spec_factor": float("inf"),
        }

    frob_factor_q0 = math.sqrt(1.0 + k / (p - 1.0))
    frob_bound_q0 = frob_factor_q0 * opt_frob

    # Corollary 10.10 (computed in normalized units tail / opt_spec to avoid overflow)
    r = 2 * q + 1
    ratios = tail / opt_spec  # ratios[0] == 1.0
    term1 = 1.0 + math.sqrt(k / (p - 1.0))
    term2 = (math.e * math.sqrt(k + p) / p) * math.sqrt(float(np.sum(ratios ** (2 * r))))
    spec_factor = (term1 + term2) ** (1.0 / r)
    spec_bound = spec_factor * opt_spec

    return {
        "opt_frob": opt_frob,
        "opt_spec": opt_spec,
        "hmt_frob_bound_q0": frob_bound_q0,
        "hmt_spec_bound": spec_bound,
        "hmt_frob_factor_q0": frob_factor_q0,
        "hmt_spec_factor": spec_factor,
    }


def exact_column_leverage_scores(A: np.ndarray, k: int) -> np.ndarray:
    """Compute exact rank-k column leverage scores l_j = ||(V_k)_{j,:}||_2^2.

    Sum of leverage scores equals k; coherence mu = (n / k) * max_j l_j in [1, n/k].
    """
    _, _, Vt = exact_truncated_svd(A, k)
    return np.sum(Vt ** 2, axis=0)


def approx_column_leverage_scores(
    A: np.ndarray,
    k: int,
    p: int = 8,
    q: int = 1,
    sketch: str = "srht",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Compute fast RandNLA approximate rank-k column leverage scores."""
    _, _, Vt = hmt_randomized_svd(A, k=k, p=p, q=q, sketch=sketch, rng=rng)
    return np.sum(Vt ** 2, axis=0)


def subspace_alignment(U_true: np.ndarray, U_hat: np.ndarray) -> Tuple[float, float]:
    """Compute principal-angle subspace alignment between two k-dim orthonormal bases.

    Returns
    -------
    mean_cos2 : (1/k) * ||U_true^T U_hat||_F^2 in [0, 1] (1.0 = identical subspaces)
    sin_theta_max : max principal angle sine sqrt(max(0, 1 - sigma_min^2)) in [0, 1]
    """
    M = U_true.T @ U_hat
    svals = np.linalg.svd(M, compute_uv=False)
    svals = np.clip(svals, 0.0, 1.0)
    k = U_true.shape[1]
    mean_cos2 = float(np.sum(svals ** 2) / k)
    sin_theta_max = float(math.sqrt(max(0.0, 1.0 - float(svals[-1]) ** 2)))
    return mean_cos2, sin_theta_max
