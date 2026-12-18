"""Structured fast linear operators and Winograd 2D convolution transforms.

Implements:
  - DenseLinear: O(N^2) baseline.
  - MonarchLinear: M = P L P^T R with O(N (p + q)) FLOPs (O(N^{3/2}) when p=q=sqrt(N))
    and exact Block-SVD projection solver onto the Monarch class.
  - ButterflyLinear / KaleidoscopeLinear: O(N log N) sparse 2x2 butterfly factors.
  - KroneckerLinear: A (x) B operator with exact Van Loan SVD projection solver.
  - LowRankLinear: U V^T baseline for high-rank residual expressivity tests.
  - Winograd2D: Exact Cook-Toom / Lagrange F(2x2, 3x3), F(4x4, 3x3), and F(6x6, 3x3)
    2D convolution transforms with FP64 parity, FP16/BF16 precision simulation,
    and Vandermonde condition-number analysis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Numeric precision helpers (exact IEEE BF16 round-to-nearest-even in NumPy)
# ---------------------------------------------------------------------------

def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32/float64 array to IEEE-754 bfloat16 (RTNE) and return float32."""
    f32 = np.asarray(x, dtype=np.float32)
    u32 = f32.view(np.uint32).copy()
    # Preserve NaN
    nan_mask = np.isnan(f32)
    # Round-to-nearest-even: add 0x7FFF + LSB of bit 16
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u32_rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    u32_rounded = np.where(nan_mask, u32 | np.uint32(0x00400000), u32_rounded)
    return u32_rounded.view(np.float32)


def to_fp16(x: np.ndarray) -> np.ndarray:
    """Round array to IEEE-754 float16 and return float32 for uniform arithmetic inspection."""
    return np.asarray(x, dtype=np.float16).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Dense Linear Baseline
# ---------------------------------------------------------------------------

class DenseLinear:
    """Standard dense linear operator y = x @ W.T (i.e. M @ x per vector)."""

    def __init__(self, weight: np.ndarray):
        assert weight.ndim == 2 and weight.shape[0] == weight.shape[1]
        self.W = np.asarray(weight, dtype=np.float64)
        self.N = self.W.shape[0]

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply operator to batch x of shape (B, N) or vector (N,)."""
        return x @ self.W.T

    def to_dense(self) -> np.ndarray:
        return self.W.copy()

    def param_count(self) -> int:
        return self.N * self.N

    def flops(self, batch_size: int) -> int:
        return 2 * batch_size * self.N * self.N


# ---------------------------------------------------------------------------
# 2. Monarch Matrices: M = P L P^T R
# ---------------------------------------------------------------------------

def balanced_monarch_factors(N: int, block_size: Optional[int] = None) -> Tuple[int, int]:
    """Return (p, q) with p * q == N for Monarch M = P L P^T R.

    R has p blocks of size q x q; L has q blocks of size p x p.
    If block_size is None, selects balanced factors close to sqrt(N).
    """
    if block_size is not None:
        if N % block_size != 0:
            raise ValueError(f"block_size={block_size} must divide N={N}")
        q = block_size
        p = N // block_size
        return p, q
    # Balanced factorization closest to sqrt(N)
    root = int(math.isqrt(N))
    for p in range(root, 0, -1):
        if N % p == 0:
            return p, N // p
    return 1, N


class MonarchLinear:
    """Monarch structured linear operator M = P L P^T R for N = p * q.

    Layout:
      - Input x of shape (B, N) is reshaped to (B, p, q).
      - Stage 1 (R): p independent q x q blocks, R has shape (p, q, q).
        U[b, i, k] = sum_j R[i, k, j] * X[b, i, j].
      - Permutation P^T: transpose (B, p, q) -> (B, q, p).
      - Stage 2 (L): q independent p x p blocks, L has shape (q, p, p).
        W[b, k, m] = sum_i L[k, m, i] * U[b, i, k].
      - Permutation P: transpose (B, q, p) -> (B, p, q), reshape to (B, N).
    """

    def __init__(self, L: np.ndarray, R: np.ndarray):
        assert R.ndim == 3 and L.ndim == 3
        p, q1, q2 = R.shape
        q, p1, p2 = L.shape
        assert q1 == q2 == q and p1 == p2 == p
        self.p = p
        self.q = q
        self.N = p * q
        self.L = np.asarray(L, dtype=np.float64)
        self.R = np.asarray(R, dtype=np.float64)

    @classmethod
    def random(
        cls,
        N: int,
        block_size: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> "MonarchLinear":
        rng = rng or np.random.default_rng(0)
        p, q = balanced_monarch_factors(N, block_size)
        R = rng.standard_normal((p, q, q)) / math.sqrt(q)
        L = rng.standard_normal((q, p, p)) / math.sqrt(p)
        return cls(L=L, R=R)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply M to x of shape (B, N) or (N,) via batched GEMMs."""
        squeeze = x.ndim == 1
        x2 = np.atleast_2d(x)
        B = x2.shape[0]
        # Reshape (B, p, q) -> transpose to (p, B, q) for batched GEMM
        x_p = x2.reshape(B, self.p, self.q).transpose(1, 0, 2)  # (p, B, q)
        # Stage 1: U_p[i] = x_p[i] @ R[i].T -> (p, B, q)
        u_p = np.matmul(x_p, self.R.transpose(0, 2, 1))
        # Permutation P^T: (p, B, q) -> (q, B, p)
        v_q = u_p.transpose(2, 1, 0)
        # Stage 2: W_q[k] = v_q[k] @ L[k].T -> (q, B, p)
        w_q = np.matmul(v_q, self.L.transpose(0, 2, 1))
        # Permutation P: (q, B, p) -> (B, p, q) -> (B, N)
        y = w_q.transpose(1, 2, 0).reshape(B, self.N)
        return y[0] if squeeze else y

    def to_dense(self) -> np.ndarray:
        """Materialize exact N x N matrix M_{m*q + k, i*q + j} = L[k, m, i] * R[i, k, j]."""
        # Entrywise outer product over (m, k, i, j)
        # L is (k, m, i), R is (i, k, j)
        M4 = np.einsum("kmi,ikj->mkij", self.L, self.R)
        return M4.reshape(self.N, self.N)

    def param_count(self) -> int:
        return self.p * self.q * self.q + self.q * self.p * self.p

    def flops(self, batch_size: int) -> int:
        return 2 * batch_size * self.N * (self.p + self.q)


def project_to_monarch(
    A: np.ndarray,
    block_size: Optional[int] = None,
) -> Tuple[MonarchLinear, float]:
    """Exact Frobenius-optimal projection argmin_{M in Monarch(p,q)} ||A - M||_F.

    Because M_{m*q+k, i*q+j} = L[k, m, i] * R[i, k, j], grouping into
    S[i, k, m, j] = A[m*q+k, i*q+j] reduces the global projection to p*q = N
    independent rank-1 SVDs of p x q matrices.

    Returns:
      (monarch_op, relative_frobenius_error)
    """
    assert A.ndim == 2 and A.shape[0] == A.shape[1]
    N = A.shape[0]
    p, q = balanced_monarch_factors(N, block_size)

    # Reshape A into (m, k, i, j) then transpose to (i, k, m, j)
    S = A.reshape(p, q, p, q).transpose(2, 1, 0, 3)  # (p, q, p, q) -> (i, k, m, j)

    L = np.zeros((q, p, p), dtype=np.float64)
    R = np.zeros((p, q, q), dtype=np.float64)

    # Batched SVD over all (i, k) pairs
    S_flat = S.reshape(N, p, q)
    U, s, Vt = np.linalg.svd(S_flat, full_matrices=False)
    # Top singular triplet for each (i, k)
    sigma1 = np.sqrt(np.maximum(s[:, 0], 0.0))  # (N,)
    u1 = U[:, :, 0] * sigma1[:, None]           # (N, p)
    v1 = Vt[:, 0, :] * sigma1[:, None]          # (N, q)

    u1 = u1.reshape(p, q, p)  # (i, k, m)
    v1 = v1.reshape(p, q, q)  # (i, k, j)

    # L[k, m, i] = u1[i, k, m], R[i, k, j] = v1[i, k, j]
    L = u1.transpose(1, 2, 0).copy()
    R = v1.copy()

    op = MonarchLinear(L=L, R=R)
    A_norm = np.linalg.norm(A, "fro")
    if A_norm == 0.0:
        rel_err = 0.0
    else:
        # Exact residual energy from discarded singular values
        discarded_sq = float(np.sum(s[:, 1:] ** 2))
        rel_err = math.sqrt(max(discarded_sq, 0.0)) / float(A_norm)
    return op, rel_err


# ---------------------------------------------------------------------------
# 3. Butterfly & Kaleidoscope Operators: O(N log N)
# ---------------------------------------------------------------------------

class ButterflyLinear:
    """Standard Cooley-Tukey Butterfly matrix B = B_{logN-1} ... B_1 B_0.

    N must be a power of 2. Stage s (0 <= s < log2(N)) applies N/2 independent
    2x2 blocks to pairs of indices differing in bit s (stride 2^s).
    """

    def __init__(self, factors: np.ndarray, reverse_order: bool = False):
        # factors shape: (log2_N, N // 2, 2, 2)
        assert factors.ndim == 4 and factors.shape[2:] == (2, 2)
        self.logN = factors.shape[0]
        self.N = 2 * factors.shape[1]
        assert (1 << self.logN) == self.N
        self.factors = np.asarray(factors, dtype=np.float64)
        self.reverse_order = reverse_order

    @classmethod
    def random(
        cls,
        N: int,
        rng: Optional[np.random.Generator] = None,
        reverse_order: bool = False,
    ) -> "ButterflyLinear":
        assert N > 0 and (N & (N - 1)) == 0, "N must be a power of 2"
        rng = rng or np.random.default_rng(0)
        logN = int(math.log2(N))
        factors = rng.standard_normal((logN, N // 2, 2, 2)) / math.sqrt(2.0)
        return cls(factors=factors, reverse_order=reverse_order)

    @classmethod
    def hadamard(cls, N: int) -> "ButterflyLinear":
        """Construct exact normalized Walsh-Hadamard Transform as a Butterfly matrix."""
        assert N > 0 and (N & (N - 1)) == 0
        logN = int(math.log2(N))
        h2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64) / math.sqrt(2.0)
        factors = np.broadcast_to(h2, (logN, N // 2, 2, 2)).copy()
        return cls(factors=factors, reverse_order=False)

    def forward(self, x: np.ndarray) -> np.ndarray:
        squeeze = x.ndim == 1
        y = np.atleast_2d(x).astype(np.float64).copy()
        B = y.shape[0]
        stages = range(self.logN - 1, -1, -1) if self.reverse_order else range(self.logN)
        for idx, s in enumerate(stages):
            stride = 1 << s
            n_groups = self.N // (2 * stride)
            # Reshape to (B, n_groups, 2, stride) -> pair axis is dim 2
            y_view = y.reshape(B, n_groups, 2, stride)
            # Align with factor index (n_groups, stride, 2, 2)
            W = self.factors[idx].reshape(n_groups, stride, 2, 2)
            # Contract over input pair dim (j) -> output pair dim (i)
            y_out = np.einsum("gcij,bgjc->bgic", W, y_view)
            y = y_out.reshape(B, self.N)
        return y[0] if squeeze else y

    def to_dense(self) -> np.ndarray:
        return self.forward(np.eye(self.N, dtype=np.float64)).T

    def param_count(self) -> int:
        return 2 * self.N * self.logN

    def flops(self, batch_size: int) -> int:
        # Each 2x2 matvec is 4 muls + 4 adds (8 FLOPs) * (N/2) blocks * logN stages
        return 4 * batch_size * self.N * self.logN


class KaleidoscopeLinear:
    """Kaleidoscope matrix K = B_left @ B_right (two butterfly passes, 2 log N stages)."""

    def __init__(self, left: ButterflyLinear, right: ButterflyLinear):
        assert left.N == right.N
        self.left = left
        self.right = right
        self.N = left.N

    @classmethod
    def random(cls, N: int, rng: Optional[np.random.Generator] = None) -> "KaleidoscopeLinear":
        rng = rng or np.random.default_rng(0)
        right = ButterflyLinear.random(N, rng=rng, reverse_order=False)
        left = ButterflyLinear.random(N, rng=rng, reverse_order=True)
        return cls(left=left, right=right)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.left.forward(self.right.forward(x))

    def to_dense(self) -> np.ndarray:
        return self.forward(np.eye(self.N, dtype=np.float64)).T

    def param_count(self) -> int:
        return self.left.param_count() + self.right.param_count()

    def flops(self, batch_size: int) -> int:
        return self.left.flops(batch_size) + self.right.flops(batch_size)


# ---------------------------------------------------------------------------
# 4. Kronecker Product Operator: M = A (x) B
# ---------------------------------------------------------------------------

class KroneckerLinear:
    """Kronecker structured operator M = A (x) B with A in R^{p x p}, B in R^{q x q}.

    Using row-major vec: (A (x) B) vec(X) = vec(A X B^T) for X in R^{p x q}.
    Parameters: p^2 + q^2. FLOPs per batch B: 2 B N (p + q).
    """

    def __init__(self, A: np.ndarray, B_mat: np.ndarray):
        assert A.ndim == 2 and A.shape[0] == A.shape[1]
        assert B_mat.ndim == 2 and B_mat.shape[0] == B_mat.shape[1]
        self.A = np.asarray(A, dtype=np.float64)
        self.B_mat = np.asarray(B_mat, dtype=np.float64)
        self.p = self.A.shape[0]
        self.q = self.B_mat.shape[0]
        self.N = self.p * self.q

    @classmethod
    def random(
        cls,
        N: int,
        block_size: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> "KroneckerLinear":
        rng = rng or np.random.default_rng(0)
        p, q = balanced_monarch_factors(N, block_size)
        A = rng.standard_normal((p, p)) / math.sqrt(p)
        B_mat = rng.standard_normal((q, q)) / math.sqrt(q)
        return cls(A=A, B_mat=B_mat)

    def forward(self, x: np.ndarray) -> np.ndarray:
        squeeze = x.ndim == 1
        x2 = np.atleast_2d(x)
        batch = x2.shape[0]
        X = x2.reshape(batch, self.p, self.q)
        # First multiply right factor B_mat along last axis: (batch, p, q) @ (q, q)
        U = np.matmul(X, self.B_mat.T)
        # Then multiply left factor A along axis 1: (p, p) @ (batch, p, q)
        Y = np.matmul(self.A, U).reshape(batch, self.N)
        return Y[0] if squeeze else Y

    def to_dense(self) -> np.ndarray:
        return np.kron(self.A, self.B_mat)

    def param_count(self) -> int:
        return self.p * self.p + self.q * self.q

    def flops(self, batch_size: int) -> int:
        return 2 * batch_size * self.N * (self.p + self.q)


def project_to_kronecker(
    M: np.ndarray,
    block_size: Optional[int] = None,
) -> Tuple[KroneckerLinear, float]:
    """Exact Frobenius-optimal Van Loan (1993) projection argmin_{A, B} ||M - A (x) B||_F."""
    assert M.ndim == 2 and M.shape[0] == M.shape[1]
    N = M.shape[0]
    p, q = balanced_monarch_factors(N, block_size)
    # Rearrange M[i*q + j, k*q + l] into R_M[(i, k), (j, l)] of shape (p^2, q^2)
    R_M = M.reshape(p, q, p, q).transpose(0, 2, 1, 3).reshape(p * p, q * q)
    U, s, Vt = np.linalg.svd(R_M, full_matrices=False)
    sigma1 = math.sqrt(max(float(s[0]), 0.0))
    A = (U[:, 0] * sigma1).reshape(p, p)
    B_mat = (Vt[0, :] * sigma1).reshape(q, q)
    op = KroneckerLinear(A=A, B_mat=B_mat)
    M_norm = float(np.linalg.norm(M, "fro"))
    if M_norm == 0.0:
        rel_err = 0.0
    else:
        rel_err = math.sqrt(max(float(np.sum(s[1:] ** 2)), 0.0)) / M_norm
    return op, rel_err


# ---------------------------------------------------------------------------
# 5. Low-Rank Baseline (for Identity/Residual Expressivity Comparison)
# ---------------------------------------------------------------------------

class LowRankLinear:
    """Rank-r linear operator M = U @ V^T."""

    def __init__(self, U: np.ndarray, V: np.ndarray):
        self.U = np.asarray(U, dtype=np.float64)
        self.V = np.asarray(V, dtype=np.float64)
        self.N, self.r = self.U.shape

    def forward(self, x: np.ndarray) -> np.ndarray:
        return (x @ self.V) @ self.U.T

    def to_dense(self) -> np.ndarray:
        return self.U @ self.V.T


def project_to_low_rank(M: np.ndarray, rank: int) -> Tuple[LowRankLinear, float]:
    """Exact Eckart-Young Frobenius-optimal rank-r projection."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    U_r = U[:, :rank] * np.sqrt(s[:rank])[None, :]
    V_r = Vt[:rank, :].T * np.sqrt(s[:rank])[None, :]
    M_norm = float(np.linalg.norm(M, "fro"))
    rel_err = math.sqrt(max(float(np.sum(s[rank:] ** 2)), 0.0)) / M_norm if M_norm > 0 else 0.0
    return LowRankLinear(U_r, V_r), rel_err


# ---------------------------------------------------------------------------
# 6. Winograd 2D Convolution: F(2x2, 3x3), F(4x4, 3x3), F(6x6, 3x3)
# ---------------------------------------------------------------------------

def _cook_toom_matrices(m: int, r: int, points: List[Optional[float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct exact 1D Winograd / Cook-Toom matrices (A^T, G, B^T) for F(m, r).

    Correlation y[k] = sum_{j=0}^{r-1} d[k + j] * g[j] for k = 0..m-1,
    computed as y = A^T ((G g) * (B^T d)).

    Uses exact Vandermonde construction over interpolation points (None denotes infinity).
    """
    n = m + r - 1
    assert len(points) == n

    # Polynomial evaluation matrix V_n (n x n) for degree < n at points (last point = inf)
    # Using homogeneous coordinates (a_i, b_i): finite point p -> (p, 1), inf -> (1, 0).
    def eval_matrix(deg: int) -> np.ndarray:
        M = np.zeros((n, deg), dtype=np.float64)
        for i, pt in enumerate(points):
            if pt is None:
                M[i, deg - 1] = 1.0
            else:
                for j in range(deg):
                    M[i, j] = pt ** j
        return M

    # Standard Cook-Toom for polynomial multiplication p(x) = g(x) * d(x) of degrees (r-1) and (n-1)
    # Wait: correlation y[k] = sum_j d[k+j] g[j] is the coefficient of x^{n-1-k} or via reversed g.
    # Equivalently, by Lavin & Gray (2016) transposition principle:
    # Polynomial product c = C ( (G g) * (D d) ) where G = eval(r), D = eval(m) gives convolution of
    # length m and r -> length n = m+r-1.
    # For 1D correlation y[k] = sum_{j=0}^{r-1} d[k+j] g[j]:
    # Let f(x) = sum_{j=0}^{r-1} g[j] x^j and h(x) = sum_{k=0}^{m-1} y_test[k] x^k.
    # Then <y, y_test> = sum_{k,j} d[k+j] g[j] y_test[k] = <d, conv(g, y_test)>.
    # Since conv(g, y_test) = V_n^{-1} ( (V_r g) * (V_m y_test) ),
    # we have <d, V_n^{-1} ((V_r g) * (V_m y_test))>
    #       = <(V_n^{-T} d), (V_r g) * (V_m y_test)>
    #       = <V_m^T ( (V_r g) * (V_n^{-T} d) ), y_test>!
    # Therefore:
    #   G   = V_r            (n x r)
    #   B^T = V_n^{-T}       (n x n)
    #   A^T = V_m^T          (m x n)
    # This is 100% exact for ANY distinct interpolation points!
    V_n = eval_matrix(n)
    V_r = eval_matrix(r)
    V_m = eval_matrix(m)

    G = V_r
    B_T = np.linalg.inv(V_n).T
    A_T = V_m.T

    # Optional diagonal rescaling D so rows of B^T and columns of A^T are balanced
    # (standard Cook-Toom keeps G = V_r or scales finite points cleanly; we keep exact
    # canonical scaling matching Lavin & Gray for F(2,3) and F(4,3) where possible).
    return A_T, G, B_T


WINOGRAD_POINTS: Dict[int, List[Optional[float]]] = {
    2: [0.0, 1.0, -1.0, None],
    4: [0.0, 1.0, -1.0, 2.0, -2.0, None],
    6: [0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, None],
}

WINOGRAD_INTEGER_POINTS_F6: List[Optional[float]] = [
    0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, None
]


@dataclass
class Winograd2DConfig:
    m: int
    r: int
    n: int
    A_T: np.ndarray
    G: np.ndarray
    B_T: np.ndarray
    mul_reduction: float
    cond_B_2d: float
    cond_G_2d: float
    cond_A_2d: float
    cond_total_2d: float
    linf_amplification_2d: float


def build_winograd_2d(m: int, r: int = 3, point_set: str = "optimal") -> Winograd2DConfig:
    """Build exact 2D Winograd F(m x m, r x r) transform matrices and condition metrics.

    point_set: 'optimal' (standard Lavin/Barabasz points) or 'integer' (canonical integer
    Cook-Toom points {0, +-1, +-2, +-3, inf} for m=6 to illustrate Vandermonde blow-up).
    """
    if m not in WINOGRAD_POINTS or r != 3:
        raise ValueError(f"Unsupported Winograd config F({m}x{m}, {r}x{r})")
    if point_set == "integer" and m == 6:
        pts = WINOGRAD_INTEGER_POINTS_F6
    else:
        pts = WINOGRAD_POINTS[m]
    A_T, G, B_T = _cook_toom_matrices(m, r, pts)
    n = m + r - 1
    mul_reduction = float((m * m * r * r) / (n * n))

    cond_B = float(np.linalg.cond(B_T))
    cond_G = float(np.linalg.cond(G))
    cond_A = float(np.linalg.cond(A_T))
    # For 2D Kronecker transform X -> M X M^T, cond_2(M (x) M) = cond_2(M)^2
    cond_B_2d = cond_B ** 2
    cond_G_2d = cond_G ** 2
    cond_A_2d = cond_A ** 2
    cond_total_2d = cond_A_2d * cond_G_2d * cond_B_2d

    # Entrywise L-infinity amplification ||A^T||_inf^2 * ||G||_inf^2 * ||B^T||_inf^2
    linf_amp = float(
        (np.linalg.norm(A_T, np.inf) ** 2)
        * (np.linalg.norm(G, np.inf) ** 2)
        * (np.linalg.norm(B_T, np.inf) ** 2)
    )

    return Winograd2DConfig(
        m=m,
        r=r,
        n=n,
        A_T=A_T,
        G=G,
        B_T=B_T,
        mul_reduction=mul_reduction,
        cond_B_2d=cond_B_2d,
        cond_G_2d=cond_G_2d,
        cond_A_2d=cond_A_2d,
        cond_total_2d=cond_total_2d,
        linf_amplification_2d=linf_amp,
    )


def direct_conv2d_tile(d: np.ndarray, g: np.ndarray, m: int) -> np.ndarray:
    """Exact direct 2D correlation on a single multi-channel tile.

    d: shape (C_in, n, n)
    g: shape (C_out, C_in, r, r)
    Returns: shape (C_out, m, m)
    """
    C_out, C_in, r, _ = g.shape
    out = np.zeros((C_out, m, m), dtype=np.float64)
    for i in range(m):
        for j in range(m):
            patch = d[:, i : i + r, j : j + r]  # (C_in, r, r)
            out[:, i, j] = np.einsum("oixy,ixy->o", g, patch)
    return out


def winograd_conv2d_tile(
    d: np.ndarray,
    g: np.ndarray,
    cfg: Winograd2DConfig,
    precision: str = "fp64",
) -> np.ndarray:
    """Apply 2D Winograd F(m x m, r x r) convolution on a multi-channel tile.

    precision: 'fp64', 'fp32', 'fp16', or 'bf16'.
    In 'fp16'/'bf16', simulates hardware execution where inputs, weights, transform
    matrices, transformed tiles U/V, and elementwise GEMM outputs M are rounded to
    the target precision (with FP32 accumulation inside the inner GEMM, matching
    Tensor Core mixed-precision execution).
    """
    if precision == "fp64":
        A_T, G, B_T = cfg.A_T, cfg.G, cfg.B_T
        A, G_T, B = A_T.T, G.T, B_T.T
        # Filter transform: U = G g G^T -> (C_out, C_in, n, n)
        U = np.einsum("ai,oij,jb->oab", G, g.reshape(-1, cfg.r, cfg.r), G_T).reshape(
            g.shape[0], g.shape[1], cfg.n, cfg.n
        )
        # Input transform: V = B^T d B -> (C_in, n, n)
        V = np.einsum("ai,cij,jb->cab", B_T, d, B)
        # Elementwise channel GEMM: M[o, a, b] = sum_c U[o, c, a, b] * V[c, a, b]
        M = np.einsum("ocab,cab->oab", U, V)
        # Output transform: Y = A^T M A -> (C_out, m, m)
        Y = np.einsum("ai,oij,jb->oab", A_T, M, A)
        return Y

    cast = {
        "fp32": lambda x: np.asarray(x, dtype=np.float32),
        "fp16": to_fp16,
        "bf16": to_bf16,
    }[precision]

    A_T = cast(cfg.A_T)
    G = cast(cfg.G)
    B_T = cast(cfg.B_T)
    A = A_T.T
    G_T = G.T
    B = B_T.T

    d_q = cast(d)
    g_q = cast(g)

    # Filter transform: two 1D steps with target-precision storage
    U1 = cast(np.einsum("ai,ocij->ocaj", G, g_q))
    U = cast(np.einsum("ocaj,jb->ocab", U1, G_T))

    # Input transform: two 1D steps
    V1 = cast(np.einsum("ai,cij->caj", B_T, d_q))
    V = cast(np.einsum("caj,jb->cab", V1, B))

    # Elementwise channel GEMM (FP32 accumulation, rounded to target precision)
    M = cast(np.einsum("ocab,cab->oab", U.astype(np.float32), V.astype(np.float32)))

    # Output transform
    Y1 = cast(np.einsum("ai,oij->oaj", A_T, M))
    Y = cast(np.einsum("oaj,jb->oab", Y1, A))
    return Y.astype(np.float64)
