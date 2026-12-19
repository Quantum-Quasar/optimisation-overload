"""
Winograd Minimal Filtering F(2x2, 3x3) and F(4x4, 3x3) with Algebraic CSE
and Vandermonde Conditioning Analysis.

Deterministic NumPy/SciPy implementation comparing:
  1. Direct 2D cross-correlation (im2col + GEMM and scipy.signal.correlate2d)
  2. Winograd F(2x2, 3x3) (2.25x fewer multiplications: 16 vs 36 per 2x2 tile)
  3. Winograd F(4x4, 3x3) (4.00x fewer multiplications: 36 vs 144 per 4x4 tile)
  4. Winograd F(6x6, 3x3) (5.0625x fewer multiplications: 64 vs 324; FP16 instability)
  5. Algebraic Common Subexpression Elimination (CSE) transform networks vs dense/sparse matmul
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import correlate2d


# =============================================================================
# 1. Exact Winograd Transform Matrices (Lavin & Gray 2016 / Cook-Toom CRT)
# =============================================================================

# F(2, 3) with interpolation points {0, 1, -1, inf}
B_T_2x3 = np.array([
    [1.0,  0.0, -1.0,  0.0],
    [0.0,  1.0,  1.0,  0.0],
    [0.0, -1.0,  1.0,  0.0],
    [0.0,  1.0,  0.0, -1.0],
], dtype=np.float64)

G_2x3 = np.array([
    [1.0,  0.0, 0.0],
    [0.5,  0.5, 0.5],
    [0.5, -0.5, 0.5],
    [0.0,  0.0, 1.0],
], dtype=np.float64)

A_T_2x3 = np.array([
    [1.0, 1.0,  1.0,  0.0],
    [0.0, 1.0, -1.0, -1.0],
], dtype=np.float64)

# F(4, 3) with interpolation points {0, 1, -1, 2, -2, inf}
B_T_4x3 = np.array([
    [4.0,  0.0, -5.0,  0.0, 1.0, 0.0],
    [0.0, -4.0, -4.0,  1.0, 1.0, 0.0],
    [0.0,  4.0, -4.0, -1.0, 1.0, 0.0],
    [0.0, -2.0, -1.0,  2.0, 1.0, 0.0],
    [0.0,  2.0, -1.0, -2.0, 1.0, 0.0],
    [0.0,  4.0,  0.0, -5.0, 0.0, 1.0],
], dtype=np.float64)

G_4x3 = np.array([
    [ 1.0 / 4.0,   0.0,        0.0],
    [-1.0 / 6.0,  -1.0 / 6.0, -1.0 / 6.0],
    [-1.0 / 6.0,   1.0 / 6.0, -1.0 / 6.0],
    [ 1.0 / 24.0,  1.0 / 12.0, 1.0 / 6.0],
    [ 1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0],
    [ 0.0,         0.0,        1.0],
], dtype=np.float64)

A_T_4x3 = np.array([
    [1.0, 1.0,  1.0, 1.0,  1.0, 0.0],
    [0.0, 1.0, -1.0, 2.0, -2.0, 0.0],
    [0.0, 1.0,  1.0, 4.0,  4.0, 0.0],
    [0.0, 1.0, -1.0, 8.0, -8.0, 1.0],
], dtype=np.float64)


def build_cook_toom_matrices(
    m: int, r: int, points: Tuple[float, ...]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct exact Cook-Toom / Winograd F(m, r) matrices (B_T, G, A_T) for
    cross-correlation using finite interpolation points `points` plus infinity.
    Requires len(points) == m + r - 2.
    """
    n = m + r - 1
    assert len(points) == n - 1, f"Need {n - 1} finite points for F({m},{r})"

    A_T = np.zeros((m, n), dtype=np.float64)
    for j, a in enumerate(points):
        for i in range(m):
            A_T[i, j] = a ** i
    A_T[m - 1, n - 1] = 1.0

    G = np.zeros((n, r), dtype=np.float64)
    for j, a in enumerate(points):
        denom = 1.0
        for k, b in enumerate(points):
            if k != j:
                denom *= (a - b)
        for i in range(r):
            G[j, i] = (a ** i) / denom
    G[n - 1, r - 1] = 1.0

    W = np.zeros((n, n), dtype=np.float64)
    for j, a in enumerate(points):
        denom = 1.0
        for k, b in enumerate(points):
            if k != j:
                denom *= (a - b)
        for t in range(n):
            W[t, j] = (a ** t) / denom
    W[n - 1, n - 1] = 1.0
    B_T = np.linalg.solve(W, np.eye(n, dtype=np.float64))
    return B_T, G, A_T


# F(6, 3) with integer points {0, ±1, ±2, ±3, inf} (catastrophic FP16 Vandermonde blowup)
B_T_6x3_INT, G_6x3_INT, A_T_6x3_INT = build_cook_toom_matrices(
    6, 3, (0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0)
)
# F(6, 3) with fractional points {0, ±1, ±2, ±0.5, inf} (better conditioned)
B_T_6x3_FRAC, G_6x3_FRAC, A_T_6x3_FRAC = build_cook_toom_matrices(
    6, 3, (0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5)
)


# =============================================================================
# 2. Algebraic CSE-Factored Transform Networks (Contiguous List & Array Forms)
# =============================================================================

def _bt_1d_list_2x3(xs: List[np.ndarray]) -> List[np.ndarray]:
    """1D B^T x for F(2,3): 4 additions, 0 multiplications."""
    return [
        xs[0] - xs[2],
        xs[1] + xs[2],
        xs[2] - xs[1],
        xs[1] - xs[3],
    ]


def _at_1d_list_2x3(ms: List[np.ndarray]) -> List[np.ndarray]:
    """1D A^T m for F(2,3): 4 additions, 0 multiplications."""
    return [
        ms[0] + ms[1] + ms[2],
        ms[1] - ms[2] - ms[3],
    ]


def _bt_1d_list_4x3(xs: List[np.ndarray]) -> List[np.ndarray]:
    """
    1D CSE-factored B^T x for F(4, 3): exactly 12 additions (vs 16 sparse / 30 dense)
    and 0 general multiplications (only power-of-2 scalings 2x and 4x).
    Formally verified in proofs.lean (winograd_f43_bt_cse_exact).
    """
    dt = xs[0].dtype
    two = np.array(2.0, dtype=dt)
    four = np.array(4.0, dtype=dt)
    t0 = xs[4] - four * xs[2]
    t1 = xs[3] - four * xs[1]
    t2 = xs[4] - xs[2]
    s = xs[3] - xs[1]
    two_s = two * s
    return [
        four * (xs[0] - xs[2]) + t2,
        t0 + t1,
        t0 - t1,
        t2 + two_s,
        t2 - two_s,
        (xs[5] - xs[3]) - four * s,
    ]


def _at_1d_list_4x3(ms: List[np.ndarray]) -> List[np.ndarray]:
    """
    1D CSE-factored A^T m for F(4, 3): exactly 10 additions (vs 14 sparse / 20 dense)
    and 0 general multiplications (only power-of-2 scalings 2x, 4x, 8x).
    Formally verified in proofs.lean (winograd_f43_at_cse_exact).
    """
    dt = ms[0].dtype
    two = np.array(2.0, dtype=dt)
    four = np.array(4.0, dtype=dt)
    eight = np.array(8.0, dtype=dt)
    s12 = ms[1] + ms[2]
    d12 = ms[1] - ms[2]
    s34 = ms[3] + ms[4]
    d34 = ms[3] - ms[4]
    return [
        ms[0] + s12 + s34,
        d12 + two * d34,
        s12 + four * s34,
        d12 + eight * d34 + ms[5],
    ]


def bt_2d_cse_2x3(d: np.ndarray) -> np.ndarray:
    """2D CSE B^T d B on array of shape (4, 4, ...)."""
    cols = [_bt_1d_list_2x3([d[r, c] for r in range(4)]) for c in range(4)]
    out = np.empty_like(d)
    for r in range(4):
        row = _bt_1d_list_2x3([cols[c][r] for c in range(4)])
        for c in range(4):
            out[r, c] = row[c]
    return out


def g_2d_cse_2x3(g: np.ndarray) -> np.ndarray:
    """2D CSE G g G^T on array of shape (3, 3, ...) (3 adds/1D pass vs 4 sparse / 6 dense)."""
    half = np.array(0.5, dtype=g.dtype)

    def _g1d(xs: List[np.ndarray]) -> List[np.ndarray]:
        s02 = xs[0] + xs[2]
        return [xs[0], half * (s02 + xs[1]), half * (s02 - xs[1]), xs[2]]

    cols = [_g1d([g[r, c] for r in range(3)]) for c in range(3)]
    out = np.empty((4, 4) + g.shape[2:], dtype=g.dtype)
    for r in range(4):
        row = _g1d([cols[c][r] for c in range(3)])
        for c in range(4):
            out[r, c] = row[c]
    return out


def at_2d_cse_2x3(m: np.ndarray) -> np.ndarray:
    """2D CSE A^T M A on array of shape (4, 4, ...)."""
    cols = [_at_1d_list_2x3([m[r, c] for r in range(4)]) for c in range(4)]
    out = np.empty((2, 2) + m.shape[2:], dtype=m.dtype)
    for r in range(2):
        row = _at_1d_list_2x3([cols[c][r] for c in range(4)])
        for c in range(2):
            out[r, c] = row[c]
    return out


def bt_2d_cse_4x3(d: np.ndarray) -> np.ndarray:
    """2D CSE B^T d B on array of shape (6, 6, ...): 144 adds vs 192 sparse / 360 dense."""
    cols = [_bt_1d_list_4x3([d[r, c] for r in range(6)]) for c in range(6)]
    out = np.empty_like(d)
    for r in range(6):
        row = _bt_1d_list_4x3([cols[c][r] for c in range(6)])
        for c in range(6):
            out[r, c] = row[c]
    return out


def g_2d_cse_4x3(g: np.ndarray) -> np.ndarray:
    """2D CSE G g G^T on array of shape (3, 3, ...): 6 adds/1D pass vs 8 sparse / 12 dense."""
    c14 = np.array(1.0 / 4.0, dtype=g.dtype)
    cm16 = np.array(-1.0 / 6.0, dtype=g.dtype)
    c124 = np.array(1.0 / 24.0, dtype=g.dtype)
    c112 = np.array(1.0 / 12.0, dtype=g.dtype)
    c16 = np.array(1.0 / 6.0, dtype=g.dtype)

    def _g1d(xs: List[np.ndarray]) -> List[np.ndarray]:
        t0 = xs[0] + xs[2]
        t1 = c124 * xs[0] + c16 * xs[2]
        t2 = c112 * xs[1]
        return [
            c14 * xs[0],
            cm16 * (t0 + xs[1]),
            cm16 * (t0 - xs[1]),
            t1 + t2,
            t1 - t2,
            xs[2],
        ]

    cols = [_g1d([g[r, c] for r in range(3)]) for c in range(3)]
    out = np.empty((6, 6) + g.shape[2:], dtype=g.dtype)
    for r in range(6):
        row = _g1d([cols[c][r] for c in range(3)])
        for c in range(6):
            out[r, c] = row[c]
    return out


def at_2d_cse_4x3(m: np.ndarray) -> np.ndarray:
    """2D CSE A^T M A on array of shape (6, 6, ...): 100 adds vs 140 sparse / 200 dense."""
    cols = [_at_1d_list_4x3([m[r, c] for r in range(6)]) for c in range(6)]
    out = np.empty((4, 4) + m.shape[2:], dtype=m.dtype)
    for r in range(4):
        row = _at_1d_list_4x3([cols[c][r] for c in range(6)])
        for c in range(4):
            out[r, c] = row[c]
    return out


# =============================================================================
# 3. Multi-Channel 2D Convolution: Direct vs Winograd (Dense & CSE)
# =============================================================================

def conv2d_direct_im2col(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Exact direct 2D cross-correlation via im2col + GEMM.
    x: (N, C_in, H, W), w: (C_out, C_in, 3, 3) -> y: (N, C_out, H-2, W-2)
    """
    N, C_in, H, W = x.shape
    C_out = w.shape[0]
    H_out, W_out = H - 2, W - 2

    sN, sC, sH, sW = x.strides
    patches = np.lib.stride_tricks.as_strided(
        x,
        shape=(N, C_in, H_out, W_out, 3, 3),
        strides=(sN, sC, sH, sW, sH, sW),
    )
    col = patches.transpose(1, 4, 5, 0, 2, 3).reshape(C_in * 9, N * H_out * W_out)
    w_mat = w.reshape(C_out, C_in * 9)
    out = w_mat @ col
    return out.reshape(C_out, N, H_out, W_out).transpose(1, 0, 2, 3)


def _pad_for_tiles(x: np.ndarray, m: int, r: int = 3) -> Tuple[np.ndarray, int, int, int, int]:
    """Pad bottom/right of x (N, C_in, H, W) so output dimensions are divisible by m."""
    _, _, H, W = x.shape
    H_out, W_out = H - r + 1, W - r + 1
    n_th = (H_out + m - 1) // m
    n_tw = (W_out + m - 1) // m
    pad_h = n_th * m + r - 1 - H
    pad_w = n_tw * m + r - 1 - W
    if pad_h > 0 or pad_w > 0:
        x = np.pad(x, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode="constant")
    return x, H_out, W_out, n_th, n_tw


def _assemble_output(
    Y_tiles: np.ndarray, N: int, C_out: int, n_th: int, n_tw: int, H_out: int, W_out: int, m: int
) -> np.ndarray:
    """Scatter (m, m, C_out, N*n_th*n_tw) back to (N, C_out, H_out, W_out)."""
    out = Y_tiles.reshape(m, m, C_out, N, n_th, n_tw).transpose(3, 2, 4, 0, 5, 1)
    out = out.reshape(N, C_out, n_th * m, n_tw * m)
    return out[:, :, :H_out, :W_out]


def pretransform_weights_dense(w: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Pre-compute U = G g G^T via dense matmul -> (alpha^2, C_out, C_in)."""
    C_out, C_in = w.shape[0], w.shape[1]
    alpha = G.shape[0]
    G_d = G.astype(w.dtype, copy=False)
    w_t = w.transpose(2, 3, 0, 1).reshape(3, 3, C_out * C_in)
    tmp_g = np.tensordot(G_d, w_t, axes=([1], [0]))
    U = np.tensordot(tmp_g, G_d, axes=([1], [1]))
    return np.ascontiguousarray(U.transpose(0, 2, 1)).reshape(alpha * alpha, C_out, C_in)


def pretransform_weights_cse_2x3(w: np.ndarray) -> np.ndarray:
    """Pre-compute U = G g G^T for F(2x2, 3x3) via CSE -> (16, C_out, C_in)."""
    C_out, C_in = w.shape[0], w.shape[1]
    w_t = np.ascontiguousarray(w.transpose(2, 3, 0, 1))
    return g_2d_cse_2x3(w_t).reshape(16, C_out, C_in)


def pretransform_weights_cse_4x3(w: np.ndarray) -> np.ndarray:
    """Pre-compute U = G g G^T for F(4x4, 3x3) via CSE -> (36, C_out, C_in)."""
    C_out, C_in = w.shape[0], w.shape[1]
    w_t = np.ascontiguousarray(w.transpose(2, 3, 0, 1))
    return g_2d_cse_4x3(w_t).reshape(36, C_out, C_in)


def conv2d_winograd_dense(
    x: np.ndarray,
    w: np.ndarray,
    m: int,
    B_T: np.ndarray,
    G: np.ndarray,
    A_T: np.ndarray,
    U_pre: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Generic Winograd F(m x m, 3 x 3) using dense matrix multiplications for
    G g G^T, B^T d B, and A^T M A, plus batched GEMM in the Winograd domain.
    """
    dtype = x.dtype
    N, C_in, _, _ = x.shape
    C_out = w.shape[0]
    alpha = m + 2

    B_T_d = B_T.astype(dtype, copy=False)
    A_T_d = A_T.astype(dtype, copy=False)
    U = U_pre if U_pre is not None else pretransform_weights_dense(w, G)

    x_pad, H_out, W_out, n_th, n_tw = _pad_for_tiles(x, m=m, r=3)
    sN, sC, sH, sW = x_pad.strides
    tiles = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(N, C_in, n_th, n_tw, alpha, alpha),
        strides=(sN, sC, m * sH, m * sW, sH, sW),
    )
    P = N * n_th * n_tw
    tiles_flat = np.ascontiguousarray(tiles.transpose(4, 5, 1, 0, 2, 3)).reshape(alpha, alpha, C_in * P)

    tmp_d = np.tensordot(B_T_d, tiles_flat, axes=([1], [0]))
    V = np.tensordot(tmp_d, B_T_d, axes=([1], [1]))
    V = np.ascontiguousarray(V.transpose(0, 2, 1)).reshape(alpha * alpha, C_in, P)

    M = np.matmul(U, V).reshape(alpha, alpha, C_out * P)

    tmp_y = np.tensordot(A_T_d, M, axes=([1], [0]))
    Y = np.tensordot(tmp_y, A_T_d, axes=([1], [1]))
    Y = Y.transpose(0, 2, 1).reshape(m, m, C_out, P)

    return _assemble_output(Y, N, C_out, n_th, n_tw, H_out, W_out, m)


def conv2d_winograd_cse_2x3(
    x: np.ndarray, w: np.ndarray, U_pre: Optional[np.ndarray] = None
) -> np.ndarray:
    """Winograd F(2x2, 3x3) with cache-contiguous algebraic CSE transform networks."""
    N, C_in, _, _ = x.shape
    C_out = w.shape[0]
    U = U_pre if U_pre is not None else pretransform_weights_cse_2x3(w)

    x_pad, H_out, W_out, n_th, n_tw = _pad_for_tiles(x, m=2, r=3)
    xc = np.ascontiguousarray(x_pad.transpose(1, 0, 2, 3))  # (C_in, N, H_pad, W_pad)
    P = N * n_th * n_tw

    cols = []
    for c in range(4):
        xs = [xc[:, :, r:r + 2 * n_th:2, c:c + 2 * n_tw:2].reshape(C_in, P) for r in range(4)]
        cols.append(_bt_1d_list_2x3(xs))
    V = np.empty((16, C_in, P), dtype=x.dtype)
    for r in range(4):
        row = _bt_1d_list_2x3([cols[c][r] for c in range(4)])
        for c in range(4):
            V[r * 4 + c] = row[c]

    M = np.matmul(U, V)  # (16, C_out, P)
    # Contiguous CSE output transform A^T M A
    m_cols = [_at_1d_list_2x3([M[r * 4 + c] for r in range(4)]) for c in range(4)]
    Y = np.empty((2, 2, C_out, P), dtype=x.dtype)
    for r in range(2):
        row = _at_1d_list_2x3([m_cols[c][r] for c in range(4)])
        for c in range(2):
            Y[r, c] = row[c]

    return _assemble_output(Y, N, C_out, n_th, n_tw, H_out, W_out, m=2)


def conv2d_winograd_cse_4x3(
    x: np.ndarray, w: np.ndarray, U_pre: Optional[np.ndarray] = None
) -> np.ndarray:
    """Winograd F(4x4, 3x3) with cache-contiguous algebraic CSE transform networks."""
    N, C_in, _, _ = x.shape
    C_out = w.shape[0]
    U = U_pre if U_pre is not None else pretransform_weights_cse_4x3(w)

    x_pad, H_out, W_out, n_th, n_tw = _pad_for_tiles(x, m=4, r=3)
    xc = np.ascontiguousarray(x_pad.transpose(1, 0, 2, 3))  # (C_in, N, H_pad, W_pad)
    P = N * n_th * n_tw

    cols = []
    for c in range(6):
        xs = [xc[:, :, r:r + 4 * n_th:4, c:c + 4 * n_tw:4].reshape(C_in, P) for r in range(6)]
        cols.append(_bt_1d_list_4x3(xs))
    V = np.empty((36, C_in, P), dtype=x.dtype)
    for r in range(6):
        row = _bt_1d_list_4x3([cols[c][r] for c in range(6)])
        for c in range(6):
            V[r * 6 + c] = row[c]

    M = np.matmul(U, V)  # (36, C_out, P)
    m_cols = [_at_1d_list_4x3([M[r * 6 + c] for r in range(6)]) for c in range(6)]
    Y = np.empty((4, 4, C_out, P), dtype=x.dtype)
    for r in range(4):
        row = _at_1d_list_4x3([m_cols[c][r] for c in range(6)])
        for c in range(4):
            Y[r, c] = row[c]

    return _assemble_output(Y, N, C_out, n_th, n_tw, H_out, W_out, m=4)


# =============================================================================
# 4. Analytical FLOP & Addition Accounting + Vandermonde Conditioning Analysis
# =============================================================================

def count_layer_ops(
    N: int, C_in: int, C_out: int, H_out: int, W_out: int
) -> Dict[str, Dict[str, float]]:
    """Exact multiplication and transform-addition counts for a 3x3 conv layer."""
    direct_mults = N * C_out * C_in * H_out * W_out * 9

    P2 = N * ((H_out + 1) // 2) * ((W_out + 1) // 2)
    w2_mults = 16 * C_out * C_in * P2
    w2_bt_adds_cse = 32 * C_in * P2
    w2_bt_adds_dense = 96 * C_in * P2
    w2_at_adds_cse = 24 * C_out * P2
    w2_at_adds_dense = 36 * C_out * P2

    P4 = N * ((H_out + 3) // 4) * ((W_out + 3) // 4)
    w4_mults = 36 * C_out * C_in * P4
    w4_bt_adds_cse = 144 * C_in * P4
    w4_bt_adds_sparse = 192 * C_in * P4
    w4_bt_adds_dense = 360 * C_in * P4
    w4_at_adds_cse = 100 * C_out * P4
    w4_at_adds_sparse = 140 * C_out * P4
    w4_at_adds_dense = 200 * C_out * P4

    return {
        "direct": {
            "mults": float(direct_mults),
            "mult_ratio": 1.0,
            "transform_adds": 0.0,
        },
        "f2x2_3x3_cse": {
            "mults": float(w2_mults),
            "mult_ratio": float(direct_mults / w2_mults),
            "bt_adds_cse": float(w2_bt_adds_cse),
            "bt_adds_dense": float(w2_bt_adds_dense),
            "transform_adds_cse": float(w2_bt_adds_cse + w2_at_adds_cse),
            "transform_adds_dense": float(w2_bt_adds_dense + w2_at_adds_dense),
        },
        "f4x4_3x3_cse": {
            "mults": float(w4_mults),
            "mult_ratio": float(direct_mults / w4_mults),
            "bt_adds_cse": float(w4_bt_adds_cse),
            "bt_adds_sparse": float(w4_bt_adds_sparse),
            "bt_adds_dense": float(w4_bt_adds_dense),
            "transform_adds_cse": float(w4_bt_adds_cse + w4_at_adds_cse),
            "transform_adds_sparse": float(w4_bt_adds_sparse + w4_at_adds_sparse),
            "transform_adds_dense": float(w4_bt_adds_dense + w4_at_adds_dense),
        },
    }


def vandermonde_conditioning_analysis(seed: int = 2026) -> Dict[str, Dict[str, float]]:
    """
    Compute 2-norm condition numbers of B^T, G, A^T and measure actual
    numerical errors in FP64, FP32, and FP16 against FP64 direct reference.
    """
    rng = np.random.default_rng(seed)
    N, C_in, C_out, H, W = 2, 16, 16, 26, 26  # H_out=W_out=24 (divisible by 2, 4, 6)
    x64 = rng.standard_normal((N, C_in, H, W))
    w64 = rng.standard_normal((C_out, C_in, 3, 3)) * (1.0 / np.sqrt(C_in * 9.0))
    y_ref = conv2d_direct_im2col(x64, w64)
    ref_norm = float(np.linalg.norm(y_ref))

    variants = {
        "F(2x2, 3x3)": (2, B_T_2x3, G_2x3, A_T_2x3),
        "F(4x4, 3x3)": (4, B_T_4x3, G_4x3, A_T_4x3),
        "F(6x6, 3x3) [frac]": (6, B_T_6x3_FRAC, G_6x3_FRAC, A_T_6x3_FRAC),
        "F(6x6, 3x3) [int]": (6, B_T_6x3_INT, G_6x3_INT, A_T_6x3_INT),
    }

    results: Dict[str, Dict[str, float]] = {}
    for name, (m, B_T, G, A_T) in variants.items():
        k_bt = float(np.linalg.cond(B_T))
        k_g = float(np.linalg.cond(G))
        k_at = float(np.linalg.cond(A_T))
        k_2d_amp = (k_bt * k_g * k_at) ** 2

        entry: Dict[str, float] = {
            "cond_BT": k_bt,
            "cond_G": k_g,
            "cond_AT": k_at,
            "cond_2d_product": k_2d_amp,
        }
        for label, dt in [("fp64", np.float64), ("fp32", np.float32), ("fp16", np.float16)]:
            y = conv2d_winograd_dense(x64.astype(dt), w64.astype(dt), m, B_T, G, A_T).astype(np.float64)
            diff = y - y_ref
            entry[f"rel_l2_{label}"] = float(np.linalg.norm(diff) / ref_norm)
            entry[f"max_abs_{label}"] = float(np.max(np.abs(diff)))
        results[name] = entry

    return results


def run_benchmark(seed: int = 2026) -> Dict[str, object]:
    """Run full parity, CSE verification, Vandermonde precision, and wall-clock benchmark."""
    rng = np.random.default_rng(seed)

    # 1. Exact SciPy single-channel parity check (FP64)
    x_1ch = rng.standard_normal((1, 1, 34, 34))
    w_1ch = rng.standard_normal((1, 1, 3, 3))
    y_scipy = correlate2d(x_1ch[0, 0], w_1ch[0, 0], mode="valid")
    y_dir_1ch = conv2d_direct_im2col(x_1ch, w_1ch)[0, 0]
    y_w2_cse_1ch = conv2d_winograd_cse_2x3(x_1ch, w_1ch)[0, 0]
    y_w4_cse_1ch = conv2d_winograd_cse_4x3(x_1ch, w_1ch)[0, 0]

    scipy_parity = {
        "direct_vs_scipy_max_err": float(np.max(np.abs(y_dir_1ch - y_scipy))),
        "f2x2_cse_vs_scipy_max_err": float(np.max(np.abs(y_w2_cse_1ch - y_scipy))),
        "f4x4_cse_vs_scipy_max_err": float(np.max(np.abs(y_w4_cse_1ch - y_scipy))),
    }

    # 2. Exact CSE vs Dense Matmul Transform Parity (FP64)
    d4 = rng.standard_normal((4, 4, 8, 16))
    d6 = rng.standard_normal((6, 6, 8, 16))
    g3 = rng.standard_normal((3, 3, 8, 8))
    m6 = rng.standard_normal((6, 6, 8, 16))

    bt4_dense = np.einsum("ij,jk...,lk->il...", B_T_4x3, d6, B_T_4x3)
    bt4_cse = bt_2d_cse_4x3(d6)
    g4_dense = np.einsum("ij,jk...,lk->il...", G_4x3, g3, G_4x3)
    g4_cse = g_2d_cse_4x3(g3)
    at4_dense = np.einsum("ij,jk...,lk->il...", A_T_4x3, m6, A_T_4x3)
    at4_cse = at_2d_cse_4x3(m6)
    bt2_dense = np.einsum("ij,jk...,lk->il...", B_T_2x3, d4, B_T_2x3)
    bt2_cse = bt_2d_cse_2x3(d4)

    cse_parity = {
        "f2x2_bt_cse_max_err": float(np.max(np.abs(bt2_dense - bt2_cse))),
        "f4x4_bt_cse_max_err": float(np.max(np.abs(bt4_dense - bt4_cse))),
        "f4x4_g_cse_max_err": float(np.max(np.abs(g4_dense - g4_cse))),
        "f4x4_at_cse_max_err": float(np.max(np.abs(at4_dense - at4_cse))),
    }

    # 3. Vandermonde conditioning & FP64/FP32/FP16 precision study
    vandermonde = vandermonde_conditioning_analysis(seed=seed)

    # 4. Multi-channel conv2d FLOP & real wall-clock benchmark (FP32, inference with pre-transformed U)
    N, C_in, C_out, H, W = 4, 512, 512, 18, 18  # Output: 16x16 (ResNet conv4_x 512->512 layer)
    x32 = rng.standard_normal((N, C_in, H, W)).astype(np.float32)
    w32 = (rng.standard_normal((C_out, C_in, 3, 3)) * np.sqrt(2.0 / (C_in * 9.0))).astype(np.float32)

    U2_dense = pretransform_weights_dense(w32, G_2x3)
    U2_cse = pretransform_weights_cse_2x3(w32)
    U4_dense = pretransform_weights_dense(w32, G_4x3)
    U4_cse = pretransform_weights_cse_4x3(w32)

    # Warmup & verify FP32 accuracy
    y_dir = conv2d_direct_im2col(x32, w32)
    y_w2_dense = conv2d_winograd_dense(x32, w32, 2, B_T_2x3, G_2x3, A_T_2x3, U_pre=U2_dense)
    y_w2_cse = conv2d_winograd_cse_2x3(x32, w32, U_pre=U2_cse)
    y_w4_dense = conv2d_winograd_dense(x32, w32, 4, B_T_4x3, G_4x3, A_T_4x3, U_pre=U4_dense)
    y_w4_cse = conv2d_winograd_cse_4x3(x32, w32, U_pre=U4_cse)

    def _time_fn(fn, reps: int = 5) -> float:
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        return float(np.median(times))

    t_dir = _time_fn(lambda: conv2d_direct_im2col(x32, w32))
    t_w2_dense = _time_fn(lambda: conv2d_winograd_dense(x32, w32, 2, B_T_2x3, G_2x3, A_T_2x3, U_pre=U2_dense))
    t_w2_cse = _time_fn(lambda: conv2d_winograd_cse_2x3(x32, w32, U_pre=U2_cse))
    t_w4_dense = _time_fn(lambda: conv2d_winograd_dense(x32, w32, 4, B_T_4x3, G_4x3, A_T_4x3, U_pre=U4_dense))
    t_w4_cse = _time_fn(lambda: conv2d_winograd_cse_4x3(x32, w32, U_pre=U4_cse))

    # Isolate pure BLAS GEMM-core speedup (fused-kernel ceiling without Python slice overhead)
    sN, sC, sH, sW = x32.strides
    patches = np.lib.stride_tricks.as_strided(
        x32, shape=(N, C_in, H - 2, W - 2, 3, 3), strides=(sN, sC, sH, sW, sH, sW)
    )
    col32 = np.ascontiguousarray(patches.transpose(1, 4, 5, 0, 2, 3)).reshape(C_in * 9, N * (H - 2) * (W - 2))
    w_mat32 = np.ascontiguousarray(w32.reshape(C_out, C_in * 9))
    P4 = N * ((H - 2) // 4) * ((W - 2) // 4)
    V4_dummy = rng.standard_normal((36, C_in, P4)).astype(np.float32)
    t_gemm_dir = _time_fn(lambda: w_mat32 @ col32)
    t_gemm_w4 = _time_fn(lambda: np.matmul(U4_cse, V4_dummy))

    ops = count_layer_ops(N, C_in, C_out, H - 2, W - 2)
    ref_norm32 = float(np.linalg.norm(y_dir))

    timing = {
        "layer_shape": {"N": N, "C_in": C_in, "C_out": C_out, "H_out": H - 2, "W_out": W - 2},
        "direct_ms": t_dir * 1e3,
        "f2x2_dense_ms": t_w2_dense * 1e3,
        "f2x2_cse_ms": t_w2_cse * 1e3,
        "f4x4_dense_ms": t_w4_dense * 1e3,
        "f4x4_cse_ms": t_w4_cse * 1e3,
        "gemm_direct_ms": t_gemm_dir * 1e3,
        "gemm_f4x4_ms": t_gemm_w4 * 1e3,
        "gemm_speedup_f4x4_vs_direct": t_gemm_dir / t_gemm_w4,
        "speedup_f2x2_cse_vs_direct": t_dir / t_w2_cse,
        "speedup_f4x4_cse_vs_direct": t_dir / t_w4_cse,
        "speedup_f4x4_cse_vs_dense_transform": t_w4_dense / t_w4_cse,
        "fp32_rel_l2_f2x2_cse": float(np.linalg.norm(y_w2_cse - y_dir) / ref_norm32),
        "fp32_rel_l2_f4x4_cse": float(np.linalg.norm(y_w4_cse - y_dir) / ref_norm32),
    }

    return {
        "scipy_parity": scipy_parity,
        "cse_parity": cse_parity,
        "vandermonde": vandermonde,
        "ops": ops,
        "timing": timing,
    }


def main() -> None:
    res = run_benchmark(seed=2026)

    print("=== 1. Exact SciPy FP64 Parity (34x34 -> 32x32, 3x3 kernel) ===")
    for k, v in res["scipy_parity"].items():
        print(f"  {k:30s}: {v:.3e}")

    print("\n=== 2. Algebraic CSE vs Dense Transform Parity (FP64) ===")
    for k, v in res["cse_parity"].items():
        print(f"  {k:30s}: {v:.3e}")

    print("\n=== 3. Vandermonde Conditioning & Precision Error Growth ===")
    print(f"  {'Variant':20s} | {'k(B^T)':>8s} | {'k(G)':>8s} | {'k(A^T)':>8s} | {'FP64 RelL2':>10s} | {'FP32 RelL2':>10s} | {'FP16 RelL2':>10s}")
    for name, d in res["vandermonde"].items():
        print(
            f"  {name:20s} | {d['cond_BT']:8.2f} | {d['cond_G']:8.2f} | {d['cond_AT']:8.2f} | "
            f"{d['rel_l2_fp64']:10.2e} | {d['rel_l2_fp32']:10.2e} | {d['rel_l2_fp16']:10.2e}"
        )

    print("\n=== 4. FLOP Accounting & Wall-Clock Benchmark (N=4, C=512->512, 16x16 out, FP32) ===")
    ops = res["ops"]
    t = res["timing"]
    print(f"  Direct im2col+GEMM : {ops['direct']['mults']/1e6:7.2f}M mults (1.00x) | {t['direct_ms']:6.2f} ms")
    print(f"  F(2x2,3x3) Dense-T : {ops['f2x2_3x3_cse']['mults']/1e6:7.2f}M mults (2.25x) | {t['f2x2_dense_ms']:6.2f} ms")
    print(f"  F(2x2,3x3) CSE     : {ops['f2x2_3x3_cse']['mults']/1e6:7.2f}M mults (2.25x) | {t['f2x2_cse_ms']:6.2f} ms ({t['speedup_f2x2_cse_vs_direct']:.2f}x vs direct)")
    print(f"  F(4x4,3x3) Dense-T : {ops['f4x4_3x3_cse']['mults']/1e6:7.2f}M mults (4.00x) | {t['f4x4_dense_ms']:6.2f} ms")
    print(f"  F(4x4,3x3) CSE     : {ops['f4x4_3x3_cse']['mults']/1e6:7.2f}M mults (4.00x) | {t['f4x4_cse_ms']:6.2f} ms ({t['speedup_f4x4_cse_vs_direct']:.2f}x vs direct, {t['speedup_f4x4_cse_vs_dense_transform']:.2f}x vs dense-T)")
    print(f"  BLAS GEMM Core Only: Direct={t['gemm_direct_ms']:6.2f} ms vs F(4x4)={t['gemm_f4x4_ms']:6.2f} ms ({t['gemm_speedup_f4x4_vs_direct']:.2f}x real BLAS speedup)")
    print(f"  F(4x4,3x3) B^T Adds: CSE={ops['f4x4_3x3_cse']['bt_adds_cse']/1e6:.2f}M vs Sparse={ops['f4x4_3x3_cse']['bt_adds_sparse']/1e6:.2f}M (-25.0%) vs Dense={ops['f4x4_3x3_cse']['bt_adds_dense']/1e6:.2f}M (-60.0%)")


if __name__ == "__main__":
    main()
