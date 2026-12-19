"""Schreiber-Van Loan Compact WY Blocked Householder QR (BLAS-3) vs Unblocked Householder QR (BLAS-2).

Collapses `b` sequential memory-bound BLAS-2 rank-1 updates into compute-bound BLAS-3 GEMMs:
  Q_panel = I - Y T Y^T   (Y unit lower-trapezoidal m_rem x b, T upper-triangular b x b)
  A_trail <- A_trail - Y (T^T (Y^T A_trail))

Benchmarks across block sizes b = 8, 16, 32, 64 on N x N matrices:
  - Orthogonality error ||Q^T Q - I||_F (<1e-12)
  - Reconstruction error ||Q R - A||_F / ||A||_F (<1e-12)
  - BLAS-3 FLOP fraction (>90% at N=512..768)
  - Trailing-matrix memory traffic reduction & arithmetic intensity boost (FLOPs/byte)
  - Real CPU wall-clock speedup vs unblocked BLAS-2 Householder QR
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np


def householder_vector(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute numerically stable Householder vector v (v[0] = 1) and scalar beta = 2 / (v^T v)."""
    n = x.shape[0]
    v = np.empty(n, dtype=np.float64)
    v[0] = 1.0
    if n == 1:
        return v, 0.0
    tail = x[1:]
    sigma = float(np.dot(tail, tail))
    if sigma == 0.0:
        v[1:] = 0.0
        return v, 0.0
    v[1:] = tail
    mu = math.sqrt(float(x[0]) * float(x[0]) + sigma)
    if x[0] <= 0.0:
        v0 = float(x[0]) - mu
    else:
        v0 = -sigma / (float(x[0]) + mu)
    beta = 2.0 * (v0 * v0) / (sigma + v0 * v0)
    v[1:] /= v0
    return v, beta


@dataclass(frozen=True)
class QRStats:
    Q: np.ndarray
    R: np.ndarray
    blas2_flops: int
    blas3_flops: int
    trailing_bytes: int
    elapsed_ms: float

    @property
    def total_flops(self) -> int:
        return self.blas2_flops + self.blas3_flops

    @property
    def blas3_fraction(self) -> float:
        return self.blas3_flops / float(max(self.total_flops, 1))

    @property
    def arith_intensity_fpb(self) -> float:
        """FLOPs per byte moved for trailing matrix updates."""
        return self.total_flops / float(max(self.trailing_bytes, 1))


def unblocked_householder_qr(A: np.ndarray) -> QRStats:
    """Standard unblocked BLAS-2 Householder QR factorization."""
    t0 = time.perf_counter()
    m, n = A.shape
    k_max = min(m, n)
    R = A.astype(np.float64, copy=True)
    V = np.zeros((m, k_max), dtype=np.float64)
    betas = np.zeros(k_max, dtype=np.float64)

    blas2_flops = 0
    trailing_bytes = 0  # float64 = 8 bytes

    for k in range(k_max):
        m_rem = m - k
        n_rem = n - k
        v, beta = householder_vector(R[k:, k])
        V[k:, k] = v
        betas[k] = beta
        if beta != 0.0:
            # BLAS-2 GEMV + GER on (m_rem x n_rem)
            w = beta * (v @ R[k:, k:])
            R[k:, k:] -= np.outer(v, w)
            # Zero out below diagonal cleanly
            if k + 1 < m:
                R[k + 1 :, k] = 0.0
        blas2_flops += 4 * m_rem * n_rem
        # Streaming R[k:, k:] read + write (2 passes of 8 bytes per element)
        trailing_bytes += 16 * m_rem * n_rem

    # Backward accumulation of Q (also BLAS-2)
    Q = np.eye(m, dtype=np.float64)
    for k in range(k_max - 1, -1, -1):
        beta = betas[k]
        if beta != 0.0:
            v = V[k:, k]
            w = beta * (v @ Q[k:, k:])
            Q[k:, k:] -= np.outer(v, w)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return QRStats(
        Q=Q,
        R=R,
        blas2_flops=blas2_flops,
        blas3_flops=0,
        trailing_bytes=trailing_bytes,
        elapsed_ms=elapsed_ms,
    )


def compact_wy_blocked_qr(A: np.ndarray, block_size: int = 32) -> QRStats:
    """Schreiber-Van Loan Compact WY Blocked Householder QR (BLAS-3 trailing updates)."""
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    t0 = time.perf_counter()
    m, n = A.shape
    k_max = min(m, n)
    R = A.astype(np.float64, copy=True)

    panels: list[tuple[int, np.ndarray, np.ndarray]] = []
    blas2_flops = 0
    blas3_flops = 0
    trailing_bytes = 0

    for k in range(0, k_max, block_size):
        b = min(block_size, k_max - k)
        m_rem = m - k

        # 1. Unblocked BLAS-2 panel factorization of R[k:, k:k+b]
        Y = np.zeros((m_rem, b), dtype=np.float64)
        betas = np.zeros(b, dtype=np.float64)
        for j in range(b):
            sub_m = m_rem - j
            v, beta = householder_vector(R[k + j :, k + j])
            Y[j:, j] = v
            betas[j] = beta
            if beta != 0.0:
                w = beta * (v @ R[k + j :, k + j : k + b])
                R[k + j :, k + j : k + b] -= np.outer(v, w)
                if k + j + 1 < m:
                    R[k + j + 1 :, k + j] = 0.0
            blas2_flops += 4 * sub_m * (b - j)
            trailing_bytes += 16 * sub_m * (b - j)

        # 2. Build b x b upper-triangular T via Schreiber-Van Loan recurrence:
        #    T[j, j] = beta_j;  T[:j, j] = -beta_j * T[:j, :j] @ (Y[:, :j]^T Y[:, j])
        T = np.zeros((b, b), dtype=np.float64)
        for j in range(b):
            beta = betas[j]
            T[j, j] = beta
            if j > 0 and beta != 0.0:
                # Y[j:, :j]^T @ Y[j:, j] (entries above j in column j are 0)
                z = -beta * (Y[j:, :j].T @ Y[j:, j])
                T[:j, j] = T[:j, :j] @ z
            blas2_flops += 2 * (m_rem - j) * j + j * j

        panels.append((k, Y, T))

        # 3. BLAS-3 trailing-matrix update: A_trail <- A_trail - Y (T^T (Y^T A_trail))
        col_start = k + b
        if col_start < n:
            n_trail = n - col_start
            A_trail = R[k:, col_start:]
            # Step 3a: Z = Y^T @ A_trail  (b x n_trail) -> 2 * m_rem * n_trail * b FLOPs
            Z = Y.T @ A_trail
            # Step 3b: W = T^T @ Z        (b x n_trail) -> b^2 * n_trail FLOPs (triangular)
            W = T.T @ Z
            # Step 3c: A_trail -= Y @ W   (m_rem x n_trail) -> 2 * m_rem * n_trail * b FLOPs
            A_trail -= Y @ W

            blas3_flops += 4 * m_rem * n_trail * b + b * b * n_trail
            # Trailing matrix streamed: 1 read (Y^T A) + 1 read/write (A -= Y W) = 3 * 8 bytes/elem
            trailing_bytes += 24 * m_rem * n_trail + 8 * m_rem * b

    # 4. Blocked BLAS-3 backward accumulation of Q: Q[k:, k:] -= Y @ (T @ (Y^T @ Q[k:, k:]))
    Q = np.eye(m, dtype=np.float64)
    for k, Y, T in reversed(panels):
        Q_sub = Q[k:, k:]
        Z = Y.T @ Q_sub
        W = T @ Z
        Q_sub -= Y @ W

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return QRStats(
        Q=Q,
        R=R,
        blas2_flops=blas2_flops,
        blas3_flops=blas3_flops,
        trailing_bytes=trailing_bytes,
        elapsed_ms=elapsed_ms,
    )


@dataclass(frozen=True)
class WYBenchRow:
    n: int
    block_size: int
    ortho_err: float
    recon_rel_err: float
    blas3_pct: float
    traffic_reduction_x: float
    intensity_boost_x: float
    unblocked_ms: float
    blocked_ms: float
    wall_speedup: float


def benchmark_compact_wy_qr(
    n: int = 512,
    block_sizes: tuple[int, ...] = (8, 16, 32, 64),
    seed: int = 42,
) -> dict[str, object]:
    """Compare unblocked BLAS-2 Householder QR vs Compact WY BLAS-3 QR across block sizes 8..64."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    A_norm = float(np.linalg.norm(A))
    I_n = np.eye(n, dtype=np.float64)

    unblk = unblocked_householder_qr(A)
    unblk_ortho = float(np.linalg.norm(unblk.Q.T @ unblk.Q - I_n))
    unblk_recon = float(np.linalg.norm(unblk.Q @ unblk.R - A) / A_norm)

    rows: list[WYBenchRow] = []
    for b in block_sizes:
        blk = compact_wy_blocked_qr(A, block_size=b)
        ortho_err = float(np.linalg.norm(blk.Q.T @ blk.Q - I_n))
        recon_rel_err = float(np.linalg.norm(blk.Q @ blk.R - A) / A_norm)
        traffic_red = unblk.trailing_bytes / float(blk.trailing_bytes)
        intensity_boost = blk.arith_intensity_fpb / max(unblk.arith_intensity_fpb, 1e-12)
        rows.append(
            WYBenchRow(
                n=n,
                block_size=b,
                ortho_err=ortho_err,
                recon_rel_err=recon_rel_err,
                blas3_pct=blk.blas3_fraction * 100.0,
                traffic_reduction_x=traffic_red,
                intensity_boost_x=intensity_boost,
                unblocked_ms=unblk.elapsed_ms,
                blocked_ms=blk.elapsed_ms,
                wall_speedup=unblk.elapsed_ms / max(blk.elapsed_ms, 1e-9),
            )
        )

    return {
        "n": n,
        "unblocked_ortho_err": unblk_ortho,
        "unblocked_recon_rel_err": unblk_recon,
        "unblocked_ms": unblk.elapsed_ms,
        "unblocked_intensity_fpb": unblk.arith_intensity_fpb,
        "rows": rows,
    }


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = benchmark_compact_wy_qr(n=512, block_sizes=(8, 16, 32, 64))
    elapsed = time.perf_counter() - t0
    print(f"Compact WY Blocked Householder QR benchmark completed in {elapsed:.2f}s (N={res['n']})")
    print(
        f"Unblocked BLAS-2 Baseline: time={res['unblocked_ms']:.2f}ms | "
        f"||Q^T Q - I||={res['unblocked_ortho_err']:.2e} | "
        f"||QR - A||/||A||={res['unblocked_recon_rel_err']:.2e} | "
        f"intensity={res['unblocked_intensity_fpb']:.3f} FLOP/B"
    )
    print("\nBlock b | ||Q^T Q - I|| | ||QR-A||/||A|| | BLAS-3 % | Traffic Red. | AI Boost | Blocked(ms) | Speedup")
    print("-" * 104)
    for r in res["rows"]:
        print(
            f"{r.block_size:7d} | {r.ortho_err:13.2e} | {r.recon_rel_err:14.2e} | "
            f"{r.blas3_pct:7.2f}% | {r.traffic_reduction_x:11.2f}x | {r.intensity_boost_x:7.2f}x | "
            f"{r.blocked_ms:11.2f} | {r.wall_speedup:6.2f}x"
        )
