"""Fast Walsh-Hadamard Transform (FWHT) + Monarch / Butterfly Block-Diagonal Matrix Factorization.

Algorithmic optimizations (NO settings tweaks):
  1. Iterative in-place butterfly FWHT: eliminates O(N^2) dense Hadamard matvec down to
     O(N log2 N) additions/subtractions with ZERO multiplications, bit-exact on int64 and
     machine-precision equivalent on float64.
  2. Exact analytical Monarch factorization M = P B_2 P^T B_1 (Dao et al. / Butterfly):
     closed-form optimal Frobenius projection via m^2 independent rank-1 SVDs, reducing
     dense O(N^2) matvec/parameters down to O(2 N^{3/2}) with batched BLAS GEMM execution.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np


# ---------------------------------------------------------------------------
# 1. Fast Walsh-Hadamard Transform (FWHT) vs Dense Sylvester Hadamard
# ---------------------------------------------------------------------------

def sylvester_hadamard(n: int, dtype=np.float64) -> np.ndarray:
    """Construct exact unnormalized Sylvester Hadamard matrix H_n (n = 2^k)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"n must be a power of 2, got {n}")
    H = np.array([[1]], dtype=dtype)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def fwht_inplace(x: np.ndarray) -> np.ndarray:
    """Iterative in-place butterfly Fast Walsh-Hadamard Transform (unnormalized).

    Performs exactly N * log2(N) additions/subtractions and ZERO multiplications.
    Works on 1D vector (N,) or batched 2D matrix (B, N) along the last axis.
    """
    arr = x.copy()
    n = arr.shape[-1]
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Last dimension must be a power of 2, got {n}")
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    B = arr.shape[0]
    h = 1
    while h < n:
        view = arr.reshape(B, n // (2 * h), 2, h)
        u = view[:, :, 0, :].copy()
        v = view[:, :, 1, :]
        view[:, :, 0, :] = u + v
        view[:, :, 1, :] = u - v
        h *= 2
    return arr[0] if is_1d else arr


@dataclass(frozen=True)
class FWHTBenchRow:
    n: int
    int_max_abs_err: int
    float_max_abs_err: float
    dense_macs: int
    fwht_adds: int
    op_reduction: float
    dense_ms: float
    fwht_ms: float
    wall_speedup: float


def benchmark_fwht(
    sizes: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048, 4096),
    batch_size: int = 32,
    seed: int = 42,
) -> list[FWHTBenchRow]:
    """Verify bit-exactness, float64 parity, op reduction, and wall-clock speedup across N=64..4096."""
    rng = np.random.default_rng(seed)
    rows: list[FWHTBenchRow] = []

    for n in sizes:
        log2_n = int(round(math.log2(n)))
        H_int = sylvester_hadamard(n, dtype=np.int64)
        x_int = rng.integers(-50, 51, size=(n,), dtype=np.int64)
        y_dense_int = H_int @ x_int
        y_fwht_int = fwht_inplace(x_int)
        int_err = int(np.max(np.abs(y_dense_int - y_fwht_int)))

        H_f64 = H_int.astype(np.float64)
        X_f64 = rng.standard_normal((batch_size, n))
        inv_sqrt_n = 1.0 / math.sqrt(n)

        y_dense = (X_f64 @ H_f64.T) * inv_sqrt_n
        y_fwht = fwht_inplace(X_f64) * inv_sqrt_n
        float_err = float(np.max(np.abs(y_dense - y_fwht)))

        reps = 5 if n >= 2048 else 20
        t0 = time.perf_counter()
        for _ in range(reps):
            _ = X_f64 @ H_f64.T
        dense_ms = ((time.perf_counter() - t0) / reps) * 1000.0

        t0 = time.perf_counter()
        for _ in range(reps):
            _ = fwht_inplace(X_f64)
        fwht_ms = ((time.perf_counter() - t0) / reps) * 1000.0

        dense_macs = n * n
        fwht_adds = n * log2_n
        rows.append(
            FWHTBenchRow(
                n=n,
                int_max_abs_err=int_err,
                float_max_abs_err=float_err,
                dense_macs=dense_macs,
                fwht_adds=fwht_adds,
                op_reduction=dense_macs / float(fwht_adds),
                dense_ms=dense_ms,
                fwht_ms=fwht_ms,
                wall_speedup=dense_ms / max(fwht_ms, 1e-9),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 2. Exact Monarch / Butterfly Factorization M = P B_2 P^T B_1
# ---------------------------------------------------------------------------

class MonarchMatrix:
    """Monarch matrix M = P B_2 P^T B_1 of size N x N with N = m^2.

    B1 has shape (m, m, m): block b maps intra-block index k -> r.
    B2 has shape (m, m, m): block r maps inter-block index b -> c.
    Stores contiguous transposed views B1_T[b, k, r] and B2_T[r, b, c] for batched BLAS GEMM.
    """

    def __init__(self, B1: np.ndarray, B2: np.ndarray) -> None:
        self.B1 = np.ascontiguousarray(B1)
        self.B2 = np.ascontiguousarray(B2)
        self._B1_T = np.ascontiguousarray(B1.transpose(0, 2, 1))  # [b, k, r]
        self._B2_T = np.ascontiguousarray(B2.transpose(0, 2, 1))  # [r, b, c]

    @property
    def m(self) -> int:
        return int(self.B1.shape[0])

    @property
    def n(self) -> int:
        return self.m * self.m

    def matvec(self, X: np.ndarray) -> np.ndarray:
        """Apply M = P B_2 P^T B_1 to vector (N,) or batch (B, N) in O(2 N^{3/2}) MACs via batched GEMM."""
        is_1d = X.ndim == 1
        arr = X[None, :] if is_1d else X
        batch = arr.shape[0]
        m = self.m
        # (batch, m, m) -> [b, batch, k]
        x_blk = np.ascontiguousarray(arr.reshape(batch, m, m).transpose(1, 0, 2))
        # 1. y = B_1 x: [b, batch, r] = [b, batch, k] @ [b, k, r]
        y = np.matmul(x_blk, self._B1_T)
        # 2. z = P^T y: [r, batch, b]
        z = np.ascontiguousarray(y.transpose(2, 1, 0))
        # 3. u = B_2 z: [r, batch, c] = [r, batch, b] @ [r, b, c]
        u = np.matmul(z, self._B2_T)
        # 4. v = P u: [batch, c, r] -> (batch, N)
        v = u.transpose(1, 2, 0).reshape(batch, m * m)
        return v[0] if is_1d else v

    def to_dense(self) -> np.ndarray:
        """Materialize full N x N dense matrix for exact error inspection."""
        m = self.m
        T = np.einsum("rcb,brk->crbk", self.B2, self.B1, optimize=True)
        return T.reshape(m * m, m * m)


def monarch_project(W: np.ndarray) -> MonarchMatrix:
    """Globally optimal closed-form Frobenius projection min_{B1, B2} ||W - P B_2 P^T B_1||_F.

    Because W[(c, r), (b, k)] = B2[r, c, b] * B1[b, r, k], the problem decouples into
    m^2 independent rank-1 SVD problems of size m x m (one per (r, b) pair).
    """
    n = W.shape[0]
    m = int(round(math.sqrt(n)))
    if m * m != n or W.shape != (n, n):
        raise ValueError(f"W must be square (m^2 x m^2), got {W.shape}")

    S = W.reshape(m, m, m, m).transpose(1, 2, 0, 3)  # [r, b, c, k]
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    s0 = np.sqrt(np.maximum(s[:, :, 0], 0.0))        # [r, b]
    u0 = U[:, :, :, 0] * s0[:, :, None]              # [r, b, c]
    v0 = Vt[:, :, 0, :] * s0[:, :, None]             # [r, b, k]

    B2 = u0.transpose(0, 2, 1).copy()  # [r, c, b]
    B1 = v0.transpose(1, 0, 2).copy()  # [b, r, k]
    return MonarchMatrix(B1=B1, B2=B2)


def make_structured_monarch_plus_noise(n: int, noise_scale: float = 0.05, seed: int = 42) -> np.ndarray:
    """Create a Monarch-structured matrix with controlled dense perturbation."""
    rng = np.random.default_rng(seed)
    m = int(round(math.sqrt(n)))
    B1 = rng.standard_normal((m, m, m)) / math.sqrt(m)
    B2 = rng.standard_normal((m, m, m)) / math.sqrt(m)
    W_exact = MonarchMatrix(B1=B1, B2=B2).to_dense()
    if noise_scale == 0.0:
        return W_exact
    noise = rng.standard_normal((n, n))
    noise = noise * (noise_scale * np.linalg.norm(W_exact) / np.linalg.norm(noise))
    return W_exact + noise


@dataclass(frozen=True)
class MonarchBenchRow:
    n: int
    m: int
    exact_rel_err: float
    noisy_rel_err: float
    random_iid_rel_err: float
    dense_macs: int
    monarch_macs: int
    flop_reduction: float
    dense_ms: float
    monarch_ms: float
    wall_speedup: float


def benchmark_monarch(
    sizes: tuple[int, ...] = (64, 256, 1024, 4096),
    batch_size: int = 32,
    seed: int = 42,
) -> list[MonarchBenchRow]:
    """Benchmark exact Monarch projection, Frobenius error, FLOP reduction, and matvec speedup."""
    rng = np.random.default_rng(seed)
    rows: list[MonarchBenchRow] = []

    for n in sizes:
        m = int(round(math.sqrt(n)))
        W_exact = make_structured_monarch_plus_noise(n, noise_scale=0.0, seed=seed + n)
        M_exact = monarch_project(W_exact)
        X = rng.standard_normal((batch_size, n))
        W_rec = M_exact.to_dense()
        exact_rel_err = float(np.linalg.norm(W_exact - W_rec) / np.linalg.norm(W_exact))

        W_noisy = make_structured_monarch_plus_noise(n, noise_scale=0.05, seed=seed + n)
        M_noisy = monarch_project(W_noisy)
        noisy_rel_err = float(np.linalg.norm(W_noisy - M_noisy.to_dense()) / np.linalg.norm(W_noisy))

        W_rand = rng.standard_normal((n, n))
        M_rand = monarch_project(W_rand)
        rand_rel_err = float(np.linalg.norm(W_rand - M_rand.to_dense()) / np.linalg.norm(W_rand))

        reps = 5 if n >= 4096 else 25
        t0 = time.perf_counter()
        for _ in range(reps):
            _ = X @ W_exact.T
        dense_ms = ((time.perf_counter() - t0) / reps) * 1000.0

        t0 = time.perf_counter()
        for _ in range(reps):
            _ = M_exact.matvec(X)
        monarch_ms = ((time.perf_counter() - t0) / reps) * 1000.0

        dense_macs = n * n
        monarch_macs = 2 * m * m * m
        rows.append(
            MonarchBenchRow(
                n=n,
                m=m,
                exact_rel_err=exact_rel_err,
                noisy_rel_err=noisy_rel_err,
                random_iid_rel_err=rand_rel_err,
                dense_macs=dense_macs,
                monarch_macs=monarch_macs,
                flop_reduction=dense_macs / float(monarch_macs),
                dense_ms=dense_ms,
                monarch_ms=monarch_ms,
                wall_speedup=dense_ms / max(monarch_ms, 1e-9),
            )
        )
    return rows


if __name__ == "__main__":
    t0 = time.perf_counter()
    fwht_rows = benchmark_fwht()
    mon_rows = benchmark_monarch()
    elapsed = time.perf_counter() - t0
    print(f"FWHT + Monarch simulation completed in {elapsed:.2f}s")

    print("\n=== 1. FWHT vs Dense Sylvester Hadamard (N = 64..4096, batch=32) ===")
    print("    N | IntErr | Float64Err | Dense MACs | FWHT Adds | Op Red. | Dense(ms) | FWHT(ms) | Speedup")
    print("-" * 96)
    for r in fwht_rows:
        print(
            f"{r.n:5d} | {r.int_max_abs_err:6d} | {r.float_max_abs_err:10.2e} | "
            f"{r.dense_macs:10d} | {r.fwht_adds:9d} | {r.op_reduction:6.1f}x | "
            f"{r.dense_ms:9.3f} | {r.fwht_ms:8.3f} | {r.wall_speedup:6.2f}x"
        )

    print("\n=== 2. Exact Monarch Factorization M = P B2 P^T B1 (N = 64..4096, batch=32) ===")
    print("    N |  m | ExactErr | Noisy5%Err | RandIIDErr | Dense MACs | Mon. MACs | FLOP Red. | Dense(ms) | Mon(ms) | Speedup")
    print("-" * 114)
    for r in mon_rows:
        print(
            f"{r.n:5d} | {r.m:2d} | {r.exact_rel_err:8.2e} | {r.noisy_rel_err:10.4f} | {r.random_iid_rel_err:10.4f} | "
            f"{r.dense_macs:10d} | {r.monarch_macs:9d} | {r.flop_reduction:8.1f}x | "
            f"{r.dense_ms:9.3f} | {r.monarch_ms:7.3f} | {r.wall_speedup:6.2f}x"
        )
