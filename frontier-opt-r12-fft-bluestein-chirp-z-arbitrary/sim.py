"""Bluestein's Chirp-Z Transform (O(N log N) Arbitrary-Length Exact DFT) Simulator
(`frontier-opt-r12-fft-bluestein-chirp-z-arbitrary`).

Implements from scratch (NO `np.fft` inside the core FFT/Bluestein algorithms!):
1. Naive O(N^2) DFT (`naive_dft`): exact reference matrix-vector DFT.
2. Scratch Iterative Radix-2 Cooley-Tukey FFT (`radix2_fft`, `radix2_ifft`): pure NumPy
   bit-reversal + log2(M) butterfly stages for any power-of-2 length M.
3. Bluestein's Chirp-Z Transform (`bluestein_dft`, `bluestein_idft`, `bluestein_czt`):
   rewrites `n * k = (n^2 + k^2 - (k - n)^2) / 2` to reduce ANY length-N DFT (including
   large primes N = 257, 509, 1009, 2003) to a length-M >= 2N - 1 power-of-2 convolution!

Benchmarks accuracy (< 1e-10 vs naive DFT and np.fft.fft), Parseval energy conservation,
round-trip IDFT exactness, and FLOP + wall-clock speedup over O(N^2) naive DFT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List
import math
import time
import numpy as np


def next_pow2_bluestein(N: int) -> int:
    """Minimal power of 2 M >= 2*N - 1 (satisfies 2*N - 1 <= M < 4*N)."""
    assert N >= 1
    target = 2 * N - 1
    return 1 << (target - 1).bit_length()


def naive_dft(x: np.ndarray) -> np.ndarray:
    """Exact O(N^2) direct DFT: X[k] = sum_{n=0}^{N-1} x[n] * exp(-2*pi*i*k*n / N)."""
    x = np.asarray(x, dtype=np.complex128)
    N = x.shape[0]
    n = np.arange(N, dtype=np.float64)
    k = n[:, None]
    W = np.exp((-2.0j * math.pi / float(N)) * (k * n[None, :]))
    return W @ x


def _bit_reverse_indices(M: int) -> np.ndarray:
    """Compute bit-reversal permutation indices for power-of-2 length M."""
    bits = M.bit_length() - 1
    idx = np.arange(M, dtype=np.int64)
    rev = np.zeros(M, dtype=np.int64)
    for _ in range(bits):
        rev = (rev << 1) | (idx & 1)
        idx >>= 1
    return rev


def radix2_fft(x: np.ndarray) -> np.ndarray:
    """Scratch iterative Radix-2 Cooley-Tukey FFT for power-of-2 length M (zero np.fft calls)."""
    x = np.asarray(x, dtype=np.complex128)
    M = x.shape[0]
    assert M >= 1 and (M & (M - 1)) == 0, f"M={M} must be a power of 2"
    if M == 1:
        return x.copy()

    a = x[_bit_reverse_indices(M)].copy()
    half = 1
    while half < M:
        step = half * 2
        angles = (-2.0j * math.pi / float(step)) * np.arange(half, dtype=np.float64)
        twiddles = np.exp(angles)  # [half]
        a_view = a.reshape(-1, step)
        u = a_view[:, :half].copy()
        v = a_view[:, half:] * twiddles[None, :]
        a_view[:, :half] = u + v
        a_view[:, half:] = u - v
        half = step
    return a


def radix2_ifft(X: np.ndarray) -> np.ndarray:
    """Scratch iterative Radix-2 IFFT via conjugate symmetry (Theorem 10)."""
    X = np.asarray(X, dtype=np.complex128)
    M = X.shape[0]
    return np.conj(radix2_fft(np.conj(X))) / float(M)


def bluestein_dft(x: np.ndarray) -> np.ndarray:
    """Exact O(N log N) DFT for arbitrary length N using Bluestein's Chirp-Z convolution."""
    x = np.asarray(x, dtype=np.complex128)
    N = x.shape[0]
    if N <= 1:
        return x.copy()
    # If already a power of 2, scratch radix-2 applies directly
    if (N & (N - 1)) == 0:
        return radix2_fft(x)

    M = next_pow2_bluestein(N)
    n = np.arange(N, dtype=np.int64)
    # Use (n^2 mod 2N) to keep phase argument bounded in [0, 2*pi) for full FP64 accuracy
    n2_mod = (n * n) % (2 * N)
    chirp = np.exp((-1.0j * math.pi / float(N)) * n2_mod.astype(np.float64))

    a = np.zeros(M, dtype=np.complex128)
    a[:N] = x * chirp

    b = np.zeros(M, dtype=np.complex128)
    b[0] = np.conj(chirp[0])
    b[1:N] = np.conj(chirp[1:N])
    b[M - N + 1 :] = np.conj(chirp[N - 1 : 0 : -1])

    conv = radix2_ifft(radix2_fft(a) * radix2_fft(b))
    return chirp * conv[:N]


def bluestein_idft(X: np.ndarray) -> np.ndarray:
    """Exact O(N log N) Inverse DFT via conjugate Bluestein (Theorem 10)."""
    X = np.asarray(X, dtype=np.complex128)
    N = X.shape[0]
    if N == 0:
        return X.copy()
    return np.conj(bluestein_dft(np.conj(X))) / float(N)


def bluestein_czt(x: np.ndarray, M_out: int, W: complex, A: complex = 1.0 + 0.0j) -> np.ndarray:
    """General Bluestein Chirp-Z Transform along an arbitrary z-plane spiral contour:
      X[k] = sum_{n=0}^{N-1} x[n] * A^(-n) * W^(n * k),  for k = 0 .. M_out - 1.
    """
    x = np.asarray(x, dtype=np.complex128)
    N = x.shape[0]
    L = 1 << (N + M_out - 2).bit_length() if (N + M_out - 1) > 1 else 1

    n = np.arange(N, dtype=np.float64)
    k = np.arange(M_out, dtype=np.float64)

    # W^(n*k) = W^(n^2/2) * W^(k^2/2) * W^(-(k-n)^2/2)
    a = np.zeros(L, dtype=np.complex128)
    a[:N] = x * (A ** (-n)) * (W ** (0.5 * n * n))

    b = np.zeros(L, dtype=np.complex128)
    b[:M_out] = W ** (-0.5 * k * k)
    if N > 1:
        neg_idx = np.arange(1, N, dtype=np.float64)
        b[L - N + 1 :] = W ** (-0.5 * (neg_idx[::-1] ** 2))

    conv = radix2_ifft(radix2_fft(a) * radix2_fft(b))
    return (W ** (0.5 * k * k)) * conv[:M_out]


@dataclass
class PrimeBenchmarkRow:
    N: int
    M_pad: int
    err_vs_naive: float
    err_vs_npfft: float
    roundtrip_err: float
    parseval_rel_err: float
    naive_flops: int
    bluestein_flops: int
    flop_speedup: float
    naive_ms: float
    bluestein_ms: float
    wall_speedup: float


def run_benchmark_suite(prime_lengths: Tuple[int, ...] = (257, 509, 1009, 2003)) -> List[PrimeBenchmarkRow]:
    """Benchmark Bluestein Chirp-Z DFT vs Naive O(N^2) DFT on prime lengths."""
    rows: List[PrimeBenchmarkRow] = []
    for idx, N in enumerate(prime_lengths):
        rng = np.random.default_rng(100 + idx)
        x = rng.standard_normal(N) + 1.0j * rng.standard_normal(N)
        M = next_pow2_bluestein(N)
        log2_M = M.bit_length() - 1

        # Warmup once for clean timing
        _ = bluestein_dft(x)

        t0 = time.perf_counter()
        X_naive = naive_dft(x)
        naive_ms = (time.perf_counter() - t0) * 1000.0

        reps = 5
        t1 = time.perf_counter()
        for _ in range(reps):
            X_blu = bluestein_dft(x)
        bluestein_ms = ((time.perf_counter() - t1) * 1000.0) / float(reps)

        X_np = np.fft.fft(x)
        x_rec = bluestein_idft(X_blu)

        err_naive = float(np.max(np.abs(X_blu - X_naive)))
        err_np = float(np.max(np.abs(X_blu - X_np)))
        rt_err = float(np.max(np.abs(x_rec - x)))

        e_time = float(np.sum(np.abs(x) ** 2))
        e_freq = float(np.sum(np.abs(X_blu) ** 2)) / float(N)
        parseval_err = abs(e_freq - e_time) / e_time

        # Analytical real FLOPs:
        # Naive DFT: N^2 complex mul-adds = 8 * N^2 real FLOPs
        # Bluestein: 3 radix-2 FFTs of size M (3 * 5 * M * log2 M) + 2N+M complex muls (6*(2N+M))
        naive_flops = 8 * N * N
        blu_flops = 3 * 5 * M * log2_M + 6 * (2 * N + M)

        rows.append(PrimeBenchmarkRow(
            N=N,
            M_pad=M,
            err_vs_naive=err_naive,
            err_vs_npfft=err_np,
            roundtrip_err=rt_err,
            parseval_rel_err=parseval_err,
            naive_flops=naive_flops,
            bluestein_flops=blu_flops,
            flop_speedup=float(naive_flops) / float(blu_flops),
            naive_ms=naive_ms,
            bluestein_ms=bluestein_ms,
            wall_speedup=naive_ms / max(bluestein_ms, 1e-9),
        ))
    return rows


if __name__ == "__main__":
    print("=== Bluestein Chirp-Z O(N log N) DFT vs Naive O(N^2) DFT on Prime Lengths ===")
    for r in run_benchmark_suite():
        print(
            f"N={r.N:4d} (M={r.M_pad:4d}) | err_naive={r.err_vs_naive:.2e} err_np={r.err_vs_npfft:.2e} "
            f"rt={r.roundtrip_err:.2e} parseval={r.parseval_rel_err:.2e} | "
            f"FLOP_speedup={r.flop_speedup:5.2f}x | wall: {r.naive_ms:6.2f}ms -> {r.bluestein_ms:5.2f}ms "
            f"({r.wall_speedup:5.1f}x faster)"
        )
