"""Exact NTT, Karatsuba, and Overlap-Save Block FFT Long-Convolution Simulator.

Implements & benchmarks for Hyena / Long-Conv sequence models across N = 64..16384:
  (a) Naive O(N^2) causal convolution (exact modular Z_p reference)
  (b) Exact iterative radix-2 bit-reversed NTT + inverse NTT over Z_p
      (p = 998244353 = 119 * 2^23 + 1, primitive root g = 3) — bit-exact 0 error!
  (c) Karatsuba recursive polynomial multiplication O(N^1.585) over Z_p — bit-exact 0 error!
  (d) Full-sequence Cooley-Tukey FFT O(N log N) and Overlap-Save Block FFT O(N log L)
      for fixed kernel length L << N.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

NTT_MOD: int = 998244353  # 119 * 2^23 + 1
NTT_PRIMITIVE_ROOT: int = 3


@dataclass(frozen=True)
class ConvBenchRow:
    """Benchmark row for a sequence length N."""

    N: int
    naive_ms: float
    karatsuba_ms: float
    ntt_ms: float
    fft_ms: float
    ntt_max_err: int
    karatsuba_max_err: int
    fft_float_drift: float
    speedup_ntt_vs_naive: float
    speedup_karatsuba_vs_naive: float
    speedup_fft_vs_naive: float


@dataclass(frozen=True)
class OverlapSaveRow:
    """Benchmark row for Overlap-Save O(N log L) vs Full FFT O(N log N) and Naive O(N L)."""

    N: int
    L: int
    naive_ms: float
    full_fft_ms: float
    overlap_save_ms: float
    max_abs_err: float
    speedup_os_vs_naive: float
    speedup_os_vs_full_fft: float


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _bit_reverse_indices(n: int) -> np.ndarray:
    bits = n.bit_length() - 1
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev = (rev << 1) | ((idx >> b) & 1)
    return rev


def naive_causal_conv_mod(x: np.ndarray, h: np.ndarray, mod: int = NTT_MOD) -> np.ndarray:
    """Exact O(N * L) causal convolution in Z_mod: y[t] = sum_{j=0}^{min(t, L-1)} h[j] * x[t-j] mod p."""
    n = len(x)
    m = len(h)
    x_mod = np.asarray(x, dtype=np.int64) % mod
    h_mod = np.asarray(h, dtype=np.int64) % mod
    out = np.zeros(n, dtype=np.int64)
    # Vectorized over output positions per kernel tap: exact O(N * L) with zero int64 overflow
    for j in range(m):
        hj = int(h_mod[j])
        if hj == 0:
            continue
        out[j:] = (out[j:] + (x_mod[: n - j] * hj) % mod) % mod
    return out


def ntt_transform(a: np.ndarray, invert: bool = False, mod: int = NTT_MOD, root: int = NTT_PRIMITIVE_ROOT) -> np.ndarray:
    """Iterative radix-2 bit-reversed Cooley-Tukey NTT / inverse NTT over Z_mod (vectorized int64)."""
    n = len(a)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"NTT length must be a power of 2, got {n}")
    arr = (np.asarray(a, dtype=np.int64) % mod)[_bit_reverse_indices(n)].copy()

    length = 2
    while length <= n:
        half = length >> 1
        wlen = pow(root, (mod - 1) // length, mod)
        if invert:
            wlen = pow(wlen, mod - 2, mod)
        # Precompute twiddle vector of length `half`: [1, wlen, wlen^2, ..., wlen^(half-1)]
        twiddles = np.empty(half, dtype=np.int64)
        w = 1
        for j in range(half):
            twiddles[j] = w
            w = (w * wlen) % mod

        view = arr.reshape(-1, length)
        u = view[:, :half].copy()
        v = (view[:, half:] * twiddles) % mod
        view[:, :half] = (u + v) % mod
        view[:, half:] = (u - v + mod) % mod
        length <<= 1

    if invert:
        n_inv = pow(n, mod - 2, mod)
        arr = (arr * n_inv) % mod
    return arr


def ntt_causal_conv(x: np.ndarray, h: np.ndarray, mod: int = NTT_MOD) -> np.ndarray:
    """Exact O(N log N) causal convolution via radix-2 NTT over Z_998244353 (bit-exact 0 error)."""
    n = len(x)
    m = len(h)
    size = _next_pow2(n + m - 1)
    fa = np.zeros(size, dtype=np.int64)
    fb = np.zeros(size, dtype=np.int64)
    fa[:n] = np.asarray(x, dtype=np.int64) % mod
    fb[:m] = np.asarray(h, dtype=np.int64) % mod
    fa_hat = ntt_transform(fa, invert=False, mod=mod)
    fb_hat = ntt_transform(fb, invert=False, mod=mod)
    fc_hat = (fa_hat * fb_hat) % mod
    fc = ntt_transform(fc_hat, invert=True, mod=mod)
    return fc[:n]


def _poly_mul_direct_mod(a: np.ndarray, b: np.ndarray, mod: int = NTT_MOD) -> np.ndarray:
    na, nb = len(a), len(b)
    out = np.zeros(na + nb - 1, dtype=np.int64)
    for j in range(nb):
        bj = int(b[j])
        if bj != 0:
            out[j : j + na] = (out[j : j + na] + (a * bj) % mod) % mod
    return out


def karatsuba_poly_mul_mod(
    a: np.ndarray, b: np.ndarray, mod: int = NTT_MOD, leaf_size: int = 256
) -> np.ndarray:
    """Exact O(N^1.585) Karatsuba recursive polynomial multiplication over Z_mod."""
    n = len(a)
    if n <= leaf_size:
        return _poly_mul_direct_mod(a, b, mod)
    mid = n >> 1
    a0, a1 = a[:mid], a[mid:]
    b0, b1 = b[:mid], b[mid:]

    z0 = karatsuba_poly_mul_mod(a0, b0, mod, leaf_size)
    z2 = karatsuba_poly_mul_mod(a1, b1, mod, leaf_size)
    s_a = (a0 + a1) % mod
    s_b = (b0 + b1) % mod
    z1 = (karatsuba_poly_mul_mod(s_a, s_b, mod, leaf_size) - z0 - z2) % mod

    out = np.zeros(2 * n - 1, dtype=np.int64)
    out[: len(z0)] = (out[: len(z0)] + z0) % mod
    out[mid : mid + len(z1)] = (out[mid : mid + len(z1)] + z1) % mod
    out[2 * mid : 2 * mid + len(z2)] = (out[2 * mid : 2 * mid + len(z2)] + z2) % mod
    return out


def karatsuba_causal_conv(x: np.ndarray, h: np.ndarray, mod: int = NTT_MOD, leaf_size: int = 256) -> np.ndarray:
    """Exact O(N^1.585) causal convolution via Karatsuba recursion over Z_mod."""
    n = len(x)
    m = len(h)
    size = _next_pow2(max(n, m))
    pa = np.zeros(size, dtype=np.int64)
    pb = np.zeros(size, dtype=np.int64)
    pa[:n] = np.asarray(x, dtype=np.int64) % mod
    pb[:m] = np.asarray(h, dtype=np.int64) % mod
    prod = karatsuba_poly_mul_mod(pa, pb, mod=mod, leaf_size=leaf_size)
    return prod[:n]


def full_fft_causal_conv(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Full-sequence Cooley-Tukey real FFT causal convolution in float64: O(N log N)."""
    n = len(x)
    m = len(h)
    size = _next_pow2(n + m - 1)
    y = np.fft.irfft(np.fft.rfft(x, n=size) * np.fft.rfft(h, n=size), n=size)
    return y[:n]


def overlap_save_fft_causal_conv(x: np.ndarray, h: np.ndarray, block_fft_size: int | None = None) -> np.ndarray:
    """Overlap-Save Block FFT causal convolution: O(N log L) for kernel length L << N."""
    n = len(x)
    L = len(h)
    if L >= n:
        return full_fft_causal_conv(x, h)
    b_fft = _next_pow2(2 * L) if block_fft_size is None else block_fft_size
    if b_fft <= L:
        raise ValueError("block_fft_size must strictly exceed kernel length L.")
    step = b_fft - L + 1
    H_hat = np.fft.rfft(h, n=b_fft)

    n_blocks = (n + step - 1) // step
    total_len = (n_blocks - 1) * step + b_fft
    x_pad = np.zeros(total_len, dtype=np.float64)
    x_pad[L - 1 : L - 1 + n] = x
    # Zero-copy strided 2D view of overlapping blocks: shape (n_blocks, b_fft)
    blocks = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(n_blocks, b_fft),
        strides=(step * x_pad.strides[0], x_pad.strides[0]),
    )
    y_blocks = np.fft.irfft(np.fft.rfft(blocks, axis=1) * H_hat, n=b_fft, axis=1)
    return y_blocks[:, L - 1 :].reshape(-1)[:n].copy()


def _median_ms(fn, repeats: int = 3) -> Tuple[np.ndarray, float]:
    times = []
    res = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    assert res is not None
    return res, float(np.median(times))


def run_long_conv_sweep(
    lengths: Tuple[int, ...] = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384),
    seed: int = 42,
) -> List[ConvBenchRow]:
    """Benchmark Naive O(N^2), Karatsuba O(N^1.585), Exact NTT O(N log N), and FFT across N = 64..16384."""
    rng = np.random.default_rng(seed)
    rows: List[ConvBenchRow] = []
    for n in lengths:
        # Moderate integer inputs in [0, 1000] so exact unreduced sum < 1000^2 * 16384 = 1.6e10 < NTT_MOD?
        # Keep inputs in [0, 200] so max unreduced causal sum <= 200^2 * 16384 = 6.55e8 < 998244353 (exact Z == Z_p!)
        x = rng.integers(0, 200, size=n, dtype=np.int64)
        h = rng.integers(0, 200, size=n, dtype=np.int64)
        x_f = x.astype(np.float64)
        h_f = h.astype(np.float64)
        reps = 5 if n <= 2048 else 3

        y_naive, t_naive = _median_ms(lambda: naive_causal_conv_mod(x, h), repeats=reps)
        y_kara, t_kara = _median_ms(lambda: karatsuba_causal_conv(x, h), repeats=reps)
        y_ntt, t_ntt = _median_ms(lambda: ntt_causal_conv(x, h), repeats=reps)
        y_fft, t_fft = _median_ms(lambda: full_fft_causal_conv(x_f, h_f), repeats=reps)

        ntt_err = int(np.max(np.abs(y_ntt - y_naive)))
        kara_err = int(np.max(np.abs(y_kara - y_naive)))
        fft_drift = float(np.max(np.abs(y_fft - y_naive.astype(np.float64))))

        rows.append(
            ConvBenchRow(
                N=n,
                naive_ms=t_naive,
                karatsuba_ms=t_kara,
                ntt_ms=t_ntt,
                fft_ms=t_fft,
                ntt_max_err=ntt_err,
                karatsuba_max_err=kara_err,
                fft_float_drift=fft_drift,
                speedup_ntt_vs_naive=t_naive / t_ntt,
                speedup_karatsuba_vs_naive=t_naive / t_kara,
                speedup_fft_vs_naive=t_naive / t_fft,
            )
        )
    return rows


def run_overlap_save_sweep(
    lengths: Tuple[int, ...] = (1024, 4096, 16384),
    kernel_len: int = 128,
    seed: int = 99,
) -> List[OverlapSaveRow]:
    """Benchmark Overlap-Save O(N log L) vs Full FFT O(N log N) and Naive O(N L)."""
    rng = np.random.default_rng(seed)
    rows: List[OverlapSaveRow] = []
    for n in lengths:
        x = rng.standard_normal(n)
        h = rng.standard_normal(kernel_len)
        y_ref, t_naive = _median_ms(lambda: np.convolve(x, h)[:n], repeats=5)
        y_full, t_full = _median_ms(lambda: full_fft_causal_conv(x, h), repeats=5)
        y_os, t_os = _median_ms(lambda: overlap_save_fft_causal_conv(x, h), repeats=5)
        err = float(np.max(np.abs(y_os - y_ref)))
        rows.append(
            OverlapSaveRow(
                N=n,
                L=kernel_len,
                naive_ms=t_naive,
                full_fft_ms=t_full,
                overlap_save_ms=t_os,
                max_abs_err=err,
                speedup_os_vs_naive=t_naive / t_os,
                speedup_os_vs_full_fft=t_full / t_os,
            )
        )
    return rows


def measure_large_dynamic_range_fft_drift(n: int = 4096, seed: int = 7) -> Tuple[int, float]:
    """Demonstrate floating-point FFT rounding drift vs bit-exact 0 NTT error at high integer dynamic range."""
    rng = np.random.default_rng(seed)
    # Values up to 10^6: exact products ~10^12, sum ~10^15 -> exceeds float64 53-bit mantissa (9e15)!
    x = rng.integers(0, 50_000_000, size=n, dtype=np.int64)
    h = rng.integers(0, 50_000_000, size=n, dtype=np.int64)
    # Compare mod NTT_MOD against exact modular NTT, and compare unreduced exact Python int sum at index N-1 vs FFT
    y_ntt = ntt_causal_conv(x, h)
    y_naive_mod = naive_causal_conv_mod(x, h)
    ntt_err = int(np.max(np.abs(y_ntt - y_naive_mod)))

    # Exact arbitrary-precision last causal entry vs float64 FFT
    exact_last = sum(int(x[j]) * int(h[n - 1 - j]) for j in range(n))
    fft_last = float(full_fft_causal_conv(x.astype(np.float64), h.astype(np.float64))[n - 1])
    fft_abs_err = float(abs(int(round(fft_last)) - exact_last))
    return ntt_err, fft_abs_err


def main() -> None:
    print(f"=== Long-Conv Benchmark (Z_p NTT p={NTT_MOD}, g={NTT_PRIMITIVE_ROOT}, N=64..16384) ===\n")
    rows = run_long_conv_sweep()
    header = (
        f"{'N':>6} | {'Naive':>8} | {'Karatsuba':>9} | {'NTT':>8} | {'FFT':>7} | "
        f"{'NTT/Nve':>7} | {'FFT/Nve':>7} | {'NTT Err':>7} | {'FFT Drift':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.N:6d} | {r.naive_ms:6.2f}ms | {r.karatsuba_ms:7.2f}ms | {r.ntt_ms:6.2f}ms | "
            f"{r.fft_ms:5.2f}ms | {r.speedup_ntt_vs_naive:6.2f}x | {r.speedup_fft_vs_naive:6.1f}x | "
            f"{r.ntt_max_err:7d} | {r.fft_float_drift:9.2e}"
        )

    ntt_err_hi, fft_err_hi = measure_large_dynamic_range_fft_drift(n=4096)
    print(
        f"\nHigh Dynamic-Range Drift Test (N=4096, values in [0, 5e7]): "
        f"NTT max error = {ntt_err_hi} (bit-exact) vs Float64 FFT error = {fft_err_hi:.2f} (integer corruption!)"
    )

    print("\n=== Overlap-Save Block FFT (L=128) vs Full FFT & Naive ===")
    for osr in run_overlap_save_sweep(lengths=(1024, 4096, 16384), kernel_len=128):
        print(
            f"  N={osr.N:5d}, L={osr.L:3d}: OS={osr.overlap_save_ms:5.2f}ms, "
            f"FullFFT={osr.full_fft_ms:5.2f}ms, Naive={osr.naive_ms:5.2f}ms | "
            f"OS vs Naive={osr.speedup_os_vs_naive:5.2f}x | max_err={osr.max_abs_err:.2e}"
        )


if __name__ == "__main__":
    main()
