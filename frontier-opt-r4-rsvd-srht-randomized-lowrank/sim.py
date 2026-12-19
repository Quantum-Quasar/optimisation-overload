"""
Halko-Martinsson-Tropp Randomized SVD (rSVD) with Subsampled Randomized
Hadamard Transform (SRHT) & Subspace Power Iteration
=======================================================================

Collapses O(m * n * min(m, n)) full SVD to O(m * n * log(n) + (m + n) * k^2)
for LoRA initialization, KV-cache SVD compression, and MoE shared-delta extraction.

Implements:
  1. Exact Full SVD baseline (`np.linalg.svd(..., full_matrices=False)`).
  2. Gaussian rSVD (`rsvd_gaussian`) with oversampling `p` and `q in {0, 1, 2}`
     QR-stabilized subspace power iterations.
  3. Vectorized Fast Walsh-Hadamard Transform (FWHT) SRHT (`fwht_rows`, `srht_sketch`)
     + SRHT rSVD (`rsvd_srht`) with `q in {0, 1, 2}` power iterations.

All benchmarks are 100% deterministic (seeded `np.random.default_rng`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


def fwht_rows(X: np.ndarray) -> np.ndarray:
    """
    Vectorized Fast Walsh-Hadamard Transform along the last axis (rows of X).
    Requires `n = X.shape[-1]` to be a power of 2.
    Returns normalized `(X @ H_n) / sqrt(n)` in O(m * n * log2(n)) operations.
    """
    m, n = X.shape
    assert n > 0 and (n & (n - 1)) == 0, f"FWHT requires power-of-2 width, got {n}"
    out = X.astype(np.float64, copy=True)
    h = 1
    while h < n:
        out = out.reshape(m, -1, 2 * h)
        a = out[:, :, :h].copy()
        b = out[:, :, h:]
        out[:, :, :h] = a + b
        out[:, :, h:] = a - b
        h *= 2
    out = out.reshape(m, n)
    out *= 1.0 / math.sqrt(n)
    return out


def srht_sketch(A: np.ndarray, l: int, rng: np.random.Generator) -> np.ndarray:
    """
    Subsampled Randomized Hadamard Transform (SRHT) sketch:
      Y = sqrt(n / l) * A @ D @ H_n @ R^T
    where:
      - D is a random +-1 Rademacher diagonal matrix,
      - H_n is the normalized Walsh-Hadamard orthogonal matrix (applied via FWHT),
      - R selects `l` columns uniformly without replacement.
    Total cost: O(m * n * log2(n)) instead of O(m * n * l).
    """
    m, n = A.shape
    # Pad n to next power of 2 if needed
    n_pad = 1 << (n - 1).bit_length()
    if n_pad != n:
        A_pad = np.zeros((m, n_pad), dtype=np.float64)
        A_pad[:, :n] = A
    else:
        A_pad = A

    signs = rng.choice(np.array([-1.0, 1.0]), size=n_pad)
    # Apply random diagonal sign flip D
    AD = A_pad * signs[np.newaxis, :]
    # Apply fast Walsh-Hadamard transform H_n
    ADH = fwht_rows(AD)
    # Subsample l columns without replacement
    cols = rng.choice(n_pad, size=l, replace=False)
    return ADH[:, cols] * math.sqrt(n_pad / l)


def _power_iterate_qr(A: np.ndarray, Y: np.ndarray, q: int) -> np.ndarray:
    """
    Halko-Martinsson-Tropp Algorithm 4.4: Randomized Subspace Iteration with
    QR orthogonalization at every half-step to prevent floating-point loss
    of small singular values.
    """
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(q):
        Z, _ = np.linalg.qr(A.T @ Q, mode="reduced")
        Q, _ = np.linalg.qr(A @ Z, mode="reduced")
    return Q


def rsvd_gaussian(
    A: np.ndarray,
    k: int,
    p: int = 8,
    q: int = 1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halko-Martinsson-Tropp rSVD with dense Gaussian sketch."""
    rng = np.random.default_rng(seed)
    m, n = A.shape
    l = min(k + p, min(m, n))
    Omega = rng.standard_normal((n, l))
    Y = A @ Omega
    Q = _power_iterate_qr(A, Y, q)
    B = Q.T @ A
    Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    return U[:, :k], S[:k], Vt[:k, :]


def rsvd_srht(
    A: np.ndarray,
    k: int,
    p: int = 8,
    q: int = 1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halko-Martinsson-Tropp rSVD with FWHT-SRHT sketch."""
    rng = np.random.default_rng(seed)
    m, n = A.shape
    l = min(k + p, min(m, n))
    Y = srht_sketch(A, l, rng)
    Q = _power_iterate_qr(A, Y, q)
    B = Q.T @ A
    Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    return U[:, :k], S[:k], Vt[:k, :]


def make_synthetic_matrix(
    m: int,
    n: int,
    spectrum: str,
    exact_rank: int = 32,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct deterministic test matrices with known ground-truth singular values:
      - 'lora_exact_rank': exact rank-32 LoRA weight delta (sigma_i = 1..0.5, rest 0)
      - 'kv_powerlaw_1p2': KV-cache / attention weight matrix with sigma_i = (i+1)^(-1.2)
      - 'moe_slow_decay_0p6': heavy-tailed MoE shared-delta with sigma_i = (i+1)^(-0.6)
    Returns `(A, true_singular_values)`.
    """
    rng = np.random.default_rng(seed)
    r = min(m, n)
    if spectrum == "lora_exact_rank":
        # Fast exact rank-r construction via QR on thin matrices
        U0, _ = np.linalg.qr(rng.standard_normal((m, exact_rank)), mode="reduced")
        V0, _ = np.linalg.qr(rng.standard_normal((n, exact_rank)), mode="reduced")
        s_top = np.linspace(10.0, 1.0, exact_rank)
        A = (U0 * s_top[np.newaxis, :]) @ V0.T
        s_full = np.zeros(r, dtype=np.float64)
        s_full[:exact_rank] = s_top
        return A, s_full

    # For full-rank power-law spectra, construct via fast random orthogonal factors
    # using householder/QR once (cached per call)
    Q1, _ = np.linalg.qr(rng.standard_normal((m, r)), mode="reduced")
    Q2, _ = np.linalg.qr(rng.standard_normal((n, r)), mode="reduced")
    idx = np.arange(1, r + 1, dtype=np.float64)
    if spectrum == "kv_powerlaw_1p2":
        s = idx ** (-1.2)
    elif spectrum == "moe_slow_decay_0p6":
        s = idx ** (-0.6)
    else:
        raise ValueError(f"Unknown spectrum: {spectrum}")
    A = (Q1 * s[np.newaxis, :]) @ Q2.T
    return A, s


@dataclass(frozen=True)
class BenchmarkRow:
    workload: str
    method: str
    q: int
    time_ms: float
    speedup_vs_svd: float
    rel_frob_err: float
    opt_frob_err: float
    err_ratio_vs_opt: float


def relative_frob_error(A: np.ndarray, U: np.ndarray, S: np.ndarray, Vt: np.ndarray) -> float:
    A_hat = (U * S[np.newaxis, :]) @ Vt
    return float(np.linalg.norm(A - A_hat, ord="fro") / np.linalg.norm(A, ord="fro"))


def run_benchmark(m: int = 1024, n: int = 1024, k: int = 32, p: int = 8) -> List[BenchmarkRow]:
    rows: List[BenchmarkRow] = []
    workloads = [
        ("lora_exact_rank", "LoRA-ExactRank32"),
        ("kv_powerlaw_1p2", "KV-PowerLaw-1.2"),
        ("moe_slow_decay_0p6", "MoE-SlowDecay-0.6"),
    ]

    for spec_key, label in workloads:
        A, true_s = make_synthetic_matrix(m, n, spec_key, exact_rank=k, seed=123)
        norm_A = float(np.linalg.norm(true_s))
        opt_err = float(np.linalg.norm(true_s[k:]) / norm_A)

        # 1. Exact Full SVD baseline
        t0 = time.perf_counter()
        U_ex, S_ex, Vt_ex = np.linalg.svd(A, full_matrices=False)
        svd_ms = (time.perf_counter() - t0) * 1e3
        ex_err = relative_frob_error(A, U_ex[:, :k], S_ex[:k], Vt_ex[:k, :])
        rows.append(
            BenchmarkRow(
                workload=label,
                method="Full-SVD",
                q=0,
                time_ms=svd_ms,
                speedup_vs_svd=1.0,
                rel_frob_err=ex_err,
                opt_frob_err=opt_err,
                err_ratio_vs_opt=1.0 if opt_err == 0.0 else ex_err / opt_err,
            )
        )

        # 2. Gaussian rSVD & FWHT-SRHT rSVD across q in {0, 1, 2}
        for method_name, fn in (("Gaussian-rSVD", rsvd_gaussian), ("SRHT-rSVD", rsvd_srht)):
            for q in (0, 1, 2):
                t0 = time.perf_counter()
                U, S, Vt = fn(A, k=k, p=p, q=q, seed=42)
                dt_ms = (time.perf_counter() - t0) * 1e3
                err = relative_frob_error(A, U, S, Vt)
                ratio = (err / opt_err) if opt_err > 1e-12 else (1.0 if err < 1e-11 else float("inf"))
                rows.append(
                    BenchmarkRow(
                        workload=label,
                        method=method_name,
                        q=q,
                        time_ms=dt_ms,
                        speedup_vs_svd=svd_ms / max(1e-6, dt_ms),
                        rel_frob_err=err,
                        opt_frob_err=opt_err,
                        err_ratio_vs_opt=ratio,
                    )
                )
    return rows


def format_report(rows: List[BenchmarkRow]) -> str:
    lines = [
        "=== Halko-Martinsson-Tropp rSVD + FWHT-SRHT Benchmark (1024x1024, k=32, p=8) ===",
        f"{'Workload':<18} {'Method':<14} {'q':>2} {'Time(ms)':>9} {'Speedup':>8} "
        f"{'RelFrob':>10} {'OptFrob':>10} {'Err/OPT':>8}",
    ]
    for r in rows:
        lines.append(
            f"{r.workload:<18} {r.method:<14} {r.q:>2} {r.time_ms:>9.2f} {r.speedup_vs_svd:>7.1f}x "
            f"{r.rel_frob_err:>10.2e} {r.opt_frob_err:>10.2e} {r.err_ratio_vs_opt:>7.4f}x"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_report(run_benchmark()))
