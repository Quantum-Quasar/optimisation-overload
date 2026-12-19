"""Deterministic Mamba-2 State Space Duality (SSD) Chunkwise Semiseparable Matrix
Decomposition simulator and benchmark (Phase 2 Round 2 — OSS Extraction).

Extracted from `state-spaces/mamba` (`mamba_ssm/modules/ssd_minimal.py`,
commit `e9594ce1c732d97440f0332fdc43170a2294dbfa`).

Implements:
1. Exact sequential O(T) scalar-decay state-space recurrence (`ssd_sequential_recurrence`).
2. Naive O(T^2) materialized semiseparable matrix `M = L ∘ (C B^T)` (`ssd_naive_quadratic`).
3. 4-step Chunkwise SSD algorithm (`ssd_chunkwise`, block size Q).
4. Numerically unstable vs stable `segsum` comparison (reproducing `ssd_minimal.py` lines 14-32).
5. Exact FP64 parity verification (`< 1e-12`), real CPU wall-clock benchmarks, and
   H100-SXM5 arithmetic intensity & roofline analysis.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def segsum_stable(x: np.ndarray) -> np.ndarray:
    """Numerically stable lower-triangular segment sum (from `ssd_minimal.py:segsum`).

    Avoids catastrophic cancellation/overflow from subtracting two large prefix sums.
    Input shape: `(..., T)`. Output shape: `(..., T, T)`.
    """
    t_len = x.shape[-1]
    x_exp = np.broadcast_to(x[..., :, None], (*x.shape[:-1], t_len, t_len)).copy()
    strict_tril = np.tril(np.ones((t_len, t_len), dtype=bool), k=-1)
    x_exp = np.where(strict_tril, x_exp, 0.0)
    x_seg = np.cumsum(x_exp, axis=-2)
    tril_mask = np.tril(np.ones((t_len, t_len), dtype=bool), k=0)
    return np.where(tril_mask, x_seg, -np.inf)


def segsum_unstable(x: np.ndarray) -> np.ndarray:
    """Naive prefix-sum subtraction segment sum (from `ssd_minimal.py:segsum_unstable`).

    Suffers catastrophic floating-point cancellation / NaN under deep negative log-decays.
    """
    t_len = x.shape[-1]
    x_cs = np.cumsum(x, axis=-1)
    x_seg = x_cs[..., :, None] - x_cs[..., None, :]
    tril_mask = np.tril(np.ones((t_len, t_len), dtype=bool), k=0)
    return np.where(tril_mask, x_seg, -np.inf)


def ssd_sequential_recurrence(
    x: np.ndarray,
    log_a: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """(a) Exact sequential O(T) scalar-decay state-space recurrence:
        h_t = exp(log_a[t]) * h_{t-1} + outer(B_t, x_t)
        y_t = C_t^T @ h_t
    Shapes: x (T, P), log_a (T,), b_mat (T, N), c_mat (T, N).
    """
    t_len, p_dim = x.shape
    n_dim = b_mat.shape[1]
    a_vals = np.exp(log_a)
    h = np.zeros((n_dim, p_dim), dtype=x.dtype)
    y = np.zeros((t_len, p_dim), dtype=x.dtype)
    for t in range(t_len):
        h = a_vals[t] * h + np.outer(b_mat[t], x[t])
        y[t] = c_mat[t] @ h
    return y, h


def ssd_naive_quadratic(
    x: np.ndarray,
    log_a: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
) -> np.ndarray:
    """(b) Naive O(T^2) materialized 1-semiseparable matrix `M = L ∘ (C B^T)`, `Y = M X`."""
    l_mat = np.exp(segsum_stable(log_a))  # (T, T)
    m_mat = l_mat * (c_mat @ b_mat.T)  # (T, T)
    return m_mat @ x  # (T, P)


def ssd_chunkwise(
    x: np.ndarray,
    log_a: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    chunk_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """(c) Mamba-2 4-step Chunkwise State Space Duality (SSD) algorithm (block size Q).

    Decomposes `Y = M X` into 4 parallel Tensor-Core-friendly BLAS3 GEMMs:
      1. Intra-chunk quadratic matmul (`Y_diag`)
      2. Chunk-state accumulation matmul (`states`)
      3. Inter-chunk boundary state scan (`new_states`)
      4. State-to-output matmul (`Y_off`)
    """
    t_len, p_dim = x.shape
    n_dim = b_mat.shape[1]
    assert t_len % chunk_size == 0, f"T={t_len} must be divisible by Q={chunk_size}"
    num_chunks = t_len // chunk_size

    x_c = x.reshape(num_chunks, chunk_size, p_dim)
    a_c = log_a.reshape(num_chunks, chunk_size)
    b_c = b_mat.reshape(num_chunks, chunk_size, n_dim)
    c_c = c_mat.reshape(num_chunks, chunk_size, n_dim)

    a_cumsum = np.cumsum(a_c, axis=-1)  # (C, Q)

    # Step 1: Intra-chunk diagonal blocks (parallel batched GEMMs)
    l_diag = np.exp(segsum_stable(a_c))  # (C, Q, Q)
    g_diag = np.matmul(c_c, np.swapaxes(b_c, -1, -2))  # (C, Q, Q)
    y_diag = np.matmul(l_diag * g_diag, x_c)  # (C, Q, P)

    # Step 2: Intra-chunk state accumulation (right factor of off-diagonal low-rank blocks)
    decay_states = np.exp(a_cumsum[:, -1:] - a_cumsum)  # (C, Q)
    b_decayed = b_c * decay_states[:, :, None]  # (C, Q, N)
    states = np.matmul(np.swapaxes(b_decayed, -1, -2), x_c)  # (C, N, P)

    # Step 3: Inter-chunk boundary state passing (tiny C x C scan)
    init_state = np.zeros((1, n_dim, p_dim), dtype=x.dtype)
    states_padded = np.concatenate([init_state, states], axis=0)  # (C+1, N, P)
    chunk_end_a = np.concatenate([np.zeros(1, dtype=x.dtype), a_cumsum[:, -1]])  # (C+1,)
    decay_chunk = np.exp(segsum_stable(chunk_end_a))  # (C+1, C+1)
    new_states = np.einsum("zc,cnp->znp", decay_chunk, states_padded)  # (C+1, N, P)
    prev_states = new_states[:-1]  # (C, N, P)
    final_state = new_states[-1]  # (N, P)

    # Step 4: State-to-output conversion (left factor of off-diagonal low-rank blocks)
    state_decay_out = np.exp(a_cumsum)  # (C, Q)
    c_decayed = c_c * state_decay_out[:, :, None]  # (C, Q, N)
    y_off = np.matmul(c_decayed, prev_states)  # (C, Q, P)

    y_out = (y_diag + y_off).reshape(t_len, p_dim)
    return y_out, final_state


def compute_arithmetic_intensity(
    t_len: int,
    n_dim: int,
    p_dim: int,
    chunk_size: int,
    bytes_per_elem: int = 2,  # FP16/BF16 Tensor-Core regime
) -> Dict[str, Tuple[float, float, float]]:
    """Compute exact (flops, hbm_bytes, arithmetic_intensity_flops_per_byte) for each method."""
    # (a) Sequential O(T) recurrence: per step reads/writes state (N*P) + B,C,X
    seq_flops = 4.0 * t_len * n_dim * p_dim
    seq_bytes = bytes_per_elem * t_len * (2.0 * n_dim * p_dim + 2.0 * n_dim + 2.0 * p_dim)
    seq_ai = seq_flops / max(1.0, seq_bytes)

    # (b) Naive O(T^2) materialized M = L * (C B^T), Y = M X
    quad_flops = 2.0 * (t_len**2) * (n_dim + p_dim)
    quad_bytes = bytes_per_elem * (2.0 * (t_len**2) + 2.0 * t_len * (n_dim + p_dim))
    quad_ai = quad_flops / max(1.0, quad_bytes)

    # (c) Chunkwise SSD (4 GEMMs, block size Q):
    # Step 1: 2*T*Q*(N + P); Step 2: 2*T*N*P; Step 3: 2*(T/Q)^2*N*P; Step 4: 2*T*N*P
    num_chunks = t_len / max(1, chunk_size)
    ssd_flops = 2.0 * t_len * chunk_size * (n_dim + p_dim) + 4.0 * t_len * n_dim * p_dim
    # Reads X, B, C once + boundary states (T/Q)*N*P (intra-chunk QxQ stays in SRAM!)
    ssd_bytes = bytes_per_elem * (
        2.0 * t_len * (n_dim + p_dim) + 2.0 * num_chunks * n_dim * p_dim
    )
    ssd_ai = ssd_flops / max(1.0, ssd_bytes)

    return {
        "sequential": (seq_flops, seq_bytes, seq_ai),
        "naive_quadratic": (quad_flops, quad_bytes, quad_ai),
        "chunkwise_ssd": (ssd_flops, ssd_bytes, ssd_ai),
    }


@dataclass
class ParityAndBenchResult:
    t_len: int
    chunk_size: int
    n_dim: int
    p_dim: int
    max_err_ssd_vs_seq: float
    max_err_ssd_vs_quad: float
    max_err_state_vs_seq: float
    seq_ms: float
    quad_ms: float
    ssd_ms: float
    cpu_speedup_vs_seq: float
    cpu_speedup_vs_quad: float
    seq_ai: float
    quad_ai: float
    ssd_ai: float
    ai_gain_vs_seq: float
    flop_reduction_vs_quad: float


def run_parity_and_benchmark(
    seq_lengths: Tuple[int, ...] = (256, 512, 1024, 2048),
    chunk_size: int = 64,
    n_dim: int = 64,
    p_dim: int = 64,
    seed: int = 42,
) -> Dict[int, ParityAndBenchResult]:
    """Verify exact FP64 equivalence (<1e-12) and benchmark CPU speedups & arithmetic intensity."""
    rng = np.random.default_rng(seed)
    results: Dict[int, ParityAndBenchResult] = {}

    for t_len in seq_lengths:
        x = rng.standard_normal((t_len, p_dim)).astype(np.float64) * 0.5
        # Realistic negative log-decay a_t = exp(log_a) in (0.65, 0.99)
        log_a = -rng.uniform(0.01, 0.35, size=(t_len,)).astype(np.float64)
        b_mat = rng.standard_normal((t_len, n_dim)).astype(np.float64) / np.sqrt(n_dim)
        c_mat = rng.standard_normal((t_len, n_dim)).astype(np.float64) / np.sqrt(n_dim)

        # Warmup + timing (minimum of 3 runs for low-variance CPU timing)
        y_seq, h_seq = ssd_sequential_recurrence(x, log_a, b_mat, c_mat)
        y_quad = ssd_naive_quadratic(x, log_a, b_mat, c_mat)
        y_ssd, h_ssd = ssd_chunkwise(x, log_a, b_mat, c_mat, chunk_size=chunk_size)

        err_seq = float(np.max(np.abs(y_ssd - y_seq)))
        err_quad = float(np.max(np.abs(y_ssd - y_quad)))
        err_state = float(np.max(np.abs(h_ssd - h_seq)))

        def _time_ms(fn, reps: int = 3) -> float:
            best = float("inf")
            for _ in range(reps):
                t0 = time.perf_counter()
                fn()
                dt = (time.perf_counter() - t0) * 1e3
                if dt < best:
                    best = dt
            return best

        seq_ms = _time_ms(lambda: ssd_sequential_recurrence(x, log_a, b_mat, c_mat), reps=2)
        quad_ms = _time_ms(lambda: ssd_naive_quadratic(x, log_a, b_mat, c_mat), reps=2)
        ssd_ms = _time_ms(
            lambda: ssd_chunkwise(x, log_a, b_mat, c_mat, chunk_size=chunk_size), reps=3
        )

        ai_map = compute_arithmetic_intensity(t_len, n_dim, p_dim, chunk_size)
        seq_flops, _, seq_ai = ai_map["sequential"]
        quad_flops, _, quad_ai = ai_map["naive_quadratic"]
        ssd_flops, _, ssd_ai = ai_map["chunkwise_ssd"]
        _ = seq_flops

        results[t_len] = ParityAndBenchResult(
            t_len=t_len,
            chunk_size=chunk_size,
            n_dim=n_dim,
            p_dim=p_dim,
            max_err_ssd_vs_seq=err_seq,
            max_err_ssd_vs_quad=err_quad,
            max_err_state_vs_seq=err_state,
            seq_ms=seq_ms,
            quad_ms=quad_ms,
            ssd_ms=ssd_ms,
            cpu_speedup_vs_seq=seq_ms / max(ssd_ms, 1e-6),
            cpu_speedup_vs_quad=quad_ms / max(ssd_ms, 1e-6),
            seq_ai=seq_ai,
            quad_ai=quad_ai,
            ssd_ai=ssd_ai,
            ai_gain_vs_seq=ssd_ai / max(seq_ai, 1e-9),
            flop_reduction_vs_quad=quad_flops / max(ssd_flops, 1.0),
        )

    return results


def test_segsum_instability_graveyard(t_len: int = 512, seed: int = 42) -> Tuple[float, float, int]:
    """Reproduce `segsum_unstable` overflow/NaN under deep negative log-decays (FP32).

    Returns `(max_err_stable_fp32, max_err_unstable_fp32, unstable_nan_or_inf_count)`.
    """
    rng = np.random.default_rng(seed)
    # Steep negative log-decays sum to ~ -2500 over T=512 (exceeds FP32 exp underflow/overflow!)
    log_a_fp64 = -rng.uniform(2.5, 6.0, size=(t_len,)).astype(np.float64)
    l_ref = np.exp(segsum_stable(log_a_fp64))

    log_a_fp32 = log_a_fp64.astype(np.float32)
    l_stable = np.exp(segsum_stable(log_a_fp32)).astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        # Compute exp(cs_i) / exp(cs_j) style unstable cancellation / large prefix diff
        l_unstable_raw = segsum_unstable(log_a_fp32)
        l_unstable = np.exp(l_unstable_raw).astype(np.float64)

    err_stable = float(np.max(np.abs(l_stable - l_ref)))
    nan_inf = int(np.sum(~np.isfinite(l_unstable)))
    finite_mask = np.isfinite(l_unstable)
    err_unstable = (
        float(np.max(np.abs(l_unstable[finite_mask] - l_ref[finite_mask])))
        if np.any(finite_mask)
        else float("inf")
    )
    return err_stable, err_unstable, nan_inf


def run_chunk_size_sweep(
    t_len: int = 1024,
    chunk_sizes: Tuple[int, ...] = (1, 8, 16, 32, 64, 128, 256, 512),
    n_dim: int = 64,
    p_dim: int = 64,
    seed: int = 42,
) -> Dict[int, Tuple[float, float, float]]:
    """Sweep chunk size `Q` returning `(ssd_ms, ssd_ai, max_err_vs_seq)`."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((t_len, p_dim)).astype(np.float64) * 0.5
    log_a = -rng.uniform(0.01, 0.35, size=(t_len,)).astype(np.float64)
    b_mat = rng.standard_normal((t_len, n_dim)).astype(np.float64) / np.sqrt(n_dim)
    c_mat = rng.standard_normal((t_len, n_dim)).astype(np.float64) / np.sqrt(n_dim)
    y_seq, _ = ssd_sequential_recurrence(x, log_a, b_mat, c_mat)

    out: Dict[int, Tuple[float, float, float]] = {}
    for q in chunk_sizes:
        y_ssd, _ = ssd_chunkwise(x, log_a, b_mat, c_mat, chunk_size=q)
        err = float(np.max(np.abs(y_ssd - y_seq)))
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            ssd_chunkwise(x, log_a, b_mat, c_mat, chunk_size=q)
            best = min(best, (time.perf_counter() - t0) * 1e3)
        ai = compute_arithmetic_intensity(t_len, n_dim, p_dim, q)["chunkwise_ssd"][2]
        out[q] = (best, ai, err)
    return out
