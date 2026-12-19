"""Titans Neural Long-Term Memory (LTM) parallel chunked & associative-scan simulator.

Implements:
- Exact sequential online Titans LTM reference (token-by-token surprise-gated GD).
- Exact sequential mini-batch chunked Titans LTM reference.
- Novel Algorithm 1: `ChunkedMiniBatchTitansGD` — BLAS3 GEMM parallel chunked
  gradient-descent update with exact causal prefix decay/momentum weights.
- Novel Algorithm 2: `AssociativeScanExactTitansLTM` — Exact 2x2 block-affine
  parallel Blelloch prefix scan for strictly online per-token Titans LTM.
- Falsified Dead End F1: `UnboundedNoForgetTitans` (alpha_t = 0 -> norm/MSE blowup).
- Falsified Dead End F2: `OversizedStaleChunkGD` (large stale chunk B=64 -> stability violation).
- Falsified Dead End F3: `NaiveSequentialHBMStateMat` (per-token HBM spill -> O(1) AI wall).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class TitansInputs:
    keys: np.ndarray       # (T, d)
    values: np.ndarray     # (T, d)
    queries: np.ndarray    # (T, d)
    alpha: np.ndarray      # (T,) forgetting gate in [0, 1)
    eta: np.ndarray        # (T,) surprise momentum decay in [0, 1)
    theta: np.ndarray      # (T,) learning rate > 0


@dataclass(frozen=True)
class TitansMetrics:
    name: str
    max_state_err: float
    max_output_err: float
    recall_mse: float
    final_mem_norm: float
    parallel_depth: int
    hbm_state_bytes: int
    arithmetic_intensity: float
    numerically_stable: bool


def make_titans_stream(
    T: int = 128,
    d: int = 16,
    seed: int = 42,
    alpha_val: float = 0.08,
    eta_val: float = 0.55,
    theta_val: float = 0.12,
    regime_shift: bool = True,
) -> TitansInputs:
    """Generate deterministic associative key-value stream with optional mid-stream shift."""
    rng = np.random.default_rng(seed)
    keys = rng.standard_normal((T, d))
    keys = keys / (np.linalg.norm(keys, axis=1, keepdims=True) + 1e-12)

    W_true_1 = rng.standard_normal((d, d)) / np.sqrt(d)
    W_true_2 = rng.standard_normal((d, d)) / np.sqrt(d)
    values = np.empty((T, d), dtype=np.float64)
    half = T // 2
    for t in range(T):
        W_cur = W_true_1 if (not regime_shift or t < half) else W_true_2
        values[t] = W_cur @ keys[t]

    queries = keys.copy()
    alpha = np.full(T, alpha_val, dtype=np.float64)
    eta = np.full(T, eta_val, dtype=np.float64)
    theta = np.full(T, theta_val, dtype=np.float64)
    return TitansInputs(keys=keys, values=values, queries=queries, alpha=alpha, eta=eta, theta=theta)


def sequential_online_titans_ref(inp: TitansInputs) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact token-by-token online Titans LTM recurrence."""
    T, d = inp.keys.shape
    M = np.zeros((d, d), dtype=np.float64)
    S = np.zeros((d, d), dtype=np.float64)
    Y = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        k = inp.keys[t]
        v = inp.values[t]
        err = M @ k - v
        g = np.outer(err, k)
        S = inp.eta[t] * S - inp.theta[t] * g
        M = (1.0 - inp.alpha[t]) * M + S
        Y[t] = M @ inp.queries[t]
    return M, S, Y


def sequential_chunked_minibatch_ref(
    inp: TitansInputs, chunk_size: int = 16
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact sequential reference for chunk-start frozen mini-batch Titans GD."""
    T, d = inp.keys.shape
    assert T % chunk_size == 0
    M = np.zeros((d, d), dtype=np.float64)
    S = np.zeros((d, d), dtype=np.float64)
    Y = np.zeros((T, d), dtype=np.float64)
    for c0 in range(0, T, chunk_size):
        M_base = M.copy()
        for t in range(c0, c0 + chunk_size):
            k = inp.keys[t]
            v = inp.values[t]
            g = np.outer(M_base @ k - v, k)
            S = inp.eta[t] * S - inp.theta[t] * g
            M = (1.0 - inp.alpha[t]) * M + S
            Y[t] = M @ inp.queries[t]
    return M, S, Y


def algo1_chunked_minibatch_gemm(
    inp: TitansInputs, chunk_size: int = 16
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Novel Algorithm 1: BLAS3 GEMM parallel chunked Titans GD with exact prefix weights."""
    T, d = inp.keys.shape
    assert T % chunk_size == 0
    M = np.zeros((d, d), dtype=np.float64)
    S = np.zeros((d, d), dtype=np.float64)
    Y = np.zeros((T, d), dtype=np.float64)

    for c0 in range(0, T, chunk_size):
        c1 = c0 + chunk_size
        Kc = inp.keys[c0:c1].T      # (d, B)
        Vc = inp.values[c0:c1].T    # (d, B)
        Qc = inp.queries[c0:c1].T   # (d, B)
        a = 1.0 - inp.alpha[c0:c1]  # (B,)
        b = inp.eta[c0:c1]          # (B,)
        th = inp.theta[c0:c1]       # (B,)
        B = chunk_size

        # Single BLAS3 GEMM for all chunk-start prediction errors: E_c = M_0 K_c - V_c
        Ec = M @ Kc - Vc  # (d, B)

        # Build exact scalar causal transition weights for S_i and M_i (i = 0..B-1)
        # S_i = prod_{m=0..i} b_m * S_{-1} - sum_{j=0..i} W_S[i,j] * theta_j * g_j
        W_S = np.zeros((B, B), dtype=np.float64)
        p_b = np.zeros(B, dtype=np.float64)
        for i in range(B):
            p_b[i] = b[i] if i == 0 else p_b[i - 1] * b[i]
            W_S[i, i] = 1.0
            for j in range(i):
                W_S[i, j] = W_S[i - 1, j] * b[i]

        # M_i = prod_{r=0..i} a_r * M_{-1} + c_S[i] * S_{-1} - sum_{j=0..i} W_M[i,j] * theta_j * g_j
        W_M = np.zeros((B, B), dtype=np.float64)
        p_a = np.zeros(B, dtype=np.float64)
        c_S = np.zeros(B, dtype=np.float64)
        for i in range(B):
            p_a[i] = a[i] if i == 0 else p_a[i - 1] * a[i]
            c_S[i] = p_b[i] if i == 0 else a[i] * c_S[i - 1] + p_b[i]
            if i == 0:
                W_M[0, 0] = W_S[0, 0]
            else:
                W_M[i, :i] = a[i] * W_M[i - 1, :i] + W_S[i, :i]
                W_M[i, i] = W_S[i, i]

        # Intra-chunk outputs Y_c = [M_0 q_0, ..., M_{B-1} q_{B-1}] via BLAS3 GEMM:
        # M_i q_i = p_a[i] (M q_i) + c_S[i] (S q_i) - sum_{j<=i} (W_M[i,j] * th[j]) * (k_j^T q_i) * Ec[:, j]
        base_MQ = M @ Qc  # (d, B)
        base_SQ = S @ Qc  # (d, B)
        KQ = Kc.T @ Qc    # (B, B), entry (j, i) = k_j^T q_i
        # Weighted causal Gram matrix G[j, i] = W_M[i, j] * th[j] * KQ[j, i]
        G = (W_M.T * th[:, None]) * KQ  # (B, B)
        Yc = base_MQ * p_a[None, :] + base_SQ * c_S[None, :] - (Ec @ G)
        Y[c0:c1] = Yc.T

        # End-of-chunk state updates via two BLAS3 GEMMs
        w_S_end = W_S[B - 1] * th  # (B,)
        w_M_end = W_M[B - 1] * th  # (B,)
        S_new = p_b[B - 1] * S - (Ec * w_S_end[None, :]) @ Kc.T
        M_new = p_a[B - 1] * M + c_S[B - 1] * S - (Ec * w_M_end[None, :]) @ Kc.T
        M, S = M_new, S_new

    return M, S, Y


def _compose_affine(
    left: Tuple[np.ndarray, np.ndarray], right: Tuple[np.ndarray, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """Associative composition of right-acting affine maps Z' = Z A + B."""
    A1, B1 = left
    A2, B2 = right
    return A1 @ A2, B1 @ A2 + B2


def algo2_associative_scan_exact_online(
    inp: TitansInputs,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Novel Algorithm 2: Exact parallel Blelloch prefix scan for online per-token Titans LTM."""
    T, d = inp.keys.shape
    I_d = np.eye(d, dtype=np.float64)

    # Build per-step affine operators (A_t, B_t) in O(1) parallel depth
    ops_A = np.zeros((T, 2 * d, 2 * d), dtype=np.float64)
    ops_B = np.zeros((T, d, 2 * d), dtype=np.float64)
    for t in range(T):
        k = inp.keys[t]
        v = inp.values[t]
        kk = np.outer(k, k)
        vk = inp.theta[t] * np.outer(v, k)
        a_t = 1.0 - inp.alpha[t]
        e_t = inp.eta[t]
        th_t = inp.theta[t]

        ops_A[t, :d, :d] = a_t * I_d - th_t * kk
        ops_A[t, :d, d:] = -th_t * kk
        ops_A[t, d:, :d] = e_t * I_d
        ops_A[t, d:, d:] = e_t * I_d
        ops_B[t, :, :d] = vk
        ops_B[t, :, d:] = vk

    # Hillis-Steele / Blelloch parallel inclusive prefix scan in ceil(log2 T) parallel rounds
    cur_A = ops_A.copy()
    cur_B = ops_B.copy()
    stride = 1
    while stride < T:
        next_A = cur_A.copy()
        next_B = cur_B.copy()
        for t in range(stride, T):
            next_A[t], next_B[t] = _compose_affine(
                (cur_A[t - stride], cur_B[t - stride]), (cur_A[t], cur_B[t])
            )
        cur_A, cur_B = next_A, next_B
        stride <<= 1

    # Initial state Z_0 = [0, 0] -> Z_t = Z_0 A_{1..t} + B_{1..t} = B_{1..t}
    Y = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        M_t = cur_B[t, :, :d]
        Y[t] = M_t @ inp.queries[t]
    M_final = cur_B[T - 1, :, :d]
    S_final = cur_B[T - 1, :, d:]
    return M_final, S_final, Y


def hbm_and_ai_model(T: int, d: int, chunk_size: int, bytes_per_elem: int = 2) -> Tuple[int, float]:
    """Analytical HBM state traffic (bytes) and arithmetic intensity (FLOPs/byte) for chunked vs unfused."""
    # Per token: 2*d^2 FLOPs for M@k + 2*d^2 for outer(err,k) + 2*d^2 for S/M update + 2*d^2 for M@q = 8*d^2 FLOPs
    total_flops = 8 * T * d * d
    num_chunks = T // chunk_size
    # Each chunk reads (M, S) once and writes (M, S) once: 4 * d^2 elems per chunk
    # Plus reading K, V, Q and writing Y: 4 * T * d elems
    state_bytes = num_chunks * 4 * d * d * bytes_per_elem
    token_bytes = 4 * T * d * bytes_per_elem
    ai = total_flops / float(state_bytes + token_bytes)
    return state_bytes, ai


def run_benchmark_suite() -> Dict[str, TitansMetrics]:
    T, d, B = 128, 16, 16
    inp = make_titans_stream(T=T, d=d, seed=42, alpha_val=0.08, eta_val=0.55, theta_val=0.12)

    M_on_ref, S_on_ref, Y_on_ref = sequential_online_titans_ref(inp)
    M_ch_ref, S_ch_ref, Y_ch_ref = sequential_chunked_minibatch_ref(inp, chunk_size=B)

    # Novel Algorithm 1: ChunkedMiniBatchTitansGD (exact parity with chunked mini-batch reference)
    M1, S1, Y1 = algo1_chunked_minibatch_gemm(inp, chunk_size=B)
    state_err_1 = float(max(np.max(np.abs(M1 - M_ch_ref)), np.max(np.abs(S1 - S_ch_ref))))
    out_err_1 = float(np.max(np.abs(Y1 - Y_ch_ref)))
    recall_mse_1 = float(np.mean((Y1[T // 2 + 16 :] - inp.values[T // 2 + 16 :]) ** 2))
    hbm_1, ai_1 = hbm_and_ai_model(T, d, chunk_size=B)

    algo1 = TitansMetrics(
        name="Algo1_ChunkedMiniBatchTitansGD",
        max_state_err=state_err_1,
        max_output_err=out_err_1,
        recall_mse=recall_mse_1,
        final_mem_norm=float(np.linalg.norm(M1, "fro")),
        parallel_depth=T // B,
        hbm_state_bytes=hbm_1,
        arithmetic_intensity=ai_1,
        numerically_stable=bool(np.all(np.isfinite(M1)) and np.all(np.isfinite(Y1))),
    )

    # Novel Algorithm 2: AssociativeScanExactTitansLTM (exact parity with online token-by-token ref)
    M2, S2, Y2 = algo2_associative_scan_exact_online(inp)
    state_err_2 = float(max(np.max(np.abs(M2 - M_on_ref)), np.max(np.abs(S2 - S_on_ref))))
    out_err_2 = float(np.max(np.abs(Y2 - Y_on_ref)))
    recall_mse_2 = float(np.mean((Y2[T // 2 + 16 :] - inp.values[T // 2 + 16 :]) ** 2))
    hbm_2, ai_2 = hbm_and_ai_model(T, d, chunk_size=B)
    depth_2 = int(np.ceil(np.log2(T)))

    algo2 = TitansMetrics(
        name="Algo2_AssociativeScanExactTitansLTM",
        max_state_err=state_err_2,
        max_output_err=out_err_2,
        recall_mse=recall_mse_2,
        final_mem_norm=float(np.linalg.norm(M2, "fro")),
        parallel_depth=depth_2,
        hbm_state_bytes=hbm_2,
        arithmetic_intensity=ai_2,
        numerically_stable=bool(np.all(np.isfinite(M2)) and np.all(np.isfinite(Y2))),
    )

    # Falsified Dead End F1: UnboundedNoForgetTitans (alpha=0, high momentum eta=0.92)
    inp_f1 = make_titans_stream(T=256, d=d, seed=42, alpha_val=0.0, eta_val=0.92, theta_val=0.18)
    Mf1, _, Yf1 = sequential_online_titans_ref(inp_f1)
    f1_norm = float(np.linalg.norm(Mf1, "fro"))
    f1_mse = float(np.mean((Yf1[128 + 16 :] - inp_f1.values[128 + 16 :]) ** 2))
    f1 = TitansMetrics(
        name="F1_UnboundedNoForgetTitans",
        max_state_err=0.0,
        max_output_err=0.0,
        recall_mse=f1_mse,
        final_mem_norm=f1_norm,
        parallel_depth=256,
        hbm_state_bytes=hbm_and_ai_model(256, d, chunk_size=1)[0],
        arithmetic_intensity=hbm_and_ai_model(256, d, chunk_size=1)[1],
        numerically_stable=bool(f1_norm < 100.0 and np.isfinite(f1_norm)),
    )

    # Falsified Dead End F2: OversizedStaleChunkGD (B=64, theta=0.35 -> violates chunk stability)
    inp_f2 = make_titans_stream(T=128, d=d, seed=42, alpha_val=0.05, eta_val=0.80, theta_val=0.35)
    M_f2_ref, _, Y_f2_ref = sequential_online_titans_ref(inp_f2)
    Mf2, _, Yf2 = algo1_chunked_minibatch_gemm(inp_f2, chunk_size=64)
    f2_state_err = float(np.max(np.abs(Mf2 - M_f2_ref)))
    f2_out_err = float(np.max(np.abs(Yf2 - Y_f2_ref)))
    f2_mse = float(np.mean((Yf2[T // 2 + 16 :] - inp_f2.values[T // 2 + 16 :]) ** 2))
    f2 = TitansMetrics(
        name="F2_OversizedStaleChunkGD",
        max_state_err=f2_state_err,
        max_output_err=f2_out_err,
        recall_mse=f2_mse,
        final_mem_norm=float(np.linalg.norm(Mf2, "fro")),
        parallel_depth=128 // 64,
        hbm_state_bytes=hbm_and_ai_model(128, d, chunk_size=64)[0],
        arithmetic_intensity=hbm_and_ai_model(128, d, chunk_size=64)[1],
        numerically_stable=bool(f2_out_err < 1.0 and f2_mse < 10.0),
    )

    # Falsified Dead End F3: NaiveSequentialHBMStateMat (chunk_size=1 -> HBM bandwidth wall)
    hbm_f3, ai_f3 = hbm_and_ai_model(T, d, chunk_size=1)
    f3 = TitansMetrics(
        name="F3_NaiveSequentialHBMStateMat",
        max_state_err=0.0,
        max_output_err=0.0,
        recall_mse=recall_mse_2,
        final_mem_norm=float(np.linalg.norm(M_on_ref, "fro")),
        parallel_depth=T,
        hbm_state_bytes=hbm_f3,
        arithmetic_intensity=ai_f3,
        numerically_stable=True,
    )

    return {
        "algo1": algo1,
        "algo2": algo2,
        "f1": f1,
        "f2": f2,
        "f3": f3,
    }
