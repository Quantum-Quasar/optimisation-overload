"""
Simulator and exact FP64 forward+backward parity engine for:
  `gla-gated-linear-attn-chunk-bwd` — Gated Linear Attention (GLA) chunkwise
  parallel scan & backward recomputation tiling.

Compares:
  - Novel Algorithm 1: `LogSpace-Shifted-Chunkwise-GLA-Recomp`
      Chunkwise parallel forward + SRAM-tiled backward recomputation storing only
      chunk-boundary states H_m (C x state-memory reduction). Uses local chunk
      log-space prefix sums b_i - b_j <= 0 so exp(b_i - b_j) in (0, 1] never
      underflows/divides by zero even under extreme gate decay (g_t ~ 0.1).
  - Novel Algorithm 2: `Optimal-ChunkSize-Roofline-Tiler`
      Analytically selects optimal chunk size C* minimizing combined intra-chunk
      FLOPs O(N C d), inter-chunk state HBM traffic O((N/C) d^2), and backward
      recomputation latency subject to H100/B200 SRAM capacity and HBM checkpoint
      budget.
  - Dead End D1: `Naive-Cumprod-Ratio-Decay`
      Computes intra-chunk decay via gamma_t = prod(g_r) and Gamma_{i,j} = gamma_i / gamma_j.
      Underflows to 0.0 in FP32 for C >= 64 with small gates (g ~ 0.15), producing
      0/0 = NaN and catastrophic numerical failure.
  - Dead End D2: `Token-Level-State-Materialization-Bwd`
      Stores every per-token state S_t in HBM for backward (O(N d^2) bytes),
      consuming C x (64x-128x) more memory and OOMing 80GB HBM at N >= 32K.
  - Dead End D3: `Pure-Recurrent-Sequential-Scan`
      Token-by-token scan with zero chunking: O(d^2) memory but O(1) arithmetic
      intensity (< 5% TensorCore utilization), >10x slower than chunkwise parallel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np


@dataclass(frozen=True)
class GLAConfig:
    name: str
    batch_size: int
    num_heads: int
    seq_len: int
    head_dim: int
    bytes_per_elem: int = 2         # BF16/FP16 = 2 bytes
    sram_bytes_per_sm: int = 228 * 1024  # H100 228 KB shared memory
    hbm_budget_gb: float = 40.0     # State checkpoint HBM budget (GB)
    peak_tflops: float = 989.0      # H100 BF16 TensorCore TFLOPS
    hbm_bw_gbps: float = 3350.0     # H100 HBM3 BW (GB/s)


@dataclass(frozen=True)
class GLAMetrics:
    strategy: str
    chunk_size: int
    state_ckpt_mem_gb: float
    total_flops: float
    hbm_bytes_total: float
    fwd_bwd_latency_ms: float
    arithmetic_intensity: float
    oom: bool


def gla_recurrent_fwd_bwd_fp64(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
    dO: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact FP64 recurrent reference for GLA forward & backward.
    Shapes: Q, K, V, W, dO all (N, d), where W = log(g) <= 0.
    Recurrence: S_t = diag(exp(W_t)) @ S_{t-1} + outer(K_t, V_t), O_t = S_t^T @ Q_t.
    """
    N, d = Q.shape
    G = np.exp(W)
    S_hist = np.zeros((N + 1, d, d), dtype=np.float64)
    O = np.zeros((N, d), dtype=np.float64)

    for t in range(N):
        S_hist[t + 1] = G[t][:, None] * S_hist[t] + np.outer(K[t], V[t])
        O[t] = S_hist[t + 1].T @ Q[t]

    dQ = np.zeros_like(Q)
    dK = np.zeros_like(K)
    dV = np.zeros_like(V)
    dW = np.zeros_like(W)
    dS = np.zeros((d, d), dtype=np.float64)

    for t in range(N - 1, -1, -1):
        dS = dS + np.outer(Q[t], dO[t])
        dQ[t] = S_hist[t + 1] @ dO[t]
        dK[t] = dS @ V[t]
        dV[t] = dS.T @ K[t]
        decayed_prev = G[t][:, None] * S_hist[t]
        dW[t] = np.sum(dS * decayed_prev, axis=1)
        dS = G[t][:, None] * dS

    return O, dQ, dK, dV, dW


def gla_chunkwise_logspace_fwd_bwd_fp64(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
    dO: np.ndarray,
    chunk_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Novel Algorithm 1: `LogSpace-Shifted-Chunkwise-GLA-Recomp`
    - Forward stores ONLY M = N / C chunk-boundary states H_m (C x memory savings).
    - All intra-chunk decays use local shifted log-prefix sums b_i - b_j <= 0,
      guaranteeing exp(b_i - b_j) in (0, 1] with zero underflow/division.
    - Backward recomputes intra-chunk states/gradients locally per chunk in SRAM.
    """
    N, d = Q.shape
    assert N % chunk_size == 0
    M = N // chunk_size

    # Checkpoint ONLY chunk-boundary states H[0..M-1]
    H_ckpt = np.zeros((M, d, d), dtype=np.float64)
    O = np.zeros((N, d), dtype=np.float64)
    H = np.zeros((d, d), dtype=np.float64)

    tril_mask = np.tril(np.ones((chunk_size, chunk_size), dtype=bool))

    # --- Chunkwise Parallel Forward ---
    for m in range(M):
        s = m * chunk_size
        e = s + chunk_size
        H_ckpt[m] = H
        q_m, k_m, v_m, w_m = Q[s:e], K[s:e], V[s:e], W[s:e]  # (C, d)
        b_m = np.cumsum(w_m, axis=0)  # (C, d), all <= 0

        # Inter-chunk output: (q_m * exp(b_m)) @ H
        q_scaled = q_m * np.exp(b_m)  # (C, d)
        o_inter = q_scaled @ H        # (C, d)

        # Intra-chunk output via safe shifted log-differences b_i - b_j <= 0
        # diff[i, j, c] = b_m[i, c] - b_m[j, c] for j <= i
        diff = b_m[:, None, :] - b_m[None, :, :]  # (C, C, d)
        decay_intra = np.where(tril_mask[:, :, None], np.exp(np.minimum(diff, 0.0)), 0.0)
        # A[i, j] = sum_c q_m[i, c] * k_m[j, c] * decay_intra[i, j, c]
        A = np.einsum("ic,jc,ijc->ij", q_m, k_m, decay_intra)
        o_intra = A @ v_m
        O[s:e] = o_inter + o_intra

        # Advance chunk boundary state H_{m+1}
        b_end = b_m[-1]  # (d,)
        k_end_scaled = k_m * np.exp(b_end[None, :] - b_m)  # exponent <= 0 always!
        H = np.exp(b_end)[:, None] * H + k_end_scaled.T @ v_m

    # --- Chunkwise Recomputation Backward ---
    dQ = np.zeros_like(Q)
    dK = np.zeros_like(K)
    dV = np.zeros_like(V)
    dW = np.zeros_like(W)
    dH_next = np.zeros((d, d), dtype=np.float64)

    for m in range(M - 1, -1, -1):
        s = m * chunk_size
        e = s + chunk_size
        H_m = H_ckpt[m]
        q_m, k_m, v_m, w_m, do_m = Q[s:e], K[s:e], V[s:e], W[s:e], dO[s:e]
        b_m = np.cumsum(w_m, axis=0)
        b_end = b_m[-1]

        # Recompute safe intra-chunk decay tensor in SRAM
        diff = b_m[:, None, :] - b_m[None, :, :]
        decay_intra = np.where(tril_mask[:, :, None], np.exp(np.minimum(diff, 0.0)), 0.0)
        A = np.einsum("ic,jc,ijc->ij", q_m, k_m, decay_intra)

        # Inter-chunk gradient contributions
        exp_b = np.exp(b_m)  # (C, d)
        exp_end_minus_b = np.exp(b_end[None, :] - b_m)  # (C, d)

        # dV = A^T @ dO + (k_m * exp(b_end - b_m)) @ dH_next
        dV[s:e] = A.T @ do_m + (k_m * exp_end_minus_b) @ dH_next

        # dA = dO @ V^T (masked to lower triangle)
        dA = np.where(tril_mask, do_m @ v_m.T, 0.0)  # (C, C)

        # dQ_intra[i, c] = sum_{j<=i} dA[i, j] * k_m[j, c] * decay_intra[i, j, c]
        # dQ_inter[i, c] = exp(b_m[i, c]) * (H_m @ do_m[i])_c
        dQ_intra = np.einsum("ij,jc,ijc->ic", dA, k_m, decay_intra)
        dQ_inter = exp_b * (do_m @ H_m.T)
        dQ[s:e] = dQ_intra + dQ_inter

        # dK_intra[j, c] = sum_{i>=j} dA[i, j] * q_m[i, c] * decay_intra[i, j, c]
        # dK_inter[j, c] = exp(b_end[c] - b_m[j, c]) * (dH_next @ v_m[j])_c
        dK_intra = np.einsum("ij,ic,ijc->jc", dA, q_m, decay_intra)
        dK_inter = exp_end_minus_b * (v_m @ dH_next.T)
        dK[s:e] = dK_intra + dK_inter

        # Exact dW via reverse suffix sum of db_m:
        # Since b_i = sum_{r<=i} w_r, dL/dw_r = sum_{i>=r} dL/db_i.
        # Terms depending on b:
        #   1) o_inter: q_m * exp(b_m) @ H_m -> db_i += dQ_inter[i] * q_m[i]
        #   2) intra: exp(b_i - b_j) -> db_i += dQ_intra[i] * q_m[i], db_j -= dK_intra[j] * k_m[j]
        #   3) H_{m+1} from k_j: exp(b_{C-1} - b_j) -> db_{C-1} += sum_j dK_inter[j]*k_m[j], db_j -= dK_inter[j]*k_m[j]
        #   4) H_{m+1} from H_m: exp(b_{C-1}) * H_m -> db_{C-1} += sum_v (dH_next * exp(b_{C-1}) * H_m)
        db = (dQ_inter * q_m) + (dQ_intra * q_m) - (dK_intra * k_m) - (dK_inter * k_m)
        db[-1] += np.sum(dK_inter * k_m, axis=0)
        db[-1] += np.sum(dH_next * (np.exp(b_end)[:, None] * H_m), axis=1)
        dW[s:e] = np.cumsum(db[::-1], axis=0)[::-1]

        # Propagate dH_m backward to previous chunk
        dH_next = np.exp(b_end)[:, None] * dH_next + (q_m * exp_b).T @ do_m

    return O, dQ, dK, dV, dW, M


def eval_dead_end_d1_cumprod_ratio_fp32(
    chunk_size: int = 128,
    gate_val: float = 0.15,
) -> Dict[str, float]:
    """
    Falsify Dead End D1 (`Naive-Cumprod-Ratio-Decay`) in FP32:
    gamma_t = prod_{r<=t} g_r underflows to 0.0 when gate_val^t < 1e-45 (~t >= 55 for g=0.15),
    making gamma_i / gamma_j = 0.0 / 0.0 = NaN!
    Meanwhile, Alg1's shifted log-space exp(b_i - b_j) stays exact (err < 1e-6 in FP32).
    """
    g = np.full((chunk_size,), gate_val, dtype=np.float32)
    gamma = np.cumprod(g, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio_mat = gamma[:, None] / gamma[None, :]
    tril = np.tril(np.ones((chunk_size, chunk_size), dtype=bool))
    d1_vals = ratio_mat[tril]
    nan_count = int(np.sum(np.isnan(d1_vals)))

    # Log-space shifted (Alg 1) in FP32
    w = np.log(g).astype(np.float32)
    b = np.cumsum(w, dtype=np.float32)
    diff = np.where(tril, b[:, None] - b[None, :], -1e9)
    alg1_vals = np.exp(diff)[tril]
    # Exact analytical value for constant g is g^(i - j)
    idx = np.arange(chunk_size, dtype=np.float64)
    exact = np.power(float(gate_val), np.where(tril, idx[:, None] - idx[None, :], 0.0))[tril]
    alg1_max_err = float(np.max(np.abs(alg1_vals.astype(np.float64) - exact)))

    return {
        "d1_nan_count": float(nan_count),
        "d1_total_tril": float(d1_vals.size),
        "alg1_fp32_max_err": alg1_max_err,
        "alg1_nan_count": float(np.sum(np.isnan(alg1_vals))),
    }


def _eval_chunked_roofline(cfg: GLAConfig, C: int, store_all_states: bool, strategy: str) -> GLAMetrics:
    B, H, N, d, b = cfg.batch_size, cfg.num_heads, cfg.seq_len, cfg.head_dim, cfg.bytes_per_elem
    M = N // C

    # State checkpoint HBM memory: O(B * H * M * d^2 * b) vs O(B * H * N * d^2 * b)
    num_stored_states = N if store_all_states else M
    state_ckpt_bytes = B * H * num_stored_states * d * d * b
    state_ckpt_gb = state_ckpt_bytes / 1e9

    # Forward + Backward FLOPs (factor ~3.5x forward for chunkwise with SRAM recomputation)
    # Forward: intra-chunk 2 * B * H * N * C * d + inter-chunk 4 * B * H * N * d^2
    # Wait: inter-chunk matmuls are (C x d) @ (d x d) = 2 * C * d^2 per chunk -> 2 * N * d^2 total!
    # Plus state update k^T v = 2 * N * d^2 -> 4 * B * H * N * d^2 total inter-chunk fwd.
    # Backward with recomputation adds ~2.5x intra + 2.5x inter.
    fwd_intra = 2.0 * B * H * N * C * d
    fwd_inter = 4.0 * B * H * N * d * d
    recomp_mult = 3.5 if not store_all_states else 3.0
    total_flops = recomp_mult * (fwd_intra + fwd_inter)

    # HBM traffic: Q,K,V,W,O,dO,dQ,dK,dV,dW (~10 * B * H * N * d * b)
    # + state checkpoint write+read (2 * state_ckpt_bytes)
    io_qkv = 10.0 * B * H * N * d * b
    # For pure recurrent (C=1), every token reads/writes state or incurs severe low-AI stall
    io_states = 2.0 * state_ckpt_bytes
    hbm_bytes = io_qkv + io_states

    # TensorCore efficiency penalty when C < 32 (poor MMA tile utilization)
    tc_eff = 1.0 if C >= 64 else (0.75 if C >= 32 else (0.35 if C >= 16 else 0.04))
    compute_s = total_flops / (cfg.peak_tflops * 1e12 * tc_eff)
    mem_s = hbm_bytes / (cfg.hbm_bw_gbps * 1e9)
    # Pure sequential recurrent scan (C=1) also has O(N) serial dependency latency
    serial_s = (N * 0.12e-6) if C == 1 else 0.0
    latency_ms = (max(compute_s, mem_s) + serial_s) * 1e3

    ai = total_flops / hbm_bytes if hbm_bytes > 0 else 0.0
    oom = state_ckpt_gb > cfg.hbm_budget_gb
    return GLAMetrics(
        strategy=strategy,
        chunk_size=C,
        state_ckpt_mem_gb=state_ckpt_gb,
        total_flops=total_flops,
        hbm_bytes_total=hbm_bytes,
        fwd_bwd_latency_ms=latency_ms,
        arithmetic_intensity=ai,
        oom=oom,
    )


def eval_alg1_logspace_chunkwise(cfg: GLAConfig, chunk_size: int = 64) -> GLAMetrics:
    return _eval_chunked_roofline(cfg, C=chunk_size, store_all_states=False, strategy="Alg1:LogSpace-Chunkwise-Recomp")


def eval_alg2_optimal_chunk_tiler(cfg: GLAConfig) -> GLAMetrics:
    """
    Novel Algorithm 2: `Optimal-ChunkSize-Roofline-Tiler`
    Searches hardware-aligned powers-of-two chunk sizes C in {32, 64, 128, 256}
    fitting within SM SRAM and HBM checkpoint budget, selecting the latency-minimal C*.
    """
    candidates = [32, 64, 128, 256]
    valid: List[GLAMetrics] = []
    for C in candidates:
        if cfg.seq_len % C != 0:
            continue
        # SRAM footprint per CTA: Q, K, V, W tiles (4 * C * d * b) + C*C score tile (C*C*4)
        sram_needed = 4 * C * cfg.head_dim * cfg.bytes_per_elem + C * C * 4
        if sram_needed > cfg.sram_bytes_per_sm:
            continue
        m = _eval_chunked_roofline(cfg, C=C, store_all_states=False, strategy=f"Alg2:Optimal-Roofline-Tiler(C={C})")
        if not m.oom:
            valid.append(m)
    assert valid, "No feasible chunk size fits SRAM & HBM budget"
    return min(valid, key=lambda x: x.fwd_bwd_latency_ms)


def eval_dead_end_d2_token_state_mat(cfg: GLAConfig) -> GLAMetrics:
    return _eval_chunked_roofline(cfg, C=64, store_all_states=True, strategy="D2:Token-Level-State-Mat")


def eval_dead_end_d3_pure_recurrent(cfg: GLAConfig) -> GLAMetrics:
    return _eval_chunked_roofline(cfg, C=1, store_all_states=False, strategy="D3:Pure-Recurrent-Scan")


def verify_exact_gla_fwd_bwd_parity(seed: int = 42, seq_len: int = 64, head_dim: int = 16, chunk_size: int = 16) -> Dict[str, float]:
    """Verify exact FP64 forward + backward (O, dQ, dK, dV, dW) parity between recurrent and chunkwise."""
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((seq_len, head_dim)) * 0.5
    K = rng.standard_normal((seq_len, head_dim)) * 0.5
    V = rng.standard_normal((seq_len, head_dim)) * 0.5
    # Strong decay logs in [-2.5, -0.05] to stress-test numerical stability
    W = -rng.uniform(0.05, 2.5, size=(seq_len, head_dim))
    dO = rng.standard_normal((seq_len, head_dim)) * 0.5

    O_ref, dQ_ref, dK_ref, dV_ref, dW_ref = gla_recurrent_fwd_bwd_fp64(Q, K, V, W, dO)
    O_c, dQ_c, dK_c, dV_c, dW_c, num_ckpts = gla_chunkwise_logspace_fwd_bwd_fp64(Q, K, V, W, dO, chunk_size)

    return {
        "max_err_O": float(np.max(np.abs(O_ref - O_c))),
        "max_err_dQ": float(np.max(np.abs(dQ_ref - dQ_c))),
        "max_err_dK": float(np.max(np.abs(dK_ref - dK_c))),
        "max_err_dV": float(np.max(np.abs(dV_ref - dV_c))),
        "max_err_dW": float(np.max(np.abs(dW_ref - dW_c))),
        "num_ckpts": float(num_ckpts),
        "ckpt_reduction_x": float(seq_len // num_ckpts),
    }


def run_all_benchmarks() -> List[Dict[str, object]]:
    scenarios = [
        GLAConfig("GLA-7B-16K-d128", batch_size=2, num_heads=16, seq_len=16384, head_dim=128),
        GLAConfig("GLA-7B-64K-d128", batch_size=2, num_heads=16, seq_len=65536, head_dim=128),
        GLAConfig("GLA-13B-128K-d128", batch_size=1, num_heads=32, seq_len=131072, head_dim=128),
        GLAConfig("GLA-Wide-32K-d256", batch_size=2, num_heads=16, seq_len=32768, head_dim=256),
    ]
    rows = []
    for cfg in scenarios:
        rows.append({
            "scenario": cfg.name,
            "cfg": cfg,
            "alg1": eval_alg1_logspace_chunkwise(cfg, chunk_size=64),
            "alg2": eval_alg2_optimal_chunk_tiler(cfg),
            "d2": eval_dead_end_d2_token_state_mat(cfg),
            "d3": eval_dead_end_d3_pure_recurrent(cfg),
        })
    return rows
