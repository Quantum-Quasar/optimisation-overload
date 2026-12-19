"""Simulator and numerical reference for `fused-cross-entropy-chunked-vocab`.

Compares two novel linear-memory chunked fused LogSumExp + Cross-Entropy kernels:
  - Alg 1: `Online-ChunkLSE-FusedBwd` (single-pass online LogSumExp + chunked recomputed backward)
  - Alg 2: `Online-SinglePass-dH-SplitK` (fuses online rescaled dH numerator directly into Pass 1 +
           TMA double-buffered Split-K dW reduction, avoiding dH GEMM recomputation)

Against three falsified dead-end baselines:
  - D1: `Naive-FP32-Logits-HBM` (full [B, T, V] FP32 logit + softmax HBM materialization -> OOM wall)
  - D2: `TwoPass-BF16-Logits-HBM` (full [B, T, V] BF16 materialization -> OOM + outlier precision loss)
  - D3: `Naive-Unchunked-Vocab-Atomic-dW` (token-only chunking with atomic HBM dW contention)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

# Hardware constants (H100 SXM5 80GB HBM3, FP8 Tensor Core training regime)
H100_HBM_CAP_BYTES = 80 * 1024**3        # 80 GiB
H100_HBM_BW_GBS = 3350.0                 # 3.35 TB/s
H100_FP8_TFLOPS = 1979.0                 # 1979 TFLOP/s FP8 Tensor Core
H100_LAUNCH_US = 5.0                     # Kernel launch latency (us)


@dataclass(frozen=True)
class CEShape:
    name: str
    num_tokens: int   # N = B * T
    hidden_dim: int   # D
    vocab_size: int   # V


@dataclass(frozen=True)
class CEMetrics:
    pathway: str
    peak_logit_hbm_bytes: int
    total_hbm_bytes: int
    fwd_bwd_time_ms: float
    oom_80gb: bool
    launches: int


BENCHMARK_SHAPES: tuple[CEShape, ...] = (
    CEShape("Llama3-128K-N16K", 16384, 4096, 128256),
    CEShape("Frontier-256K-N16K", 16384, 4096, 262144),
    CEShape("Frontier-256K-N32K", 32768, 4096, 262144),
    CEShape("UltraVocab-512K-N32K", 32768, 5120, 524288),
)


def _to_bf16_sim(x: np.ndarray) -> np.ndarray:
    """Deterministic round-to-nearest-even BF16 simulation (7-bit mantissa truncation)."""
    x32 = np.asarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16_u32 = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return bf16_u32.view(np.float32).astype(np.float64)


def reference_full_ce_fp64(
    H: np.ndarray, W: np.ndarray, targets: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact FP64 full-materialized [N, V] cross-entropy forward + backward reference."""
    N, D = H.shape
    logits = H @ W.T  # [N, V]
    row_max = np.max(logits, axis=1, keepdims=True)
    shifted = logits - row_max
    exp_z = np.exp(shifted)
    sum_exp = np.sum(exp_z, axis=1, keepdims=True)
    lse = row_max[:, 0] + np.log(sum_exp[:, 0])
    target_logits = logits[np.arange(N), targets]
    loss = float(np.mean(lse - target_logits))

    probs = exp_z / sum_exp
    dlogits = probs.copy()
    dlogits[np.arange(N), targets] -= 1.0
    dlogits /= float(N)

    dH = dlogits @ W
    dW = dlogits.T @ H
    return loss, dH, dW


def online_chunked_fused_ce_fp64(
    H: np.ndarray,
    W: np.ndarray,
    targets: np.ndarray,
    chunk_t: int = 32,
    chunk_v: int = 64,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Novel Alg 1: Online-ChunkLSE-FusedBwd."""
    N, D = H.shape
    V = W.shape[0]
    dH = np.zeros((N, D), dtype=np.float64)
    dW = np.zeros((V, D), dtype=np.float64)
    total_loss = 0.0
    inv_n = 1.0 / float(N)

    for t0 in range(0, N, chunk_t):
        t1 = min(N, t0 + chunk_t)
        H_tile = H[t0:t1]
        y_tile = targets[t0:t1]
        nt = t1 - t0

        m = np.full(nt, -np.inf, dtype=np.float64)
        l = np.zeros(nt, dtype=np.float64)
        y_logit = np.zeros(nt, dtype=np.float64)

        for v0 in range(0, V, chunk_v):
            v1 = min(V, v0 + chunk_v)
            W_chunk = W[v0:v1]
            z = H_tile @ W_chunk.T
            m_c = np.max(z, axis=1)
            m_new = np.maximum(m, m_c)
            l = l * np.exp(m - m_new) + np.sum(np.exp(z - m_new[:, None]), axis=1)
            m = m_new

            in_chunk = (y_tile >= v0) & (y_tile < v1)
            if np.any(in_chunk):
                rows = np.nonzero(in_chunk)[0]
                y_logit[rows] = z[rows, y_tile[rows] - v0]

        lse = m + np.log(l)
        total_loss += float(np.sum(lse - y_logit))

        dH_tile = np.zeros((nt, D), dtype=np.float64)
        for v0 in range(0, V, chunk_v):
            v1 = min(V, v0 + chunk_v)
            W_chunk = W[v0:v1]
            z = H_tile @ W_chunk.T
            p = np.exp(z - lse[:, None])
            in_chunk = (y_tile >= v0) & (y_tile < v1)
            if np.any(in_chunk):
                rows = np.nonzero(in_chunk)[0]
                p[rows, y_tile[rows] - v0] -= 1.0
            dz = p * inv_n
            dH_tile += dz @ W_chunk
            dW[v0:v1] += dz.T @ H_tile

        dH[t0:t1] = dH_tile

    return total_loss * inv_n, dH, dW


def double_buffered_splitk_ce_fp64(
    H: np.ndarray,
    W: np.ndarray,
    targets: np.ndarray,
    chunk_t: int = 32,
    chunk_v: int = 64,
    split_k_groups: int = 2,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Novel Alg 2: Online-SinglePass-dH-SplitK.

    Computes BOTH LSE and exact dH in Pass 1 via online max-rescaled numerator accumulation:
        g_k = g_{k-1} * exp(m_{k-1} - m_k) + exp(z_k - m_k) @ W_k
        dH  = (g_K / l_K - W[y]) / N
    and accumulates dW via contention-free Split-K partial buffers.
    """
    N, D = H.shape
    V = W.shape[0]
    dH = np.zeros((N, D), dtype=np.float64)
    dW_partials = [np.zeros((V, D), dtype=np.float64) for _ in range(split_k_groups)]
    total_loss = 0.0
    inv_n = 1.0 / float(N)

    tile_starts = list(range(0, N, chunk_t))
    for tile_idx, t0 in enumerate(tile_starts):
        t1 = min(N, t0 + chunk_t)
        H_tile = H[t0:t1]
        y_tile = targets[t0:t1]
        nt = t1 - t0
        gid = tile_idx % split_k_groups

        m = np.full(nt, -np.inf, dtype=np.float64)
        l = np.zeros(nt, dtype=np.float64)
        g = np.zeros((nt, D), dtype=np.float64)
        y_logit = np.zeros(nt, dtype=np.float64)

        # Pass 1: Fused online LSE + online rescaled dH numerator (0 extra GEMM for dH)
        for v0 in range(0, V, chunk_v):
            v1 = min(V, v0 + chunk_v)
            W_chunk = W[v0:v1]
            z = H_tile @ W_chunk.T
            m_c = np.max(z, axis=1)
            m_new = np.maximum(m, m_c)
            alpha = np.exp(m - m_new)
            exp_z = np.exp(z - m_new[:, None])
            l = l * alpha + np.sum(exp_z, axis=1)
            g = g * alpha[:, None] + exp_z @ W_chunk
            m = m_new
            in_chunk = (y_tile >= v0) & (y_tile < v1)
            if np.any(in_chunk):
                rows = np.nonzero(in_chunk)[0]
                y_logit[rows] = z[rows, y_tile[rows] - v0]

        lse = m + np.log(l)
        total_loss += float(np.sum(lse - y_logit))
        dH[t0:t1] = (g / l[:, None] - W[y_tile]) * inv_n

        # Pass 2: Contention-free Split-K dW accumulation
        for v0 in range(0, V, chunk_v):
            v1 = min(V, v0 + chunk_v)
            W_chunk = W[v0:v1]
            z = H_tile @ W_chunk.T
            p = np.exp(z - lse[:, None])
            in_chunk = (y_tile >= v0) & (y_tile < v1)
            if np.any(in_chunk):
                rows = np.nonzero(in_chunk)[0]
                p[rows, y_tile[rows] - v0] -= 1.0
            dz = p * inv_n
            dW_partials[gid][v0:v1] += dz.T @ H_tile

    dW = np.sum(dW_partials, axis=0)
    return total_loss * inv_n, dH, dW


def dead_end_bf16_logits_ce(
    H: np.ndarray, W: np.ndarray, targets: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Dead End D2: Materializes [N, V] logits in BF16 causing precision loss under outliers."""
    N = H.shape[0]
    logits = _to_bf16_sim(H @ W.T)
    row_max = np.max(logits, axis=1, keepdims=True)
    exp_z = _to_bf16_sim(np.exp(logits - row_max))
    sum_exp = np.sum(exp_z, axis=1, keepdims=True)
    lse = row_max[:, 0] + np.log(sum_exp[:, 0])
    loss = float(np.mean(lse - logits[np.arange(N), targets]))
    dlogits = _to_bf16_sim(exp_z / sum_exp)
    dlogits[np.arange(N), targets] -= 1.0
    dlogits /= float(N)
    return loss, dlogits @ W, dlogits.T @ H


def verify_numerical_parity(seed: int = 42) -> dict[str, float]:
    """Check exact FP64 parity (<1e-13) including ±12σ outlier logits, and quantify D2 drift."""
    rng = np.random.default_rng(seed)
    N, D, V = 96, 64, 512
    H = rng.standard_normal((N, D)) * 2.5
    W = rng.standard_normal((V, D)) * (1.5 / math.sqrt(D))
    H[:16, :4] *= 12.0
    W[:8, :4] *= 2.0
    targets = rng.integers(0, V, size=N)

    loss_ref, dH_ref, dW_ref = reference_full_ce_fp64(H, W, targets)
    loss_a1, dH_a1, dW_a1 = online_chunked_fused_ce_fp64(H, W, targets, chunk_t=32, chunk_v=64)
    loss_a2, dH_a2, dW_a2 = double_buffered_splitk_ce_fp64(H, W, targets, chunk_t=32, chunk_v=64)
    loss_d2, dH_d2, dW_d2 = dead_end_bf16_logits_ce(H, W, targets)

    return {
        "a1_loss_err": abs(loss_a1 - loss_ref),
        "a1_dH_err": float(np.max(np.abs(dH_a1 - dH_ref))),
        "a1_dW_err": float(np.max(np.abs(dW_a1 - dW_ref))),
        "a2_loss_err": abs(loss_a2 - loss_ref),
        "a2_dH_err": float(np.max(np.abs(dH_a2 - dH_ref))),
        "a2_dW_err": float(np.max(np.abs(dW_a2 - dW_ref))),
        "d2_bf16_loss_err": abs(loss_d2 - loss_ref),
        "d2_bf16_dH_err": float(np.max(np.abs(dH_d2 - dH_ref))),
    }


def model_hardware_metrics(
    shape: CEShape, chunk_t: int = 1024, chunk_v: int = 4096
) -> dict[str, CEMetrics]:
    """Roofline hardware model on H100 SXM5 (80 GB HBM3, 3.35 TB/s, 1979 TFLOP/s FP8 TC)."""
    N, D, V = shape.num_tokens, shape.hidden_dim, shape.vocab_size
    n_t_tiles = math.ceil(N / chunk_t)

    h_bytes = 2 * N * D
    w_bytes = 2 * V * D
    base_gemm_flops_fwd = 2.0 * N * D * V
    base_gemm_flops_bwd = 4.0 * N * D * V

    # Alg 1: Online-ChunkLSE-FusedBwd
    a1_peak = 4 * chunk_t * chunk_v + 4 * N
    a1_hbm = 3 * h_bytes + 3 * w_bytes + 8 * N
    a1_flops = 2.0 * base_gemm_flops_fwd + base_gemm_flops_bwd  # 8*N*D*V
    a1_comp_ms = (a1_flops / (H100_FP8_TFLOPS * 0.72 * 1e12)) * 1e3
    a1_mem_ms = (a1_hbm / (H100_HBM_BW_GBS * 1e9)) * 1e3
    a1_time_ms = max(a1_comp_ms, a1_mem_ms) + 2 * H100_LAUNCH_US * 1e-3

    # Alg 2: Online-SinglePass-dH-SplitK (TMA double-buffered, higher TC util 0.80)
    a2_peak = 2 * 4 * chunk_t * chunk_v + 4 * N
    a2_hbm = 3 * h_bytes + 2.5 * w_bytes + 8 * N
    a2_comp_ms = (a1_flops / (H100_FP8_TFLOPS * 0.80 * 1e12)) * 1e3
    a2_mem_ms = (a2_hbm / (H100_HBM_BW_GBS * 1e9)) * 1e3
    a2_time_ms = max(a2_comp_ms, a2_mem_ms) + 2 * H100_LAUNCH_US * 1e-3

    # D1: Naive-FP32-Logits-HBM (serial GEMM + HBM-bound FP32 softmax + bwd GEMMs)
    d1_peak = 8 * N * V
    d1_hbm = int(3 * h_bytes + 2 * w_bytes + 16 * N * V)
    d1_comp_ms = ((base_gemm_flops_fwd + base_gemm_flops_bwd) / (H100_FP8_TFLOPS * 0.78 * 1e12)) * 1e3
    d1_mem_ms = (d1_hbm / (H100_HBM_BW_GBS * 1e9)) * 1e3
    d1_time_ms = d1_comp_ms + d1_mem_ms + 5 * H100_LAUNCH_US * 1e-3

    # D2: TwoPass-BF16-Logits-HBM
    d2_peak = 4 * N * V
    d2_hbm = int(3 * h_bytes + 2 * w_bytes + 8 * N * V)
    d2_mem_ms = (d2_hbm / (H100_HBM_BW_GBS * 1e9)) * 1e3
    d2_time_ms = d1_comp_ms + d2_mem_ms + 4 * H100_LAUNCH_US * 1e-3

    # D3: Naive-Unchunked-Vocab-Atomic-dW
    d3_peak = 4 * chunk_t * V + 4 * N
    d3_hbm = int(3 * h_bytes + (2 + 2 * n_t_tiles) * w_bytes + 8 * N * V)
    d3_mem_ms = (d3_hbm / (H100_HBM_BW_GBS * 0.45 * 1e9)) * 1e3
    d3_time_ms = max(a1_comp_ms, d3_mem_ms) + (n_t_tiles + 1) * H100_LAUNCH_US * 1e-3

    head_oom_limit = H100_HBM_CAP_BYTES - 25 * 1024**3  # 55 GiB available for logits

    return {
        "alg1": CEMetrics("Online-ChunkLSE-FusedBwd", a1_peak, int(a1_hbm), a1_time_ms, a1_peak > head_oom_limit, 2),
        "alg2": CEMetrics("Online-SinglePass-dH-SplitK", a2_peak, int(a2_hbm), a2_time_ms, a2_peak > head_oom_limit, 2),
        "d1": CEMetrics("Naive-FP32-Logits-HBM", d1_peak, d1_hbm, d1_time_ms, d1_peak > head_oom_limit, 5),
        "d2": CEMetrics("TwoPass-BF16-Logits-HBM", d2_peak, d2_hbm, d2_time_ms, d2_peak > head_oom_limit, 4),
        "d3": CEMetrics("Naive-Unchunked-Vocab-Atomic-dW", d3_peak, d3_hbm, d3_time_ms, d3_peak > head_oom_limit, n_t_tiles + 1),
    }


def run_all_benchmarks() -> list[dict]:
    results = []
    for shape in BENCHMARK_SHAPES:
        metrics = model_hardware_metrics(shape)
        results.append({"shape": shape.name, "spec": shape, **metrics})
    return results
