"""Pathway C: SageAttention2 (INT4 QK^T + FP8 PV) & SpargeAttn Two-Stage Online Filter.

Implements:
  - SageAttention2 (arXiv:2411.10958):
      * Channel-wise K mean smoothing (exact softmax shift invariance) + V mean smoothing.
      * Per-block symmetric INT4 quantization [-7, 7] for Q and K.
      * OCP FP8 E4M3 quantization for P and V with FP32 accumulation.
  - SpargeAttn (arXiv:2502.18137):
      * Stage 1: Mean-pooled compressed block descriptors + within-block cosine
        self-similarity check + coarse block softmax + TopCdf pruning to skip Q_i K_j^T.
      * Stage 2: Online softmax-aware tile skipping of P_ij V_j when tile max is far
        below running row-max (max(m_ij - m_running) < ln(pv_thresh)).
      * Analytical + empirical Stage-1 overhead FLOPs accounting across short vs long N.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .metrics import AttentionMetrics, compute_accuracy_metrics, estimate_hopper_speedup
from .video_sim import VideoAttentionBatch, make_3d_tile_permutation, permute_batch


def quantize_int4_per_block(x: np.ndarray, tile_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-block INT4 quantization in [-7, 7].

    Returns (x_int4_as_float32, scales) where x_dequant = x_int4 * scales.
    """
    N, D = x.shape
    assert N % tile_size == 0
    M = N // tile_size
    blocks = x.reshape(M, tile_size, D)
    amax = np.max(np.abs(blocks), axis=(1, 2), keepdims=True)
    scales = np.maximum(amax / 7.0, 1e-8).astype(np.float32)
    q = np.clip(np.round(blocks / scales), -7.0, 7.0).astype(np.float32)
    return q.reshape(N, D), scales.reshape(M)


def quantize_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    """Accurate simulation of OCP FP8 E4M3 (1 sign, 4 exp, 3 mantissa, max=448.0).

    Uses per-tensor dynamic scaling into [-448, 448], quantizes mantissa to 3 bits
    with round-to-nearest, and rescales back to FP32.
    """
    amax = float(np.max(np.abs(x)))
    if amax < 1e-12:
        return x.astype(np.float32)
    scale = amax / 448.0
    xs = x / scale

    sign = np.sign(xs)
    ax = np.abs(xs)
    # Normal range for E4M3 (bias=7): smallest normal is 2^-6 = 0.015625, max is 448.0
    subnormal_thresh = 2.0 ** -6
    # Subnormals: step = 2^-9
    sub_step = 2.0 ** -9
    sub_q = np.round(ax / sub_step) * sub_step

    # Normals: 3-bit mantissa -> step = 2^(exp - 3)
    safe_ax = np.maximum(ax, subnormal_thresh)
    exp = np.floor(np.log2(safe_ax))
    mant_step = np.exp2(exp - 3.0)
    norm_q = np.minimum(np.round(ax / mant_step) * mant_step, 448.0)

    xq = np.where(ax < subnormal_thresh, sub_q, norm_q) * sign
    return (xq * scale).astype(np.float32)


def sage_attention2(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    tile_size: int = 64,
    smooth_k: bool = True,
    smooth_v: bool = True,
    tile_mask: np.ndarray | None = None,
    pv_skip_thresh: float = 0.0,
) -> Tuple[np.ndarray, float, float]:
    """Execute SageAttention2 (INT4 QK^T + FP8 PV), optionally with block mask & Stage-2 PV skip.

    Returns (O, tile_density_qk, tile_density_pv).
    """
    N, D = Q.shape
    assert N % tile_size == 0
    M = N // tile_size
    scale = 1.0 / np.sqrt(float(D))

    # Channel-wise K mean smoothing (exact softmax shift invariance!)
    K_work = K - np.mean(K, axis=0, keepdims=True) if smooth_k else K
    # Channel-wise V mean smoothing (exact invariance since sum_j P_ij == 1)
    if smooth_v:
        v_mean = np.mean(V, axis=0, keepdims=True)
        V_work = V - v_mean
    else:
        v_mean = None
        V_work = V

    # Per-block INT4 quantization of Q and K
    Q_int4, Q_scales = quantize_int4_per_block(Q, tile_size)
    K_int4, K_scales = quantize_int4_per_block(K_work, tile_size)

    # Pre-quantize V blocks to FP8 E4M3
    V_fp8 = np.empty_like(V_work)
    for j in range(M):
        c0, c1 = j * tile_size, (j + 1) * tile_size
        V_fp8[c0:c1] = quantize_fp8_e4m3(V_work[c0:c1])

    O = np.zeros((N, D), dtype=np.float32)
    qk_tiles_run = 0
    pv_tiles_run = 0
    log_pv_thresh = np.log(pv_skip_thresh) if pv_skip_thresh > 0.0 else -np.inf

    for i in range(M):
        r0, r1 = i * tile_size, (i + 1) * tile_size
        qi = Q_int4[r0:r1]
        qs = float(Q_scales[i])
        m_i = np.full((tile_size, 1), -np.inf, dtype=np.float32)
        l_i = np.zeros((tile_size, 1), dtype=np.float32)
        acc = np.zeros((tile_size, D), dtype=np.float32)

        active_js = (
            np.flatnonzero(tile_mask[i]) if tile_mask is not None else np.arange(M)
        )
        # Order active_js with self-tile first so running max m_i warms up immediately
        # (matching FlashAttention/SpargeAttn diagonal-first scheduling for Stage-2 skip!)
        if len(active_js) > 1 and i in active_js:
            active_js = np.concatenate([[i], active_js[active_js != i]])

        for j in active_js:
            j_int = int(j)
            c0, c1 = j_int * tile_size, (j_int + 1) * tile_size
            qk_tiles_run += 1

            # INT4 GEMM -> FP32 dequantized scores
            s_ij = (qi @ K_int4[c0:c1].T) * (qs * float(K_scales[j_int]) * scale)
            m_ij = np.max(s_ij, axis=1, keepdims=True)

            # Stage-2 online softmax-aware PV skipping (SpargeAttn)
            if pv_skip_thresh > 0.0 and np.all(np.isfinite(m_i)):
                # If for every query token in tile i, max logit in tile j is far below
                # current running max m_i, exp(s_ij - m_i) < pv_skip_thresh -> skip PV!
                if float(np.max(m_ij - m_i)) < log_pv_thresh:
                    continue

            pv_tiles_run += 1
            m_new = np.maximum(m_i, m_ij)
            alpha = np.exp(m_i - m_new)
            p_ij = np.exp(s_ij - m_new)
            l_i = alpha * l_i + np.sum(p_ij, axis=1, keepdims=True)

            # FP8 E4M3 PV GEMM with FP32 accumulation
            p_ij_fp8 = quantize_fp8_e4m3(p_ij)
            acc = acc * alpha + (p_ij_fp8 @ V_fp8[c0:c1])
            m_i = m_new

        O[r0:r1] = acc / np.maximum(l_i, 1e-12)

    if v_mean is not None:
        O += v_mean

    total_tiles = float(M * M)
    return O, qk_tiles_run / total_tiles, pv_tiles_run / total_tiles


def compute_sparge_stage1_mask(
    Q: np.ndarray,
    K: np.ndarray,
    tile_size: int,
    top_cdf: float = 0.90,
    sim_threshold: float = 0.55,
    smooth_k: bool = True,
) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """SpargeAttn Stage-1 online filter: block pooling + self-similarity + TopCdf.

    Returns (tile_mask, overhead_flops_ratio, diagnostics).
    """
    N, D = Q.shape
    assert N % tile_size == 0
    M = N // tile_size
    scale = 1.0 / np.sqrt(float(D))

    # Smooth K first so persistent channel outliers don't distort cosine similarity!
    K_s = K - np.mean(K, axis=0, keepdims=True) if smooth_k else K

    Q_blk = Q.reshape(M, tile_size, D)
    K_blk = K_s.reshape(M, tile_size, D)

    # Mean-pooled block descriptors
    Q_bar = np.mean(Q_blk, axis=1)  # (M, D)
    K_bar = np.mean(K_blk, axis=1)  # (M, D)

    # Within-block cosine self-similarity (SpargeAttn homogeneity detector)
    def _block_self_sim(blk: np.ndarray, bar: np.ndarray) -> np.ndarray:
        dot = np.sum(blk * bar[:, None, :], axis=2)
        denom = (
            np.linalg.norm(blk, axis=2) * np.linalg.norm(bar, axis=1, keepdims=True)
            + 1e-8
        )
        return np.mean(dot / denom, axis=1)

    sim_q = _block_self_sim(Q_blk, Q_bar)  # (M,)
    sim_k = _block_self_sim(K_blk, K_bar)  # (M,)

    # Coarse block attention probabilities
    coarse_scores = (Q_bar @ K_bar.T) * scale
    coarse_scores -= np.max(coarse_scores, axis=1, keepdims=True)
    coarse_probs = np.exp(coarse_scores)
    coarse_probs /= np.sum(coarse_probs, axis=1, keepdims=True) + 1e-12

    # TopCdf pruning per query block (with self-similarity awareness: heterogeneous
    # query blocks use a tighter safety CDF floor to avoid dropping small objects!)
    tile_mask = np.zeros((M, M), dtype=bool)
    for i in range(M):
        # Always keep self block
        tile_mask[i, i] = True
        eff_cdf = top_cdf if sim_q[i] >= sim_threshold else min(0.99, top_cdf + 0.06)
        order = np.argsort(-coarse_probs[i], kind="stable")
        cdf = 0.0
        for j in order:
            tile_mask[i, j] = True
            cdf += float(coarse_probs[i, j])
            if cdf >= eff_cdf:
                break

    # Analytical Stage-1 online filter overhead FLOPs relative to dense 4 * N^2 * D
    dense_flops = 4.0 * N * N * D
    pooling_ops = 2.0 * N * D
    self_sim_ops = 4.0 * N * D  # dot + norms for Q and K
    coarse_gemm_ops = 2.0 * M * M * D
    # Softmax + TopCdf sort over M blocks per row (non-Tensor-Core warp sort penalty ~8x)
    sort_ops = 8.0 * M * M * max(1.0, np.log2(M))
    overhead_ratio = (pooling_ops + self_sim_ops + coarse_gemm_ops + sort_ops) / dense_flops

    diag = {
        "mean_sim_q": float(np.mean(sim_q)),
        "mean_sim_k": float(np.mean(sim_k)),
        "heterogeneous_q_frac": float(np.mean(sim_q < sim_threshold)),
    }
    return tile_mask, float(overhead_ratio), diag


def evaluate_sage_attention2(
    batch: VideoAttentionBatch,
    O_exact: np.ndarray,
    P_exact: np.ndarray,
    tile_size: int = 64,
    smooth_k: bool = True,
    smooth_v: bool = True,
    label: str = "SageAttn2 (Dense INT4/FP8)",
) -> Tuple[np.ndarray, AttentionMetrics]:
    """Evaluate dense SageAttention2 (INT4 QK^T + FP8 PV) with or without smoothing."""
    O_out, d_qk, d_pv = sage_attention2(
        batch.Q,
        batch.K,
        batch.V,
        tile_size=tile_size,
        smooth_k=smooth_k,
        smooth_v=smooth_v,
    )
    acc = compute_accuracy_metrics(O_out, O_exact, batch.stress_token_mask, P_exact, None)
    # Effective FLOPs reduction is 1.0x (dense), but Hopper/Ada speedup comes from INT4+FP8
    speedup = estimate_hopper_speedup(d_qk, d_pv, 0.0, "int4", "fp8")
    return O_out, AttentionMetrics(
        method=label,
        regime=batch.regime,
        tile_size=tile_size,
        N=batch.N,
        D=batch.D,
        token_density=1.0,
        tile_density_qk=d_qk,
        tile_density_pv=d_pv,
        wasted_masked_compute_pct=0.0,
        overhead_flops_ratio=0.0,
        effective_flop_reduction=1.0,
        est_hopper_speedup=speedup,
        **acc,
    )


def evaluate_sparge_attn(
    batch: VideoAttentionBatch,
    O_exact: np.ndarray,
    P_exact: np.ndarray,
    tile_shape: Tuple[int, int, int],
    top_cdf: float = 0.90,
    pv_skip_thresh: float = 0.03,
    use_3d_tile_order: bool = True,
    quantized: bool = True,
    label: str = "SpargeAttn",
) -> Tuple[np.ndarray, AttentionMetrics]:
    """Evaluate SpargeAttn (Two-Stage Online Filter + SageAttention2 INT4/FP8)."""
    tile_size = tile_shape[0] * tile_shape[1] * tile_shape[2]
    if use_3d_tile_order:
        perm, inv_perm, _ = make_3d_tile_permutation(
            batch.T, batch.H, batch.W, tile_shape
        )
        work = permute_batch(batch, perm)
    else:
        perm, inv_perm = None, None
        work = batch

    tile_mask, overhead_ratio, _ = compute_sparge_stage1_mask(
        work.Q, work.K, tile_size=tile_size, top_cdf=top_cdf, smooth_k=True
    )

    if quantized:
        O_work, d_qk, d_pv = sage_attention2(
            work.Q,
            work.K,
            work.V,
            tile_size=tile_size,
            smooth_k=True,
            smooth_v=True,
            tile_mask=tile_mask,
            pv_skip_thresh=pv_skip_thresh,
        )
        qk_prec, pv_prec = "int4", "fp8"
    else:
        # Unquantized FP16/FP32 ablation of SpargeAttn's two-stage filter alone
        from .sparse_patterns import _execute_block_sparse_attention

        O_work = _execute_block_sparse_attention(
            work.Q, work.K, work.V, tile_mask, tile_size
        )
        d_qk = float(np.mean(tile_mask))
        d_pv = d_qk
        qk_prec, pv_prec = "fp16", "fp16"

    O_out = O_work[inv_perm] if inv_perm is not None else O_work
    tok_mask_tiled = np.repeat(np.repeat(tile_mask, tile_size, axis=0), tile_size, axis=1)
    tok_mask_raster = (
        tok_mask_tiled[np.ix_(inv_perm, inv_perm)] if inv_perm is not None else tok_mask_tiled
    )

    acc = compute_accuracy_metrics(
        O_out, O_exact, batch.stress_token_mask, P_exact, tok_mask_raster
    )
    avg_density = 0.5 * (d_qk + d_pv)
    eff_flop_red = 1.0 / max(avg_density + overhead_ratio, 1e-9)
    speedup = estimate_hopper_speedup(d_qk, d_pv, overhead_ratio, qk_prec, pv_prec)

    return O_out, AttentionMetrics(
        method=label,
        regime=batch.regime,
        tile_size=tile_size,
        N=batch.N,
        D=batch.D,
        token_density=d_qk,
        tile_density_qk=d_qk,
        tile_density_pv=d_pv,
        wasted_masked_compute_pct=0.0,
        overhead_flops_ratio=overhead_ratio,
        effective_flop_reduction=eff_flop_red,
        est_hopper_speedup=speedup,
        **acc,
    )


def analyze_sparge_short_sequence_overhead(
    D: int = 64, tile_size: int = 64
) -> List[Dict[str, object]]:
    """Quantify SpargeAttn Stage-1 overhead as a function of sequence length N.

    Verifies the audit's failure mode: filtering overhead erodes gains on short N < 4K.
    """
    rows: List[Dict[str, object]] = []
    # Assume typical 30% QK tile density and 22% PV tile density
    d_qk, d_pv = 0.30, 0.22
    for N in [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]:
        M = N // tile_size
        dense_flops = 4.0 * N * N * D
        # Pooling + self-sim (6 N D) + coarse QK (2 M^2 D) + scalar TopCdf sort (8 M^2 log2 M)
        # Plus fixed kernel launch overhead equivalent to ~1.5e7 FLOPs on Hopper
        stage1_ops = (
            6.0 * N * D
            + 2.0 * M * M * D
            + 8.0 * M * M * max(1.0, np.log2(M))
            + 1.5e7
        )
        overhead_ratio = stage1_ops / dense_flops
        sp_fp16 = estimate_hopper_speedup(d_qk, d_pv, overhead_ratio, "fp16", "fp16")
        sp_int4 = estimate_hopper_speedup(d_qk, d_pv, overhead_ratio, "int4", "fp8")
        rows.append(
            {
                "N": N,
                "tile_size": tile_size,
                "num_tiles": M,
                "overhead_pct_of_dense": round(100.0 * overhead_ratio, 2),
                "sparge_fp16_speedup": round(sp_fp16, 2),
                "sparge_int4_fp8_speedup": round(sp_int4, 2),
            }
        )
    return rows
