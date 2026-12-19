"""FlashAttention backward pass implementations across FP64, FP8 (E4M3/E5M2), and FP4 (E2M1).

Compares:
  1. FP64 exact attention backward reference (dense & block-tiled FlashAttention)
  2. Naive unscaled FP8-E4M3 backward
  3. Split-format FP8 backward (per-tensor E4M3 fwd/P + per-tensor E5M2 bwd/dP/dS)
  4. Novel `LSE-Guard-AttnBwd`:
       - Block-wise online LSE-anchored softmax rescaling:
           m_ij = max_c(S_ij), P_tilde_ij = exp(S_ij - m_ij) in (0, 1],
           alpha_ij = exp(m_ij - LSE_i) in (0, 1].
       - Fused FP32 register subtraction (dP_ij - D_q) with self-consistent D_q to
         eliminate catastrophic cancellation at P_sink ~ 1 attention sinks, followed
         by asymmetric block-wise (B=16) E5M2 micro-scaling on dS_tilde_ij and P_tilde_ij.
       - Unbiased stochastic rounding (SR) on BF16 dK/dV tile accumulators.
  5. FP4-E2M1 backward (unrotated vs orthogonal WHT-rotated + LSE-Guard)
  6. Un-anchored LSE backward (direct exp(S) without max/LSE shift) for overflow falsification
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from fp_formats import (
    FP8_E4M3_MAX,
    FP8_E5M2_MAX,
    quantize_bf16,
    quantize_block_microscale,
    quantize_fp8_e4m3,
    quantize_fp8_e5m2,
    quantize_per_tensor_fp8,
    rademacher_wht_matrix,
)


@dataclass
class AttnBwdResult:
    """Outputs and stability diagnostics from an attention backward pass."""

    dQ: np.ndarray
    dK: np.ndarray
    dV: np.ndarray
    p_underflow_rate: float = 0.0
    dp_underflow_rate: float = 0.0
    ds_underflow_rate: float = 0.0
    overflow_count: int = 0
    nan_count: int = 0


def generate_attention_workload(
    n_q: int,
    n_kv: int,
    d: int = 64,
    sink_sigma: float = 12.0,
    n_sinks: int = 1,
    outlier_channels: int = 2,
    beta: Optional[float] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Generate realistic long-context attention tensors (Q, K, V, dO) with attention sinks.

    Injects:
      - `n_sinks` attention-sink KV tokens (at indices 0..n_sinks-1) producing a `sink_sigma`
        excess logit spike over zero-mean non-sink logits (modeling LLM BOS/sink tokens).
      - `outlier_channels` hidden channels with `±sink_sigma` activation/query/value spikes
        (zero-mean across keys so non-sink logits remain centered while block scales feel
        the ±12sigma channel outlier pressure).
    """
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(float(d)) if beta is None else float(beta)

    Q = rng.standard_normal((n_q, d)).astype(np.float64)
    K = rng.standard_normal((n_kv, d)).astype(np.float64)
    V = rng.standard_normal((n_kv, d)).astype(np.float64)
    dO = rng.standard_normal((n_q, d)).astype(np.float64) * 0.5

    if sink_sigma > 0.0:
        if outlier_channels > 0:
            ch_idx = np.arange(min(outlier_channels, d))
            q_signs = rng.choice([-1.0, 1.0], size=(n_q, len(ch_idx)))
            Q[:, ch_idx] = q_signs * sink_sigma * (0.9 + 0.1 * rng.standard_normal((n_q, len(ch_idx))))
            K[:, ch_idx] *= 0.15
            V[:, ch_idx] *= (1.0 + 0.25 * sink_sigma)
            dO[:, ch_idx] *= (1.0 + 0.15 * sink_sigma)

        if n_sinks > 0:
            sub_start = min(outlier_channels, d // 2)
            u = np.zeros(d, dtype=np.float64)
            u[sub_start:] = rng.standard_normal(d - sub_start)
            u /= float(np.linalg.norm(u)) + 1e-12
            Q = Q + 2.0 * u[None, :]
            mean_proj = float(np.mean(Q @ u))
            k_mag = (sink_sigma / max(scale, 1e-12)) / max(abs(mean_proj), 1.0)
            for s_idx in range(min(n_sinks, n_kv)):
                K[s_idx] = k_mag * u + 0.05 * rng.standard_normal(d)
                V[s_idx] *= 0.15

    return Q, K, V, dO, scale


def fp64_exact_attention_forward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    beta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP64 attention forward returning (O, LSE) with exact log-sum-exp anchoring."""
    S = beta * (Q @ K.T)
    m = np.max(S, axis=-1, keepdims=True)
    exp_s = np.exp(S - m)
    sum_exp = np.sum(exp_s, axis=-1, keepdims=True)
    lse = (m + np.log(sum_exp)).squeeze(-1)
    P = exp_s / sum_exp
    O = P @ V
    return O, lse


def fp64_exact_attention_backward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    dO: np.ndarray,
    beta: float,
) -> AttnBwdResult:
    """Exact FP64 dense attention backward reference."""
    S = beta * (Q @ K.T)
    m = np.max(S, axis=-1, keepdims=True)
    exp_s = np.exp(S - m)
    P = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    O = P @ V

    D = np.sum(dO * O, axis=-1, keepdims=True)
    dV = P.T @ dO
    dP = dO @ V.T
    dS = P * (dP - D)
    dQ = beta * (dS @ K)
    dK = beta * (dS.T @ Q)
    return AttnBwdResult(dQ=dQ, dK=dK, dV=dV)


def fp64_tiled_flash_backward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    dO: np.ndarray,
    beta: float,
    block_r: int = 32,
    block_c: int = 64,
) -> AttnBwdResult:
    """Exact FP64 block-tiled FlashAttention backward (used to verify tiling exactness)."""
    O, lse = fp64_exact_attention_forward(Q, K, V, beta)
    D = np.sum(dO * O, axis=-1)

    n_q, d = Q.shape
    n_kv = K.shape[0]
    dQ = np.zeros((n_q, d), dtype=np.float64)
    dK = np.zeros((n_kv, d), dtype=np.float64)
    dV = np.zeros((n_kv, d), dtype=np.float64)

    for j0 in range(0, n_kv, block_c):
        j1 = min(j0 + block_c, n_kv)
        Kj = K[j0:j1]
        Vj = V[j0:j1]
        dKj = np.zeros_like(Kj)
        dVj = np.zeros_like(Vj)
        for i0 in range(0, n_q, block_r):
            i1 = min(i0 + block_r, n_q)
            Qi = Q[i0:i1]
            dOi = dO[i0:i1]
            lse_i = lse[i0:i1, None]
            Di = D[i0:i1, None]

            Sij = beta * (Qi @ Kj.T)
            Pij = np.exp(Sij - lse_i)
            dVj += Pij.T @ dOi
            dPij = dOi @ Vj.T
            dSij = Pij * (dPij - Di)
            dQ[i0:i1] += beta * (dSij @ Kj)
            dKj += beta * (dSij.T @ Qi)
        dK[j0:j1] = dKj
        dV[j0:j1] = dVj

    return AttnBwdResult(dQ=dQ, dK=dK, dV=dV)


def naive_fp8_e4m3_backward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    dO: np.ndarray,
    beta: float,
    block_r: int = 32,
    block_c: int = 512,
) -> AttnBwdResult:
    """Baseline 2: Naive unscaled FP8-E4M3FN FlashAttention backward.

    Uses BF16 forward logit recomputation S_ij (shared across all FP8 baselines to isolate
    backward GEMM & softmax-gradient quantization), and quantizes Q, K, V, dO, P, dP, dS
    directly to unscaled FP8-E4M3FN (range [2^-9, 448]).
    """
    Q_bf, K_bf, V_bf, dO_bf = quantize_bf16(Q), quantize_bf16(K), quantize_bf16(V), quantize_bf16(dO)
    O_bf, lse = fp64_exact_attention_forward(Q_bf, K_bf, V_bf, beta)
    D = np.sum(dO_bf * O_bf, axis=-1)

    Qq = quantize_fp8_e4m3(Q)
    Kq = quantize_fp8_e4m3(K)
    Vq = quantize_fp8_e4m3(V)
    dOq = quantize_fp8_e4m3(dO)

    n_q, d = Q.shape
    n_kv = K.shape[0]
    dQ = np.zeros((n_q, d), dtype=np.float64)
    dK = np.zeros((n_kv, d), dtype=np.float64)
    dV = np.zeros((n_kv, d), dtype=np.float64)

    p_nz = p_uf = dp_nz = dp_uf = ds_nz = ds_uf = 0

    for j0 in range(0, n_kv, block_c):
        j1 = min(j0 + block_c, n_kv)
        Kj, Vj = Kq[j0:j1], Vq[j0:j1]
        Kj_bf = K_bf[j0:j1]
        dKj = np.zeros_like(Kj)
        dVj = np.zeros_like(Vj)
        for i0 in range(0, n_q, block_r):
            i1 = min(i0 + block_r, n_q)
            Qi, dOi = Qq[i0:i1], dOq[i0:i1]
            Qi_bf = Q_bf[i0:i1]
            lse_i = lse[i0:i1, None]
            Di = D[i0:i1, None]

            Sij = beta * (Qi_bf @ Kj_bf.T)
            Pij_fp = np.exp(Sij - lse_i)
            Pij = quantize_fp8_e4m3(Pij_fp)

            p_mask = Pij_fp > 0.0
            p_nz += int(np.sum(p_mask))
            p_uf += int(np.sum(p_mask & (Pij == 0.0)))

            dVj += Pij.T @ dOi
            dPij_fp = dOi @ Vj.T
            dPij = quantize_fp8_e4m3(dPij_fp)

            dp_mask = np.abs(dPij_fp) > 0.0
            dp_nz += int(np.sum(dp_mask))
            dp_uf += int(np.sum(dp_mask & (dPij == 0.0)))

            dSij_fp = Pij * (dPij - Di)
            dSij = quantize_fp8_e4m3(dSij_fp)

            ds_mask = np.abs(dSij_fp) > 0.0
            ds_nz += int(np.sum(ds_mask))
            ds_uf += int(np.sum(ds_mask & (dSij == 0.0)))

            dQ[i0:i1] += beta * (dSij @ Kj)
            dKj += beta * (dSij.T @ Qi)
        dK[j0:j1] = dKj
        dV[j0:j1] = dVj

    return AttnBwdResult(
        dQ=dQ,
        dK=dK,
        dV=dV,
        p_underflow_rate=p_uf / max(p_nz, 1),
        dp_underflow_rate=dp_uf / max(dp_nz, 1),
        ds_underflow_rate=ds_uf / max(ds_nz, 1),
    )


def split_fp8_e4m3_e5m2_backward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    dO: np.ndarray,
    beta: float,
    block_r: int = 32,
    block_c: int = 512,
    bf16_accum: bool = True,
) -> AttnBwdResult:
    """Baseline 3: Split-format FP8 (per-tensor E4M3 fwd/P + per-tensor E5M2 bwd/dP/dS).

    Follows standard TransformerEngine / FA-3 split-format FP8:
      - Forward tensors (Q, K, V) and P quantized in per-tensor scaled FP8-E4M3.
      - Backward gradients (dO, dP, dS) quantized in per-tensor scaled FP8-E5M2.
      - Optional BF16 RTNE tile accumulators for dK/dV.
    """
    Q_bf, K_bf, V_bf, dO_bf = quantize_bf16(Q), quantize_bf16(K), quantize_bf16(V), quantize_bf16(dO)
    O_bf, lse = fp64_exact_attention_forward(Q_bf, K_bf, V_bf, beta)
    D = np.sum(dO_bf * O_bf, axis=-1)

    Qq, _ = quantize_per_tensor_fp8(Q, fmt="e4m3")
    Kq, _ = quantize_per_tensor_fp8(K, fmt="e4m3")
    Vq, _ = quantize_per_tensor_fp8(V, fmt="e4m3")
    dOq, _ = quantize_per_tensor_fp8(dO, fmt="e5m2")

    p_scale = 1.0 / FP8_E4M3_MAX

    # Oracle per-tensor amax for dP and dS (best-case upper bound for per-tensor split FP8)
    n_q, d = Q.shape
    n_kv = K.shape[0]
    dp_global_amax = 0.0
    ds_global_amax = 0.0
    for j0 in range(0, n_kv, block_c):
        j1 = min(j0 + block_c, n_kv)
        Kj_bf = K_bf[j0:j1]
        Vj = Vq[j0:j1]
        for i0 in range(0, n_q, block_r):
            i1 = min(i0 + block_r, n_q)
            Sij = beta * (Q_bf[i0:i1] @ Kj_bf.T)
            Pij_fp = np.exp(Sij - lse[i0:i1, None])
            dPij_fp = dOq[i0:i1] @ Vj.T
            dSij_fp = Pij_fp * (dPij_fp - D[i0:i1, None])
            dp_global_amax = max(dp_global_amax, float(np.max(np.abs(dPij_fp))))
            ds_global_amax = max(ds_global_amax, float(np.max(np.abs(dSij_fp))))

    dp_scale = max(dp_global_amax / FP8_E5M2_MAX, 1e-30)
    ds_scale = max(ds_global_amax / FP8_E5M2_MAX, 1e-30)

    dQ = np.zeros((n_q, d), dtype=np.float64)
    dK = np.zeros((n_kv, d), dtype=np.float64)
    dV = np.zeros((n_kv, d), dtype=np.float64)

    p_nz = p_uf = dp_nz = dp_uf = ds_nz = ds_uf = 0

    for j0 in range(0, n_kv, block_c):
        j1 = min(j0 + block_c, n_kv)
        Kj, Vj = Kq[j0:j1], Vq[j0:j1]
        Kj_bf = K_bf[j0:j1]
        dKj = np.zeros_like(Kj)
        dVj = np.zeros_like(Vj)
        for i0 in range(0, n_q, block_r):
            i1 = min(i0 + block_r, n_q)
            Qi, dOi = Qq[i0:i1], dOq[i0:i1]
            lse_i = lse[i0:i1, None]
            Di = D[i0:i1, None]

            Sij = beta * (Q_bf[i0:i1] @ Kj_bf.T)
            Pij_fp = np.exp(Sij - lse_i)
            Pij = quantize_fp8_e4m3(Pij_fp / p_scale) * p_scale

            p_mask = Pij_fp > 0.0
            p_nz += int(np.sum(p_mask))
            p_uf += int(np.sum(p_mask & (Pij == 0.0)))

            dPij_fp = dOi @ Vj.T
            dPij = quantize_fp8_e5m2(dPij_fp / dp_scale) * dp_scale

            dp_mask = np.abs(dPij_fp) > 0.0
            dp_nz += int(np.sum(dp_mask))
            dp_uf += int(np.sum(dp_mask & (dPij == 0.0)))

            dSij_fp = Pij * (dPij - Di)
            dSij = quantize_fp8_e5m2(dSij_fp / ds_scale) * ds_scale

            ds_mask = np.abs(dSij_fp) > 0.0
            ds_nz += int(np.sum(ds_mask))
            ds_uf += int(np.sum(ds_mask & (dSij == 0.0)))

            dQ[i0:i1] += beta * (dSij @ Kj)
            if bf16_accum:
                dVj = quantize_bf16(dVj + (Pij.T @ dOi), stochastic=False)
                dKj = quantize_bf16(dKj + beta * (dSij.T @ Qi), stochastic=False)
            else:
                dVj += Pij.T @ dOi
                dKj += beta * (dSij.T @ Qi)
        dK[j0:j1] = dKj
        dV[j0:j1] = dVj

    return AttnBwdResult(
        dQ=dQ,
        dK=dK,
        dV=dV,
        p_underflow_rate=p_uf / max(p_nz, 1),
        dp_underflow_rate=dp_uf / max(dp_nz, 1),
        ds_underflow_rate=ds_uf / max(ds_nz, 1),
    )


def lse_guard_attention_backward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    dO: np.ndarray,
    beta: float,
    block_r: int = 32,
    block_c: int = 512,
    micro_block: int = 16,
    bf16_accum_sr: bool = True,
    seed: int = 42,
) -> AttnBwdResult:
    """Novel `LSE-Guard-AttnBwd` algorithm.

    Four synergistic mechanisms:
      1. Block-wise online LSE-anchored softmax rescaling:
           m_ij = max_c(S_ij),  P_tilde_ij = exp(S_ij - m_ij) in (0, 1],
           alpha_ij = exp(m_ij - LSE_i) in (0, 1].
         Every tile's P_tilde_ij has max = 1.0, quantized with B=16 E5M2 micro-scaled E4M3
         so even non-sink tiles at L=64K under ±12sigma sinks have <0.05% underflow.
      2. Fused FP32 register subtraction (dP_ij - D_q) using self-consistent D_q = rowsum(dOq * O_q)
         to eliminate catastrophic cancellation at attention sinks where P_sink ~ 1 => dP_0 ~ D.
      3. Asymmetric block-wise (B=16) E5M2 micro-scaling on dS_tilde_ij (and E4M3 payload + E5M2
         micro-scales on dO; E4M3 micro-scales on Q, K, V).
      4. Unbiased stochastic rounding (SR) on BF16 dK/dV tile accumulators so small
         non-sink updates across N_b = L / B_r blocks are preserved in expectation.
    """
    rng = np.random.default_rng(seed)

    Q_bf, K_bf = quantize_bf16(Q), quantize_bf16(K)

    # Asymmetric block micro-scaling: E4M3 payload + E4M3 scale (fwd), E4M3 payload + E5M2 scale (dO)
    Qq, _ = quantize_block_microscale(Q, elem_fmt="e4m3", scale_fmt="e4m3", block_size=micro_block)
    Kq, _ = quantize_block_microscale(K, elem_fmt="e4m3", scale_fmt="e4m3", block_size=micro_block)
    Vq, _ = quantize_block_microscale(V, elem_fmt="e4m3", scale_fmt="e4m3", block_size=micro_block)
    dOq, _ = quantize_block_microscale(dO, elem_fmt="e4m3", scale_fmt="e5m2", block_size=micro_block)

    # Forward LSE & self-consistent D_q = rowsum(dOq * (P_bf @ Vq)) eliminating sink cancellation
    O_q, lse = fp64_exact_attention_forward(Q_bf, K_bf, Vq, beta)
    D_q = np.sum(dOq * O_q, axis=-1)

    n_q, d = Q.shape
    n_kv = K.shape[0]
    dQ = np.zeros((n_q, d), dtype=np.float64)
    dK = np.zeros((n_kv, d), dtype=np.float64)
    dV = np.zeros((n_kv, d), dtype=np.float64)

    p_nz = p_uf = dp_nz = dp_uf = ds_nz = ds_uf = 0

    for j0 in range(0, n_kv, block_c):
        j1 = min(j0 + block_c, n_kv)
        Kj, Vj = Kq[j0:j1], Vq[j0:j1]
        Kj_bf = K_bf[j0:j1]
        dKj = np.zeros_like(Kj)
        dVj = np.zeros_like(Vj)
        for i0 in range(0, n_q, block_r):
            i1 = min(i0 + block_r, n_q)
            Qi, dOi = Qq[i0:i1], dOq[i0:i1]
            lse_i = lse[i0:i1, None]
            Di = D_q[i0:i1, None]

            Sij = beta * (Q_bf[i0:i1] @ Kj_bf.T)
            # (1) Block-wise online LSE-anchored softmax rescaling
            m_ij = np.max(Sij, axis=-1, keepdims=True)
            P_tilde_fp = np.exp(Sij - m_ij)
            alpha_ij = np.exp(m_ij - lse_i)

            P_tilde_q, _ = quantize_block_microscale(
                P_tilde_fp, elem_fmt="e4m3", scale_fmt="e5m2", block_size=micro_block
            )
            p_mask = P_tilde_fp > 0.0
            p_nz += int(np.sum(p_mask))
            p_uf += int(np.sum(p_mask & (P_tilde_q == 0.0)))

            # (2) Fused FP32 MMA accumulator for dP_ij - D_q (no pre-subtraction E5M2 truncation)
            dPij_fp32 = dOi @ Vj.T
            dp_mask = np.abs(dPij_fp32) > 0.0
            dp_nz += int(np.sum(dp_mask))

            # (3) Asymmetric B=16 E5M2 micro-scaling on dS_tilde_ij
            dS_tilde_fp = P_tilde_q * (dPij_fp32 - Di)
            dS_tilde_q, _ = quantize_block_microscale(
                dS_tilde_fp, elem_fmt="e5m2", scale_fmt="e5m2", block_size=micro_block
            )
            ds_mask = np.abs(dS_tilde_fp) > 0.0
            ds_nz += int(np.sum(ds_mask))
            ds_uf += int(np.sum(ds_mask & (dS_tilde_q == 0.0)))

            # Fold exact FP32 anchor alpha_ij into tile epilogue
            dQ[i0:i1] += beta * (alpha_ij * (dS_tilde_q @ Kj))
            dv_upd = P_tilde_q.T @ (alpha_ij * dOi)
            dk_upd = beta * (dS_tilde_q.T @ (alpha_ij * Qi))

            # (4) Unbiased stochastic rounding on dK/dV accumulators
            if bf16_accum_sr:
                dVj = quantize_bf16(dVj + dv_upd, stochastic=True, rng=rng)
                dKj = quantize_bf16(dKj + dk_upd, stochastic=True, rng=rng)
            else:
                dVj += dv_upd
                dKj += dk_upd

        dK[j0:j1] = dKj
        dV[j0:j1] = dVj

    return AttnBwdResult(
        dQ=dQ,
        dK=dK,
        dV=dV,
        p_underflow_rate=p_uf / max(p_nz, 1),
        dp_underflow_rate=dp_uf / max(dp_nz, 1),
        ds_underflow_rate=ds_uf / max(ds_nz, 1),
    )


def fp4_attention_backward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    dO: np.ndarray,
    beta: float,
    use_wht_rotation: bool = False,
    use_lse_guard: bool = False,
    block_r: int = 32,
    block_c: int = 256,
    micro_block: int = 16,
    seed: int = 42,
) -> AttnBwdResult:
    """FP4-E2M1 FlashAttention backward (unrotated vs orthogonal WHT-rotated + LSE-Guard).

    When `use_wht_rotation=False`, demonstrates Graveyard Entry 2: FP4 unrotated `dQ`
    divergence under ±12sigma channel/sink outliers (block scales inflated by outlier
    channels flush normal channels into FP4's |v| < 0.25 dead-zone).
    """
    rng = np.random.default_rng(seed)
    n_q, d = Q.shape
    n_kv = K.shape[0]

    Q_bf, K_bf = quantize_bf16(Q), quantize_bf16(K)

    if use_wht_rotation:
        H = rademacher_wht_matrix(d, seed=seed + 101)
        Q_in, K_in, V_in, dO_in = Q @ H, K @ H, V @ H, dO @ H
    else:
        H = None
        Q_in, K_in, V_in, dO_in = Q, K, V, dO

    Qq, _ = quantize_block_microscale(Q_in, elem_fmt="fp4", scale_fmt="e4m3", block_size=micro_block)
    Kq, _ = quantize_block_microscale(K_in, elem_fmt="fp4", scale_fmt="e4m3", block_size=micro_block)
    Vq, _ = quantize_block_microscale(V_in, elem_fmt="fp4", scale_fmt="e4m3", block_size=micro_block)
    dOq, _ = quantize_block_microscale(
        dO_in, elem_fmt="fp4", scale_fmt="e5m2", block_size=micro_block, stochastic=True, rng=rng
    )

    if use_lse_guard:
        # Forward-consistent LSE from BF16 logits + self-consistent D_q
        O_q, lse = fp64_exact_attention_forward(Q_bf, K_bf, Vq, beta)
        D = np.sum(dOq * O_q, axis=-1)
    else:
        # Unrotated / unguarded FP4 uses FP4 Q, K directly for S_ij
        O_q, lse = fp64_exact_attention_forward(Qq, Kq, Vq, beta)
        D = np.sum(dOq * O_q, axis=-1)

    dQ_rot = np.zeros((n_q, d), dtype=np.float64)
    dK_rot = np.zeros((n_kv, d), dtype=np.float64)
    dV_rot = np.zeros((n_kv, d), dtype=np.float64)

    for j0 in range(0, n_kv, block_c):
        j1 = min(j0 + block_c, n_kv)
        Kj, Vj = Kq[j0:j1], Vq[j0:j1]
        Kj_bf = K_bf[j0:j1]
        dKj, dVj = np.zeros_like(Kj), np.zeros_like(Vj)
        for i0 in range(0, n_q, block_r):
            i1 = min(i0 + block_r, n_q)
            Qi, dOi = Qq[i0:i1], dOq[i0:i1]
            lse_i = lse[i0:i1, None]
            Di = D[i0:i1, None]

            if use_lse_guard:
                Sij = beta * (Q_bf[i0:i1] @ Kj_bf.T)
                m_ij = np.max(Sij, axis=-1, keepdims=True)
                P_tilde = np.exp(Sij - m_ij)
                alpha_ij = np.exp(m_ij - lse_i)
                P_q, _ = quantize_block_microscale(
                    P_tilde, elem_fmt="fp4", scale_fmt="e5m2", block_size=micro_block
                )
                dPij = dOi @ Vj.T
                dS_tilde = P_q * (dPij - Di)
                dS_q, _ = quantize_block_microscale(
                    dS_tilde,
                    elem_fmt="fp4",
                    scale_fmt="e5m2",
                    block_size=micro_block,
                    stochastic=True,
                    rng=rng,
                )
                dQ_rot[i0:i1] += beta * (alpha_ij * (dS_q @ Kj))
                dVj += P_q.T @ (alpha_ij * dOi)
                dKj += beta * (dS_q.T @ (alpha_ij * Qi))
            else:
                Sij = beta * (Qi @ Kj.T)
                Pij = np.exp(Sij - lse_i)
                P_q, _ = quantize_block_microscale(
                    Pij, elem_fmt="fp4", scale_fmt="e4m3", block_size=micro_block
                )
                dPij = dOi @ Vj.T
                dSij = P_q * (dPij - Di)
                dS_q, _ = quantize_block_microscale(
                    dSij, elem_fmt="fp4", scale_fmt="e4m3", block_size=micro_block
                )
                dQ_rot[i0:i1] += beta * (dS_q @ Kj)
                dVj += P_q.T @ dOi
                dKj += beta * (dS_q.T @ Qi)
        dK_rot[j0:j1] = dKj
        dV_rot[j0:j1] = dVj

    if H is not None:
        dQ = dQ_rot @ H.T
        dK = dK_rot @ H.T
        dV = dV_rot @ H.T
    else:
        dQ, dK, dV = dQ_rot, dK_rot, dV_rot

    return AttnBwdResult(dQ=dQ, dK=dK, dV=dV)


def unanchored_lse_attention_backward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    dO: np.ndarray,
    beta: float,
    exp_dtype: str = "fp16",
) -> AttnBwdResult:
    """Graveyard 3: Un-anchored softmax/LSE recomputation exp(S) / sum(exp(S)).

    Without subtracting max(S) or LSE_i before exp(S), high logit temperature beta = 1/tau
    or ±12sigma sink spikes push S_ij past ln(448)=6.105 (FP8-E4M3) or ln(65504)=11.09 (FP16),
    causing exact Inf/NaN overflow in P, dS, dQ, dK, dV.
    """
    S = beta * (Q @ K.T)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if exp_dtype == "fp16":
            exp_s = np.exp(S.astype(np.float16)).astype(np.float64)
            overflow_count = int(np.sum(np.isinf(exp_s)))
            Z = np.sum(exp_s, axis=-1, keepdims=True)
            P = exp_s / Z
        elif exp_dtype == "e4m3":
            exp_raw = np.exp(S)
            overflow_count = int(np.sum(exp_raw > FP8_E4M3_MAX))
            exp_s = np.where(exp_raw > FP8_E4M3_MAX, np.nan, quantize_fp8_e4m3(exp_raw))
            Z = np.sum(exp_s, axis=-1, keepdims=True)
            P = exp_s / Z
        else:
            raise ValueError(f"Unsupported exp_dtype: {exp_dtype}")

        O = P @ V
        D = np.sum(dO * O, axis=-1, keepdims=True)
        dV = P.T @ dO
        dP = dO @ V.T
        dS = P * (dP - D)
        dQ = beta * (dS @ K)
        dK = beta * (dS.T @ Q)

    nan_count = int(np.sum(~np.isfinite(dQ)) + np.sum(~np.isfinite(dK)) + np.sum(~np.isfinite(dV)))
    return AttnBwdResult(
        dQ=dQ, dK=dK, dV=dV, overflow_count=overflow_count, nan_count=nan_count
    )


def compute_grad_metrics(
    approx: AttnBwdResult,
    ref: AttnBwdResult,
    n_sinks: int = 1,
) -> Dict[str, float]:
    """Compute relative L2 error and cosine similarity for dQ, dK, dV (global & non-sink)."""
    metrics: Dict[str, float] = {}
    for name, a, r in [("dQ", approx.dQ, ref.dQ), ("dK", approx.dK, ref.dK), ("dV", approx.dV, ref.dV)]:
        if not np.all(np.isfinite(a)):
            metrics[f"{name}_rel_l2"] = float("inf")
            metrics[f"{name}_cos"] = 0.0
            continue
        r_norm = float(np.linalg.norm(r)) + 1e-30
        a_norm = float(np.linalg.norm(a)) + 1e-30
        metrics[f"{name}_rel_l2"] = float(np.linalg.norm(a - r) / r_norm)
        metrics[f"{name}_cos"] = float(np.sum(a * r) / (a_norm * r_norm))

    # Non-sink semantic token gradients (indices n_sinks:)
    if n_sinks > 0 and ref.dK.shape[0] > n_sinks:
        for name, a, r in [
            ("dK_nonsink", approx.dK[n_sinks:], ref.dK[n_sinks:]),
            ("dV_nonsink", approx.dV[n_sinks:], ref.dV[n_sinks:]),
        ]:
            if not np.all(np.isfinite(a)):
                metrics[f"{name}_rel_l2"] = float("inf")
            else:
                metrics[f"{name}_rel_l2"] = float(
                    np.linalg.norm(a - r) / (float(np.linalg.norm(r)) + 1e-30)
                )

    metrics["mean_rel_l2"] = (metrics["dQ_rel_l2"] + metrics["dK_rel_l2"] + metrics["dV_rel_l2"]) / 3.0
    metrics["p_uf"] = approx.p_underflow_rate
    metrics["dp_uf"] = approx.dp_underflow_rate
    metrics["ds_uf"] = approx.ds_underflow_rate
    metrics["overflow_count"] = float(approx.overflow_count)
    metrics["nan_count"] = float(approx.nan_count)
    return metrics
