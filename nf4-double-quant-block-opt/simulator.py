"""Simulator for NormalFloat4 double-quantization block-size & second-order scale bit-allocation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

# Exact QLoRA NF4 codebook (16 levels, 7 negative + exact 0.0 + 8 positive, normalized to [-1, 1])
NF4_CODEBOOK = np.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=np.float64,
)

# Uniform 4-bit symmetric grid (16 levels in [-1, 1])
INT4_CODEBOOK = np.linspace(-1.0, 1.0, 16, dtype=np.float64)


@dataclass(frozen=True)
class QuantResult:
    method: str
    sqnr_db: float
    mse: float
    max_abs_err: float
    effective_bpw: float
    scale_mse: float


def compute_sqnr_db(orig: np.ndarray, recon: np.ndarray) -> Tuple[float, float, float]:
    diff = orig - recon
    mse = float(np.mean(diff * diff))
    sig_pow = float(np.mean(orig * orig))
    sqnr = 10.0 * np.log10(max(sig_pow, 1e-30) / max(mse, 1e-30))
    max_err = float(np.max(np.abs(diff)))
    return sqnr, mse, max_err


def _quantize_to_codebook(norm_vals: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """Nearest-level quantization to 1D sorted codebook via midpoints."""
    midpoints = 0.5 * (codebook[:-1] + codebook[1:])
    idx = np.searchsorted(midpoints, norm_vals)
    return codebook[idx]


def quantize_blocks_single(
    weights: np.ndarray,
    block_size: int,
    codebook: np.ndarray,
    scale_bits: int = 32,
) -> Tuple[np.ndarray, np.ndarray, float]:
    flat = weights.reshape(-1)
    n = flat.size
    assert n % block_size == 0
    blocks = flat.reshape(-1, block_size)
    scales = np.max(np.abs(blocks), axis=1)
    safe_scales = np.where(scales > 1e-12, scales, 1.0)
    q_blocks = _quantize_to_codebook(blocks / safe_scales[:, None], codebook)
    recon = (q_blocks * scales[:, None]).reshape(weights.shape)
    bpw = 4.0 + float(scale_bits) / float(block_size)
    return recon, scales, bpw


def double_quant_scales_log(
    scales: np.ndarray,
    b2: int,
    b1q_bits: int,
    b2_bits: int = 32,
) -> Tuple[np.ndarray, float]:
    """Second-order log-domain unsigned quantization of positive block absmax scales."""
    n_s = scales.size
    pad = (-n_s) % b2
    s_padded = np.pad(scales, (0, pad), mode="edge") if pad > 0 else scales
    eps = 1e-12
    log_s = np.log2(np.maximum(s_padded, eps)).reshape(-1, b2)
    s_min = np.min(log_s, axis=1, keepdims=True)
    s_max = np.max(log_s, axis=1, keepdims=True)
    span = np.maximum(s_max - s_min, 1e-12)
    levels = (1 << b1q_bits) - 1
    q_int = np.round((log_s - s_min) / span * levels)
    q_int = np.clip(q_int, 0.0, float(levels))
    log_recon = s_min + (q_int / float(levels)) * span
    recon_scales = np.power(2.0, log_recon).reshape(-1)[:n_s]
    # Zero out truly zero blocks
    recon_scales = np.where(scales > eps, recon_scales, 0.0)
    # Metadata: b1q_bits per scale + 2 * b2_bits (min, max) per B2 scales
    n_super = (n_s + b2 - 1) // b2
    total_meta_bits = n_s * b1q_bits + n_super * (2 * b2_bits)
    return recon_scales, float(total_meta_bits)


def double_quant_scales_linear(
    scales: np.ndarray,
    b2: int,
    b1q_bits: int,
    b2_bits: int = 32,
) -> Tuple[np.ndarray, float]:
    """Linear absmax double-quantization of positive scales (naive baseline when b1q is small)."""
    n_s = scales.size
    pad = (-n_s) % b2
    s_padded = np.pad(scales, (0, pad), mode="edge") if pad > 0 else scales
    groups = s_padded.reshape(-1, b2)
    g_max = np.max(groups, axis=1, keepdims=True)
    safe_max = np.where(g_max > 1e-12, g_max, 1.0)
    levels = (1 << b1q_bits) - 1
    q_int = np.round(groups / safe_max * levels)
    q_int = np.clip(q_int, 0.0, float(levels))
    recon_scales = (q_int / float(levels) * g_max).reshape(-1)[:n_s]
    n_super = (n_s + b2 - 1) // b2
    total_meta_bits = n_s * b1q_bits + n_super * b2_bits
    return recon_scales, float(total_meta_bits)


def run_alg1_nf4_logscale_dq(weights: np.ndarray, b1: int = 64, b2: int = 256, b1q: int = 8) -> QuantResult:
    """Novel Algorithm 1: NF4 with B1=64 and log-domain unsigned 8-bit double quantization."""
    flat = weights.reshape(-1)
    blocks = flat.reshape(-1, b1)
    scales = np.max(np.abs(blocks), axis=1)
    safe_scales = np.where(scales > 1e-12, scales, 1.0)
    q_blocks = _quantize_to_codebook(blocks / safe_scales[:, None], NF4_CODEBOOK)
    dq_scales, meta_bits = double_quant_scales_log(scales, b2=b2, b1q_bits=b1q, b2_bits=32)
    recon = (q_blocks * dq_scales[:, None]).reshape(weights.shape)
    sqnr, mse, max_err = compute_sqnr_db(weights, recon)
    scale_mse = float(np.mean((scales - dq_scales) ** 2))
    bpw = 4.0 + meta_bits / float(flat.size)
    return QuantResult("NF4-DoubleQuant-LogScale-B64", sqnr, mse, max_err, bpw, scale_mse)


def run_alg2_nf4_adaptive_pareto_dq(
    weights: np.ndarray,
    fine_fraction: float = 0.25,
    b2: int = 256,
) -> QuantResult:
    """
    Novel Algorithm 2: Variance/kurtosis-guided adaptive block-size NF4 Double Quantization.
    Partitions weight rows (chunks of 128) by excess kurtosis / crest factor:
      - Top `fine_fraction` (25%) heavy-tailed chunks get fine B1=32 blocks with 6-bit log-scales.
      - Remaining 75% smooth Gaussian chunks get coarse B1=128 blocks with 8-bit log-scales.
    Strictly achieves lower average bpw than fixed B1=64/b1q=8 while boosting SQNR on outlier rows.
    """
    flat = weights.reshape(-1)
    chunk = 128
    assert flat.size % chunk == 0
    chunks = flat.reshape(-1, chunk)
    n_chunks = chunks.shape[0]
    # Crest factor = max(|x|) / rms(x) per 128-weight chunk
    rms = np.sqrt(np.mean(chunks * chunks, axis=1) + 1e-12)
    crest = np.max(np.abs(chunks), axis=1) / rms
    k_fine = max(1, int(round(n_chunks * fine_fraction)))
    order = np.argsort(crest)
    fine_idx = order[-k_fine:]
    coarse_idx = order[:-k_fine]

    recon_chunks = np.empty_like(chunks)

    # Fine chunks: B1 = 32, b1q = 6-bit log scale
    fine_blocks = chunks[fine_idx].reshape(-1, 32)
    fine_scales = np.max(np.abs(fine_blocks), axis=1)
    fine_q = _quantize_to_codebook(fine_blocks / np.where(fine_scales > 1e-12, fine_scales, 1.0)[:, None], NF4_CODEBOOK)
    fine_dq_scales, fine_meta_bits = double_quant_scales_log(fine_scales, b2=b2, b1q_bits=6, b2_bits=32)
    recon_chunks[fine_idx] = (fine_q * fine_dq_scales[:, None]).reshape(-1, chunk)

    # Coarse chunks: B1 = 128, b1q = 8-bit log scale
    coarse_blocks = chunks[coarse_idx].reshape(-1, 128)
    coarse_scales = np.max(np.abs(coarse_blocks), axis=1)
    coarse_q = _quantize_to_codebook(coarse_blocks / np.where(coarse_scales > 1e-12, coarse_scales, 1.0)[:, None], NF4_CODEBOOK)
    coarse_dq_scales, coarse_meta_bits = double_quant_scales_log(coarse_scales, b2=b2, b1q_bits=8, b2_bits=32)
    recon_chunks[coarse_idx] = (coarse_q * coarse_dq_scales[:, None]).reshape(-1, chunk)

    # 1-bit routing flag per 128-weight chunk
    route_bits = float(n_chunks)
    total_meta_bits = fine_meta_bits + coarse_meta_bits + route_bits
    bpw = 4.0 + total_meta_bits / float(flat.size)

    recon = recon_chunks.reshape(weights.shape)
    sqnr, mse, max_err = compute_sqnr_db(weights, recon)
    all_orig_s = np.concatenate([fine_scales, coarse_scales])
    all_dq_s = np.concatenate([fine_dq_scales, coarse_dq_scales])
    scale_mse = float(np.mean((all_orig_s - all_dq_s) ** 2))
    return QuantResult("NF4-AdaptiveBlock-ParetoDQ", sqnr, mse, max_err, bpw, scale_mse)


def run_d1_int4_uniform_single(weights: np.ndarray, b1: int = 64) -> QuantResult:
    """Dead End D1: Uniform INT4 with single FP32 scale per B1=64 block (4.5 bpw)."""
    recon, _, bpw = quantize_blocks_single(weights, block_size=b1, codebook=INT4_CODEBOOK, scale_bits=32)
    sqnr, mse, max_err = compute_sqnr_db(weights, recon)
    return QuantResult("INT4-Uniform-SingleQuant-B64", sqnr, mse, max_err, bpw, 0.0)


def run_d2_nf4_coarse_b512(weights: np.ndarray) -> QuantResult:
    """Dead End D2: Coarse B1=512 NF4 without double quantization (4.0625 bpw)."""
    recon, _, bpw = quantize_blocks_single(weights, block_size=512, codebook=NF4_CODEBOOK, scale_bits=32)
    sqnr, mse, max_err = compute_sqnr_db(weights, recon)
    return QuantResult("NF4-CoarseBlock-B512-NoDQ", sqnr, mse, max_err, bpw, 0.0)


def run_d3_nf4_naive_4bit_linear_dq(weights: np.ndarray, b1: int = 64, b2: int = 256) -> QuantResult:
    """Dead End D3: Naive 4-bit linear double-quantization of first-order absmax scales."""
    flat = weights.reshape(-1)
    blocks = flat.reshape(-1, b1)
    scales = np.max(np.abs(blocks), axis=1)
    safe_scales = np.where(scales > 1e-12, scales, 1.0)
    q_blocks = _quantize_to_codebook(blocks / safe_scales[:, None], NF4_CODEBOOK)
    dq_scales, meta_bits = double_quant_scales_linear(scales, b2=b2, b1q_bits=4, b2_bits=32)
    recon = (q_blocks * dq_scales[:, None]).reshape(weights.shape)
    sqnr, mse, max_err = compute_sqnr_db(weights, recon)
    scale_mse = float(np.mean((scales - dq_scales) ** 2))
    bpw = 4.0 + meta_bits / float(flat.size)
    return QuantResult("NF4-Naive4BitLinearScaleDQ", sqnr, mse, max_err, bpw, scale_mse)


def generate_llm_weight_workload(name: str, seed: int) -> np.ndarray:
    """Generate realistic non-stationary LLM weight tensors with heterogeneous block variances & outliers."""
    rng = np.random.default_rng(seed)
    n_rows, n_cols = 256, 512  # 131,072 weights = 8 superblocks of 16,384
    if name == "llama3_mlp_up_proj":
        # Channel-varying variances (0.01 to 0.25) + localized outlier spikes in 20% of rows
        row_std = np.exp(rng.uniform(np.log(0.015), np.log(0.25), size=(n_rows, 1)))
        w = rng.normal(0.0, 1.0, size=(n_rows, n_cols)) * row_std
        outlier_rows = rng.choice(n_rows, size=48, replace=False)
        for r in outlier_rows:
            cols = rng.choice(n_cols, size=6, replace=False)
            w[r, cols] *= rng.uniform(7.0, 14.0, size=6)
        return w
    if name == "qwen_attn_o_proj":
        # Heavy log-normal channel scale spread (25x ratio) + sparse spikes
        row_std = np.exp(rng.uniform(np.log(0.008), np.log(0.22), size=(n_rows, 1)))
        w = rng.normal(0.0, 1.0, size=(n_rows, n_cols)) * row_std
        outlier_rows = rng.choice(n_rows, size=56, replace=False)
        for r in outlier_rows:
            cols = rng.choice(n_cols, size=5, replace=False)
            w[r, cols] *= rng.uniform(8.0, 16.0, size=5)
        return w
    if name == "deepseek_moe_expert_down":
        # Mixture of quiet Gaussian channels and high-kurtosis expert channels
        row_std = np.exp(rng.uniform(np.log(0.01), np.log(0.30), size=(n_rows, 1)))
        w = rng.normal(0.0, 1.0, size=(n_rows, n_cols)) * row_std
        outlier_rows = rng.choice(n_rows, size=52, replace=False)
        for r in outlier_rows:
            cols = rng.choice(n_cols, size=4, replace=False)
            w[r, cols] *= rng.uniform(9.0, 18.0, size=4)
        return w
    raise ValueError(f"Unknown workload: {name}")


def run_all_benchmarks() -> List[Dict[str, object]]:
    workloads = [
        ("llama3_mlp_up_proj", 7201),
        ("qwen_attn_o_proj", 7202),
        ("deepseek_moe_expert_down", 7203),
    ]
    rows: List[Dict[str, object]] = []
    for name, seed in workloads:
        w = generate_llm_weight_workload(name, seed)
        rows.append(
            {
                "workload": name,
                "alg1": run_alg1_nf4_logscale_dq(w),
                "alg2": run_alg2_nf4_adaptive_pareto_dq(w),
                "d1": run_d1_int4_uniform_single(w),
                "d2": run_d2_nf4_coarse_b512(w),
                "d3": run_d3_nf4_naive_4bit_linear_dq(w),
            }
        )
    return rows


if __name__ == "__main__":
    for r in run_all_benchmarks():
        print(
            f"{r['workload']:26s} | A1={r['alg1'].sqnr_db:5.2f}dB ({r['alg1'].effective_bpw:.4f}bpw) "
            f"| A2={r['alg2'].sqnr_db:5.2f}dB ({r['alg2'].effective_bpw:.4f}bpw) "
            f"| D1={r['d1'].sqnr_db:5.2f}dB ({r['d1'].effective_bpw:.4f}bpw) "
            f"| D2={r['d2'].sqnr_db:5.2f}dB ({r['d2'].effective_bpw:.4f}bpw) "
            f"| D3={r['d3'].sqnr_db:5.2f}dB ({r['d3'].effective_bpw:.4f}bpw)"
        )
