"""Numerical FP4/FP8 activation quantization fidelity & 100K-GPU Pareto optimizer.

Evaluates:
1. Bit-exact activation quantization fidelity on heavy-tailed Transformer activations
   (+/-10 sigma outlier channels):
   - MXFP4-16 + Block-16 Hadamard + UE4M3 scales (4.5 bits/elem)
   - FP8-E4M3 (8.0 bits/elem)
   - Dead End D1: Naive Uniform FP4-E2M1 (global tensor scale / coarse block-128)
2. 100K-GPU cluster topology model (102,400 GPUs = TP=8 x PP x DP, NVLink5 +
   3-tier IB-800G fat-tree P2P latency + rail congestion) and exact Pareto frontier
   comparing 1F1B-BF16, DualPipe-BF16, DualPipe-FP8, Recompute-All DualPipe (D2),
   Deep Unquantized PP=64 (D3), DualPipe-FP4-Pareto, and SlackAbsorb-100K-CoOpt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np

from pipeline_sim import (
    PipelineConfig,
    ScheduleResult,
    schedule_1f1b,
    schedule_dualpipe_baseline,
    schedule_dualpipe_fp4_pareto,
    schedule_slack_absorb_100k,
)

# Exact OCP FP4-E2M1 representable positive levels: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
FP4_E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def hadamard_matrix(n: int) -> np.ndarray:
    """Normalized orthonormal Walsh-Hadamard matrix H_n / sqrt(n) for power-of-2 n."""
    assert n > 0 and (n & (n - 1)) == 0
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n)


def quantize_fp4_e2m1_block(
    x: np.ndarray,
    block_size: int,
    use_hadamard: bool = False,
) -> np.ndarray:
    """Exact FP4-E2M1 block quantization with optional block Hadamard rotation."""
    orig_shape = x.shape
    flat = x.reshape(-1, block_size).astype(np.float64)
    H = hadamard_matrix(block_size) if use_hadamard else None
    if H is not None:
        flat = flat @ H

    # Per-block UE4M3-style scale (power-of-2 / fine mantissa scale mapped to max=6.0)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 6.0, 1.0)
    # Quantize scale to 8-bit UE4M3 precision (3-bit mantissa = 8 steps per octave)
    exp = np.floor(np.log2(np.maximum(scale, 1e-12)))
    mant = np.round((scale / (2.0 ** exp) - 1.0) * 8.0) / 8.0
    q_scale = (1.0 + mant) * (2.0 ** exp)
    q_scale = np.maximum(q_scale, 1e-12)

    normed = flat / q_scale
    signs = np.sign(normed)
    abs_n = np.abs(normed)
    # Nearest FP4-E2M1 level
    idx = np.argmin(np.abs(abs_n[:, :, None] - FP4_E2M1_LEVELS[None, None, :]), axis=2)
    q_vals = signs * FP4_E2M1_LEVELS[idx] * q_scale

    if H is not None:
        q_vals = q_vals @ H.T
    return q_vals.reshape(orig_shape)


def quantize_fp8_e4m3_block(x: np.ndarray, block_size: int = 128) -> np.ndarray:
    """Simulated FP8-E4M3 (3-bit mantissa, max 448.0) per-block quantization."""
    orig_shape = x.shape
    flat = x.reshape(-1, block_size).astype(np.float64)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 448.0, 1.0)
    normed = flat / scale
    # E4M3 has 3 mantissa bits -> relative quantization step 2^-3 = 0.125
    abs_n = np.abs(normed)
    nonzero = abs_n > 1e-9
    q_abs = np.zeros_like(abs_n)
    e = np.floor(np.log2(np.where(nonzero, abs_n, 1.0)))
    m = np.round((abs_n / (2.0 ** e) - 1.0) * 8.0) / 8.0
    q_abs = np.where(nonzero, (1.0 + m) * (2.0 ** e), 0.0)
    q_vals = np.sign(normed) * q_abs * scale
    return q_vals.reshape(orig_shape)


@dataclass(frozen=True)
class QuantFidelityReport:
    method: str
    bits_per_elem: float
    sqnr_db: float
    rel_l2_err: float
    grad_cosine_sim: float


def evaluate_activation_quantization_fidelity(seed: int = 42) -> Dict[str, QuantFidelityReport]:
    """Deterministic numerical parity benchmark on heavy-tailed Transformer activations.

    Generates a (256, 512) activation matrix with 2% +/-10 sigma outlier channels
    (realistic LLM residual/LayerNorm distribution) and computes exact activation
    SQNR, relative L2 error, and backward weight-gradient (dW = dY^T @ X) cosine
    similarity vs FP64 reference.
    """
    rng = np.random.default_rng(seed)
    B, D = 256, 512
    X = rng.standard_normal((B, D))
    # Inject +/-10 sigma persistent outlier channels (2% of channels = 10 channels)
    outlier_cols = rng.choice(D, size=10, replace=False)
    X[:, outlier_cols] *= 10.0

    # Downstream gradient dY for backward weight-gradient fidelity check
    dY = rng.standard_normal((B, 128))
    dW_ref = dY.T @ X
    dW_ref_norm = float(np.linalg.norm(dW_ref))
    x_norm = float(np.linalg.norm(X))

    def measure(name: str, bits: float, X_q: np.ndarray) -> QuantFidelityReport:
        err = X - X_q
        err_norm = float(np.linalg.norm(err))
        sqnr_db = 20.0 * math.log10(x_norm / max(err_norm, 1e-15))
        rel_l2 = err_norm / x_norm
        dW_q = dY.T @ X_q
        cos = float(np.sum(dW_ref * dW_q) / (dW_ref_norm * float(np.linalg.norm(dW_q)) + 1e-15))
        return QuantFidelityReport(
            method=name,
            bits_per_elem=bits,
            sqnr_db=sqnr_db,
            rel_l2_err=rel_l2,
            grad_cosine_sim=cos,
        )

    # 1. FP8-E4M3 (boundary stages)
    X_fp8 = quantize_fp8_e4m3_block(X, block_size=128)
    # 2. MXFP4-16 + Block-16 Hadamard + UE4M3 (DualPipe-FP4-Pareto interior stages)
    X_mxfp4_had = quantize_fp4_e2m1_block(X, block_size=16, use_hadamard=True)
    # 3. Dead End D1: Naive Uniform FP4-E2M1 (coarse block-512 / global row scale, no Hadamard)
    X_naive_fp4 = quantize_fp4_e2m1_block(X, block_size=512, use_hadamard=False)

    return {
        "FP8-E4M3": measure("FP8-E4M3", 8.0, X_fp8),
        "MXFP4-16-Had": measure("MXFP4-16-Had", 4.5, X_mxfp4_had),
        "Naive-FP4-D1": measure("Naive-FP4-D1", 4.0, X_naive_fp4),
    }


@dataclass(frozen=True)
class Cluster100KPoint:
    """100K-GPU cluster training step evaluation."""
    method: str
    total_gpus: int
    TP: int
    PP: int
    DP: int
    M: int
    makespan_ms: float
    bubble_fraction: float
    effective_overhead_fraction: float
    peak_act_gb: float
    peak_total_hbm_gb: float
    fits_hbm: bool
    mfu_pct: float
    verified_ok: bool


def evaluate_100k_cluster_point(
    method: str,
    PP: int,
    M: int,
    total_gpus: int = 102400,
    TP: int = 8,
    hbm_cap_gb: float = 80.0,
    peak_base_mfu_pct: float = 62.0,
) -> Cluster100KPoint:
    """Evaluate a pipeline schedule on a 102,400-GPU cluster (TP=8 x PP x DP).

    Models realistic inter-rail IB-800G P2P latency + fat-tree congestion that
    scales with PP depth (cross-SU rail hops at PP >= 32) and DP AllReduce overlap.
    """
    assert total_gpus % (TP * PP) == 0, f"{total_gpus} not divisible by TP*PP={TP*PP}"
    DP = total_gpus // (TP * PP)

    # Compute per-stage T_F, T_B, T_W inversely proportional to PP (constant model size)
    # Reference: 1.2T-param model, at PP=16: T_F = T_B = T_W = 12.0 ms, act = 2.0 GB/mb, weight = 36 GB/stage
    scale_pp = 16.0 / PP
    T_F = 12.0 * scale_pp
    T_B = 12.0 * scale_pp
    T_W = 12.0 * scale_pp
    act_gb = 2.0 * scale_pp
    weight_gb = 36.0 * scale_pp

    # Inter-rail IB-800G P2P latency for BF16 activation tensor:
    # Includes base serialization (1.4 ms) + 3-tier fat-tree hop & tail congestion at high PP
    rail_congestion = 1.0 + 0.025 * max(0, PP - 8)
    T_p2p_bf16 = 1.4 * rail_congestion

    cfg = PipelineConfig(
        P=PP,
        M=M,
        T_F=T_F,
        T_B=T_B,
        T_W=T_W,
        T_p2p_bf16=T_p2p_bf16,
        act_gb_bf16_per_mb=act_gb,
        weight_gb_per_stage=weight_gb,
        p2p_precision="BF16",
    )

    if method == "1F1B-BF16":
        res = schedule_1f1b(cfg, precision="BF16")
    elif method == "DualPipe-BF16":
        res = schedule_dualpipe_baseline(cfg, precision="BF16", p2p_precision="BF16", v_shape=False, name="DualPipe-BF16")
    elif method == "DualPipe-FP8":
        res = schedule_dualpipe_baseline(cfg, precision="FP8", p2p_precision="FP8", v_shape=True, name="DualPipe-FP8")
    elif method == "Recompute-All-DualPipe-D2":
        res = schedule_dualpipe_baseline(cfg, precision="RECOMPUTE_ALL", p2p_precision="BF16", v_shape=True, name="Recompute-All-DualPipe-D2")
    elif method == "DualPipe-FP4-Pareto":
        res = schedule_dualpipe_fp4_pareto(cfg, boundary_fp8_stages=1, p2p_precision="FP8")
    elif method == "SlackAbsorb-100K-CoOpt":
        res = schedule_slack_absorb_100k(cfg, hbm_cap_gb=hbm_cap_gb, boundary_fp8_stages=1, p2p_precision="MXFP4")
    else:
        raise ValueError(f"Unknown method: {method}")

    # DP AllReduce non-overlapped tail penalty grows modestly with log2(DP)
    dp_tail_frac = 0.015 * (math.log2(max(DP, 2)) / 10.0)
    # Effective MFU = base_mfu * (1 - effective_overhead) * (1 - dp_tail_frac)
    mfu = peak_base_mfu_pct * (1.0 - res.effective_overhead_fraction) * (1.0 - dp_tail_frac)

    return Cluster100KPoint(
        method=method,
        total_gpus=total_gpus,
        TP=TP,
        PP=PP,
        DP=DP,
        M=M,
        makespan_ms=res.makespan,
        bubble_fraction=res.bubble_fraction,
        effective_overhead_fraction=res.effective_overhead_fraction,
        peak_act_gb=res.peak_act_gb,
        peak_total_hbm_gb=res.peak_total_hbm_gb,
        fits_hbm=(res.peak_total_hbm_gb <= hbm_cap_gb),
        mfu_pct=mfu,
        verified_ok=res.verified_ok,
    )


def compute_pareto_frontier(points: List[Cluster100KPoint]) -> List[Cluster100KPoint]:
    """Exact 2D Pareto frontier minimizing (peak_total_hbm_gb, effective_overhead_fraction)."""
    frontier: List[Cluster100KPoint] = []
    for p in points:
        dominated = False
        for q in points:
            if q is p:
                continue
            if (
                q.peak_total_hbm_gb <= p.peak_total_hbm_gb + 1e-9
                and q.effective_overhead_fraction <= p.effective_overhead_fraction + 1e-9
                and (
                    q.peak_total_hbm_gb < p.peak_total_hbm_gb - 1e-9
                    or q.effective_overhead_fraction < p.effective_overhead_fraction - 1e-9
                )
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(p)
    frontier.sort(key=lambda x: x.peak_total_hbm_gb)
    return frontier
