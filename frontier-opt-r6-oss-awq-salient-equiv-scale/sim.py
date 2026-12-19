#!/usr/bin/env python3
"""AWQ Salient-Channel Equivalence Scaling (`frontier-opt-r6-oss-awq-salient-equiv-scale`).

Extracted from `mit-han-lab/llm-awq` (`awq/quantize/auto_scale.py`, `_search_module_scale`):
  - Exact algebraic equivalence: `(X diag(s)^{-1}) (diag(s) W) = X W`
  - Zero-overhead RMSNorm absorption: `RMSNorm(H; gamma / s) (diag(s) W) = RMSNorm(H; gamma) W`
  - Grid-searched per-channel scaling `s_j = clamp(mean(|X_j|)^alpha, 1e-4)` normalized by
    `sqrt(max(s) * min(s))` over `alpha in [0, 1]` (21 grid points) before group-wise INT4 RTN.
  - Compares Exact FP64 vs Naive Group-Wise INT4 RTN vs AWQ Optimal Equivalence Scaling vs
    Top-1% Salient-Only Scaling vs Over-Scaled (`alpha = 2.0`) failure mode.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


def rmsnorm(H: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Exact FP64 RMSNorm: (H / rms(H)) * gamma."""
    rms = np.sqrt(np.mean(H ** 2, axis=-1, keepdims=True) + eps)
    return (H / rms) * gamma[None, :]


def quantize_int4_groupwise_rtn(
    W: np.ndarray,
    group_size: int = 128,
    bits: int = 4,
) -> np.ndarray:
    """Symmetric group-wise INT4 Round-to-Nearest (RTN) quantization along input channels.

    W has shape (D_in, D_out). Groups are formed along D_in (matching LLM linear layer
    input-channel quantization groups of size 128).
    """
    d_in, d_out = W.shape
    if d_in % group_size != 0:
        raise ValueError(f"D_in ({d_in}) must be divisible by group_size ({group_size})")

    qmax = (1 << (bits - 1)) - 1  # 7 for signed INT4 [-7, 7]
    W_g = W.reshape(d_in // group_size, group_size, d_out)
    max_abs = np.max(np.abs(W_g), axis=1, keepdims=True)
    scale = np.where(max_abs > 0.0, max_abs / qmax, 1.0)
    q = np.clip(np.rint(W_g / scale), -qmax, qmax)
    return (q * scale).reshape(d_in, d_out)


def compute_awq_scales(X: np.ndarray, alpha: float) -> np.ndarray:
    """AWQ per-channel scale `s_j = mean(|X_j|)^alpha`, geometrically normalized."""
    x_scale = np.mean(np.abs(X), axis=0)
    s = np.maximum(x_scale, 1e-4) ** alpha
    s = s / math.sqrt(float(np.max(s) * np.min(s)))
    return s


def search_awq_optimal_scales(
    X: np.ndarray,
    W: np.ndarray,
    group_size: int = 128,
    n_grid: int = 20,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Grid-search alpha in {0, 1/n_grid, ..., 1} minimizing output MSE (mit-han-lab/llm-awq)."""
    Y_ref = X @ W
    best_alpha = 0.0
    best_scales = np.ones(W.shape[0], dtype=np.float64)
    best_mse = float("inf")
    best_W_eff = W.copy()

    for i in range(n_grid + 1):
        alpha = i / float(n_grid)
        s = compute_awq_scales(X, alpha)
        W_scaled_q = quantize_int4_groupwise_rtn(W * s[:, None], group_size=group_size)
        W_eff = W_scaled_q / s[:, None]
        Y_hat = X @ W_eff
        mse = float(np.mean((Y_ref - Y_hat) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha
            best_scales = s
            best_W_eff = W_eff

    return best_alpha, best_scales, best_W_eff, best_mse


def sqnr_db(ref: np.ndarray, hat: np.ndarray) -> float:
    sig = float(np.mean(ref ** 2))
    err = float(np.mean((ref - hat) ** 2))
    if err == 0.0:
        return float("inf")
    return 10.0 * math.log10(sig / err)


def run_benchmarks(
    seed: int = 42,
    batch_tokens: int = 256,
    d_in: int = 512,
    d_out: int = 512,
    group_size: int = 128,
) -> Dict[str, object]:
    """Run deterministic AWQ vs Naive INT4 RTN benchmark with RMSNorm fusion verification."""
    rng = np.random.default_rng(seed)

    # Synthetic LLM pre-norm hidden states H and RMSNorm gain gamma with top-1% salient channels
    H = rng.standard_normal((batch_tokens, d_in))
    gamma = rng.uniform(0.8, 1.2, size=d_in)
    n_salient = max(1, d_in // 100)  # Top ~1% salient channels (5 of 512)
    salient_idx = rng.choice(d_in, size=n_salient, replace=False)
    gamma[salient_idx] *= 22.0  # Emergent LLM activation outlier channels (~22x)

    X = rmsnorm(H, gamma)
    W = rng.standard_normal((d_in, d_out)) / math.sqrt(d_in)
    Y_ref = X @ W

    # 1. Naive group-wise INT4 RTN (alpha = 0, s = 1)
    W_rtn = quantize_int4_groupwise_rtn(W, group_size=group_size)
    Y_rtn = X @ W_rtn
    mse_rtn = float(np.mean((Y_ref - Y_rtn) ** 2))
    sqnr_rtn = sqnr_db(Y_ref, Y_rtn)

    # 2. AWQ Optimal Per-Channel Equivalence Scaling (grid search alpha in [0, 1])
    best_alpha, s_opt, W_awq_eff, mse_awq = search_awq_optimal_scales(
        X, W, group_size=group_size, n_grid=20
    )
    Y_awq = X @ W_awq_eff
    sqnr_awq = sqnr_db(Y_ref, Y_awq)

    # 3. Verify exact pre-quantization algebraic equivalence (< 1e-12)
    #    (a) Direct matrix scaling: (X diag(s)^{-1}) (diag(s) W) == X W
    Y_equiv_direct = (X / s_opt[None, :]) @ (W * s_opt[:, None])
    equiv_direct_err = float(np.max(np.abs(Y_ref - Y_equiv_direct)))

    #    (b) Zero-overhead RMSNorm absorption: RMSNorm(H, gamma / s) (diag(s) W) == X W
    gamma_fused = gamma / s_opt
    X_fused = rmsnorm(H, gamma_fused)
    Y_equiv_rmsnorm = X_fused @ (W * s_opt[:, None])
    equiv_rmsnorm_err = float(np.max(np.abs(Y_ref - Y_equiv_rmsnorm)))

    #    (c) Quantized fused inference parity: RMSNorm(H, gamma/s) @ Q(diag(s) W) == X @ (Q(diag(s) W) / s)
    W_awq_scaled_q = quantize_int4_groupwise_rtn(W * s_opt[:, None], group_size=group_size)
    Y_awq_fused = X_fused @ W_awq_scaled_q
    quant_fusion_parity_err = float(np.max(np.abs(Y_awq - Y_awq_fused)))

    # 4. Over-scaling failure mode (alpha = 2.0): blows up quantization group scale for non-salient channels
    s_over = compute_awq_scales(X, alpha=2.0)
    W_over_eff = quantize_int4_groupwise_rtn(W * s_over[:, None], group_size=group_size) / s_over[:, None]
    Y_over = X @ W_over_eff
    mse_over = float(np.mean((Y_ref - Y_over) ** 2))
    sqnr_over = sqnr_db(Y_ref, Y_over)

    # 5. Pure weight-magnitude scaling (ignoring activations, s_j = mean(|W_j|)^0.5) — fails to protect salient X
    w_mag = np.mean(np.abs(W), axis=1)
    s_wonly = np.maximum(w_mag, 1e-4) ** 0.5
    s_wonly = s_wonly / math.sqrt(float(np.max(s_wonly) * np.min(s_wonly)))
    W_wonly_eff = quantize_int4_groupwise_rtn(W * s_wonly[:, None], group_size=group_size) / s_wonly[:, None]
    Y_wonly = X @ W_wonly_eff
    mse_wonly = float(np.mean((Y_ref - Y_wonly) ** 2))
    sqnr_wonly = sqnr_db(Y_ref, Y_wonly)

    return {
        "dims": {"B": batch_tokens, "D_in": d_in, "D_out": d_out, "group_size": group_size, "n_salient": n_salient},
        "pre_quant_equiv_direct_max_err": equiv_direct_err,
        "pre_quant_rmsnorm_fusion_max_err": equiv_rmsnorm_err,
        "quant_rmsnorm_fusion_parity_max_err": quant_fusion_parity_err,
        "naive_rtn_int4": {"mse": round(mse_rtn, 6), "sqnr_db": round(sqnr_rtn, 3)},
        "awq_optimal": {
            "best_alpha": round(best_alpha, 3),
            "mse": round(mse_awq, 6),
            "sqnr_db": round(sqnr_awq, 3),
            "mse_reduction_x": round(mse_rtn / mse_awq, 3),
            "sqnr_gain_db": round(sqnr_awq - sqnr_rtn, 3),
            "scale_min": round(float(np.min(s_opt)), 4),
            "scale_max": round(float(np.max(s_opt)), 4),
        },
        "overscaled_alpha2": {
            "mse": round(mse_over, 6),
            "sqnr_db": round(sqnr_over, 3),
            "mse_ratio_vs_rtn": round(mse_over / mse_rtn, 3),
        },
        "weight_only_scaling": {
            "mse": round(mse_wonly, 6),
            "sqnr_db": round(sqnr_wonly, 3),
            "mse_reduction_x": round(mse_rtn / mse_wonly, 3),
        },
    }


def main() -> int:
    res = run_benchmarks()
    d = res["dims"]
    awq = res["awq_optimal"]
    rtn = res["naive_rtn_int4"]
    ov = res["overscaled_alpha2"]
    wo = res["weight_only_scaling"]
    print(f"AWQ Salient-Channel Equivalence Scaling (B={d['B']}, D_in={d['D_in']}, D_out={d['D_out']}, g={d['group_size']}, salient={d['n_salient']})")
    print(f"  Pre-quant direct equivalence max err   : {res['pre_quant_equiv_direct_max_err']:.2e}")
    print(f"  Pre-quant RMSNorm fusion max err       : {res['pre_quant_rmsnorm_fusion_max_err']:.2e}")
    print(f"  Quantized RMSNorm fusion parity err    : {res['quant_rmsnorm_fusion_parity_max_err']:.2e}")
    print(f"  Naive INT4 RTN                         : MSE={rtn['mse']:.6f} | SQNR={rtn['sqnr_db']:6.3f} dB")
    print(f"  Weight-Only Scaling (no activation)    : MSE={wo['mse']:.6f} | SQNR={wo['sqnr_db']:6.3f} dB ({wo['mse_reduction_x']:.2f}x)")
    print(f"  Over-Scaled AWQ (alpha=2.0)            : MSE={ov['mse']:.6f} | SQNR={ov['sqnr_db']:6.3f} dB ({ov['mse_ratio_vs_rtn']:.2f}x worse)")
    print(
        f"  AWQ Optimal (alpha*={awq['best_alpha']:.2f}, s in [{awq['scale_min']}, {awq['scale_max']}]) : "
        f"MSE={awq['mse']:.6f} | SQNR={awq['sqnr_db']:6.3f} dB "
        f"({awq['mse_reduction_x']:.2f}x MSE reduction, +{awq['sqnr_gain_db']:.2f} dB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
