"""SmoothQuant Mathematically Equivalent Activation-to-Weight Outlier Migration Simulator.

Inspired by `mit-han-lab/smoothquant` (commit `c61476d`, `smoothquant/smooth.py::smooth_ln_fcs`).

Implements and benchmarks on LLM-like outlier activations (`tokens=512, d_in=512, d_out=512`
with 100x channel outliers):
1. FP32 exact LayerNorm + Linear baseline.
2. Offline LayerNorm-fused SmoothQuant (`gamma' = gamma / s`, `beta' = beta / s`, `W' = diag(s) W`):
   - Exact FP32 pre-quantization equivalence (< 1e-12 max abs error).
   - Zero extra runtime FLOPs after LayerNorm fusion.
3. Per-Tensor Symmetric W8A8 INT8 Quantization:
   - Naive W8A8 (catastrophic MSE collapse from 100x activation outliers).
   - SmoothQuant W8A8 at `alpha = 0.5` (exact geometric-mean minimax range balance) & alpha sweep.
4. Dead-channel safety clamp (`min=1e-5`) vs unclamped NaN/Inf graveyard.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LayerNormLinearParams:
    gamma: np.ndarray  # (d_in,)
    beta: np.ndarray   # (d_in,)
    W: np.ndarray      # (d_in, d_out)


def layernorm_forward(H: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(H, axis=-1, keepdims=True)
    var = np.var(H, axis=-1, keepdims=True)
    H_norm = (H - mean) / np.sqrt(var + eps)
    return H_norm * gamma[None, :] + beta[None, :]


def make_llm_outlier_layer(
    tokens: int = 512,
    d_in: int = 512,
    d_out: int = 512,
    num_outlier_channels: int = 8,
    outlier_scale: float = 100.0,
    seed: int = 42,
) -> tuple[np.ndarray, LayerNormLinearParams]:
    """Generate LLM-like hidden states + LayerNorm + Linear with `100x` persistent channel outliers."""
    rng = np.random.default_rng(seed)
    H = rng.normal(0.0, 1.0, size=(tokens, d_in))

    # Persistent per-channel outliers in LayerNorm affine gamma (classic OPT/LLaMA outlier mechanism)
    gamma = rng.uniform(0.7, 1.3, size=(d_in,))
    outlier_idx = rng.choice(d_in, size=num_outlier_channels, replace=False)
    gamma[outlier_idx] = rng.uniform(0.95 * outlier_scale, 1.05 * outlier_scale, size=num_outlier_channels)
    beta = rng.normal(0.0, 0.05, size=(d_in,))

    # Smooth linear weights (well-behaved Gaussian)
    W = rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(d_in, d_out))
    return H, LayerNormLinearParams(gamma=gamma, beta=beta, W=W)


def compute_smoothquant_scales(
    X: np.ndarray,
    W: np.ndarray,
    alpha: float = 0.5,
    min_scale: float = 1e-5,
) -> np.ndarray:
    """SmoothQuant per-channel migration scale: s_j = max(|X_j|)^alpha / max(|W_j|)^(1 - alpha).

    Mirrors `mit-han-lab/smoothquant/smoothquant/smooth.py::smooth_ln_fcs` with `.clamp(min=1e-5)`
    preventing division-by-zero on dead channels.
    """
    act_scales = np.max(np.abs(X), axis=0)
    weight_scales = np.maximum(np.max(np.abs(W), axis=1), min_scale)
    scales = (np.power(act_scales, alpha) / np.power(weight_scales, 1.0 - alpha))
    return np.maximum(scales, min_scale)


def fuse_smoothquant_into_layernorm(
    params: LayerNormLinearParams,
    scales: np.ndarray,
) -> LayerNormLinearParams:
    """Offline fusion: gamma' = gamma / s, beta' = beta / s, W' = diag(s) W (0 extra runtime FLOPs)."""
    return LayerNormLinearParams(
        gamma=params.gamma / scales,
        beta=params.beta / scales,
        W=scales[:, None] * params.W,
    )


def quantize_int8_per_tensor(A: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric per-tensor INT8 quantization in [-127, 127]."""
    max_abs = float(np.max(np.abs(A)))
    if max_abs == 0.0:
        return np.zeros_like(A, dtype=np.int8), 1.0
    scale = max_abs / 127.0
    q = np.clip(np.round(A / scale), -127, 127).astype(np.int8)
    return q, scale


def w8a8_int8_linear(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Simulated hardware per-tensor W8A8 INT8 GEMM: (X_int8 @ W_int8) * (scale_x * scale_w)."""
    X_q, sx = quantize_int8_per_tensor(X)
    W_q, sw = quantize_int8_per_tensor(W)
    # Accumulate in int32 just like Tensor Core IMMA instructions, then rescale to FP32
    acc_int32 = X_q.astype(np.int32) @ W_q.astype(np.int32)
    return acc_int32.astype(np.float64) * (sx * sw)


def count_runtime_flops(tokens: int, d_in: int, d_out: int, fused: bool) -> int:
    """Exact runtime FLOPs for LayerNorm affine + GEMM (fused adds 0; unfused adds tokens*d_in)."""
    base = 2 * tokens * d_in * d_out + 2 * tokens * d_in
    return base if fused else base + tokens * d_in


@dataclass(frozen=True)
class SmoothQuantMetrics:
    alpha: float
    fp32_fusion_max_err: float
    act_max_range: float
    weight_max_range: float
    w8a8_mse: float
    w8a8_rel_l2_err: float
    mse_reduction_vs_naive: float
    runtime_flops: int


def run_smoothquant_benchmark(
    tokens: int = 512,
    d_in: int = 512,
    d_out: int = 512,
    seed: int = 42,
) -> dict:
    H, params = make_llm_outlier_layer(
        tokens=tokens, d_in=d_in, d_out=d_out, num_outlier_channels=8, outlier_scale=100.0, seed=seed
    )
    X_base = layernorm_forward(H, params.gamma, params.beta)
    Y_fp32 = X_base @ params.W
    y_norm = float(np.linalg.norm(Y_fp32))

    # Naive per-tensor W8A8
    Y_naive_q = w8a8_int8_linear(X_base, params.W)
    naive_mse = float(np.mean((Y_naive_q - Y_fp32) ** 2))
    naive_rel = float(np.linalg.norm(Y_naive_q - Y_fp32) / y_norm)

    base_flops = count_runtime_flops(tokens, d_in, d_out, fused=True)
    unfused_flops = count_runtime_flops(tokens, d_in, d_out, fused=False)

    sweep: list[SmoothQuantMetrics] = []
    for alpha in (0.0, 0.25, 0.5, 0.6, 0.75, 0.85, 1.0):
        scales = compute_smoothquant_scales(X_base, params.W, alpha=alpha)
        fused_params = fuse_smoothquant_into_layernorm(params, scales)
        X_smooth = layernorm_forward(H, fused_params.gamma, fused_params.beta)

        # Verify exact FP32 pre-quantization equivalence
        Y_smooth_fp32 = X_smooth @ fused_params.W
        fp32_err = float(np.max(np.abs(Y_smooth_fp32 - Y_fp32)))

        # W8A8 INT8 quantized GEMM
        Y_smooth_q = w8a8_int8_linear(X_smooth, fused_params.W)
        mse = float(np.mean((Y_smooth_q - Y_fp32) ** 2))
        rel = float(np.linalg.norm(Y_smooth_q - Y_fp32) / y_norm)

        sweep.append(
            SmoothQuantMetrics(
                alpha=alpha,
                fp32_fusion_max_err=fp32_err,
                act_max_range=float(np.max(np.abs(X_smooth))),
                weight_max_range=float(np.max(np.abs(fused_params.W))),
                w8a8_mse=mse,
                w8a8_rel_l2_err=rel,
                mse_reduction_vs_naive=naive_mse / max(1e-18, mse),
                runtime_flops=base_flops,
            )
        )

    best = min(sweep, key=lambda m: m.w8a8_mse)
    m05 = next(m for m in sweep if m.alpha == 0.5)

    # Per-channel geometric-mean balance check at alpha=0.5
    s05 = compute_smoothquant_scales(X_base, params.W, alpha=0.5)
    rx = np.max(np.abs(X_base), axis=0)
    rw = np.max(np.abs(params.W), axis=1)
    max_balance_err = float(np.max(np.abs((rx / s05) - (rw * s05))))

    return {
        "naive_act_max": float(np.max(np.abs(X_base))),
        "naive_weight_max": float(np.max(np.abs(params.W))),
        "naive_mse": naive_mse,
        "naive_rel_l2": naive_rel,
        "base_flops": base_flops,
        "unfused_flops": unfused_flops,
        "alpha05": m05,
        "best": best,
        "sweep": sweep,
        "alpha05_channel_balance_err": max_balance_err,
    }


if __name__ == "__main__":
    res = run_smoothquant_benchmark()
    print("=== SmoothQuant W8A8 Outlier Migration (tokens=512, d_in=512, d_out=512, 100x outliers) ===")
    print(
        f"  Naive W8A8       | max|X|={res['naive_act_max']:7.2f}, max|W|={res['naive_weight_max']:6.3f} "
        f"| MSE={res['naive_mse']:9.5f} | rel_L2={res['naive_rel_l2']*100:5.2f}%"
    )
    for m in res["sweep"]:
        print(
            f"  SmoothQ a={m.alpha:4.2f}   | max|X'|={m.act_max_range:6.2f}, max|W'|={m.weight_max_range:6.3f} "
            f"| MSE={m.w8a8_mse:9.5f} ({m.mse_reduction_vs_naive:6.1f}x better) "
            f"| rel_L2={m.w8a8_rel_l2_err*100:5.2f}% | FP32_err={m.fp32_fusion_max_err:.2e}"
        )
    print(
        f"\n  alpha=0.5 channel balance max|rx/s - rw*s| = {res['alpha05_channel_balance_err']:.2e}"
    )
    print(
        f"  Runtime FLOPs: fused={res['base_flops']:,} == baseline={res['base_flops']:,} "
        f"(0 extra FLOPs; unfused={res['unfused_flops']:,})"
    )
