"""
8-Bit Blockwise Dynamic-Exponent AdamW Optimizer State Quantization & Drift Bounds Simulator.

Compares 2 novel research-grade algorithms against 3 falsified dead-end baselines:
  Novel A1: Blockwise-DynamicTree-8Bit-AdamW (block size B=256/2048, non-linear dynamic-exponent 256-level LUT)
  Novel A2: Stochastic-Floor-Blockwise-8Bit-AdamW (dynamic-exponent LUT + unbiased stochastic rounding + v_t floor)
  Dead End D1: Global-PerTensor-Linear-Int8 (single absmax scale -> catastrophic outlier underflow)
  Dead End D2: Unscaled-FixedRange-FP8-State (fixed-exponent FP8 without blockwise absmax -> v_t underflow blowup)
  Dead End D3: FP32-Uncompressed-AdamW (exact reference, 8 bytes/param HBM hardware wall: 560 GB for 70B)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


def build_dynamic_exponent_codebook(signed: bool = True) -> np.ndarray:
    """
    Constructs a 256-level non-linear dynamic-exponent (piecewise log-spaced) codebook in [-1, 1] (signed)
    or [0, 1] (unsigned), allocating high precision near 0 while covering 6+ orders of magnitude.
    """
    if signed:
        # 127 positive levels log-spaced from 1e-6 to 1.0, 0.0, and 128 negative levels (symmetric)
        pos = np.geomspace(1e-6, 1.0, 127, dtype=np.float64)
        neg = -np.geomspace(1e-6, 1.0, 128, dtype=np.float64)[::-1]
        cb = np.concatenate([neg, np.array([0.0], dtype=np.float64), pos])
        assert cb.shape == (256,)
        return cb
    else:
        pos = np.geomspace(1e-9, 1.0, 255, dtype=np.float64)
        cb = np.concatenate([np.array([0.0], dtype=np.float64), pos])
        assert cb.shape == (256,)
        return cb


SIGNED_LUT = build_dynamic_exponent_codebook(signed=True)
UNSIGNED_LUT = build_dynamic_exponent_codebook(signed=False)


def quantize_dequantize_blockwise_dynamic(
    x: np.ndarray,
    lut: np.ndarray,
    block_size: int = 256,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
    min_floor: float = 0.0,
) -> np.ndarray:
    """Blockwise absmax normalization + 256-level dynamic-exponent LUT quantization."""
    n = x.size
    pad = (block_size - (n % block_size)) % block_size
    x_flat = np.pad(x.ravel(), (0, pad)) if pad else x.ravel()
    blocks = x_flat.reshape(-1, block_size)
    scales = np.max(np.abs(blocks), axis=1, keepdims=True)
    safe_scales = np.where(scales > 0.0, scales, 1.0)
    norm = blocks / safe_scales

    # Find bracketing LUT indices
    idx_hi = np.searchsorted(lut, norm, side="left")
    idx_hi = np.clip(idx_hi, 0, len(lut) - 1)
    idx_lo = np.clip(idx_hi - 1, 0, len(lut) - 1)

    lo_val = lut[idx_lo]
    hi_val = lut[idx_hi]

    if stochastic and rng is not None:
        span = hi_val - lo_val
        prob_hi = np.where(span > 0.0, (norm - lo_val) / np.where(span > 0.0, span, 1.0), 0.0)
        u = rng.random(norm.shape)
        chosen = np.where(u < prob_hi, hi_val, lo_val)
    else:
        chosen = np.where(np.abs(norm - lo_val) <= np.abs(hi_val - norm), lo_val, hi_val)

    deq = (chosen * scales).ravel()[:n].reshape(x.shape)
    if min_floor > 0.0:
        deq = np.maximum(deq, min_floor)
    return deq


def quantize_dequantize_pertensor_linear_int8(x: np.ndarray, signed: bool = True) -> np.ndarray:
    """Dead End D1: Single global absmax scale + uniform linear int8."""
    scale = float(np.max(np.abs(x)))
    if scale == 0.0:
        return np.zeros_like(x)
    if signed:
        q = np.round((x / scale) * 127.0)
        return (q / 127.0) * scale
    else:
        q = np.round((np.maximum(x, 0.0) / scale) * 255.0)
        return (q / 255.0) * scale


def quantize_dequantize_unscaled_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    """
    Dead End D2: Fixed-exponent FP8 E4M3 (min normal = 2^-6 = 0.015625, min subnormal = 2^-9 = 0.001953,
    max = 448.0) WITHOUT blockwise absmax scaling. Underflows small AdamW second moments v_t < 1e-3 to 0!
    """
    min_sub = 2.0 ** -9
    max_val = 448.0
    xc = np.clip(x, -max_val, max_val)
    abs_x = np.abs(xc)
    # Zero out anything below FP8 E4M3 minimum representable subnormal
    underflowed = abs_x < (min_sub * 0.5)
    # Quantize remaining with 3-bit mantissa precision (~12.5% step)
    with np.errstate(divide="ignore", invalid="ignore"):
        exp = np.floor(np.log2(np.where(underflowed, 1.0, abs_x)))
        step = (2.0 ** exp) / 8.0
        q = np.round(xc / step) * step
    return np.where(underflowed, 0.0, q)


@dataclass(frozen=True)
class OptResult:
    name: str
    final_loss: float
    rel_loss_gap_pct: float
    max_update_drift: float
    mean_update_drift: float
    bytes_per_param: float
    hbm_70b_gb: float
    compression_vs_fp32: float
    diverged: bool


def run_adamw_benchmark(
    seed: int = 42,
    dim: int = 2048,
    steps: int = 80,
    lr: float = 0.02,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    wd: float = 0.01,
    block_size: int = 256,
) -> Dict[str, OptResult]:
    """
    Runs all 5 AdamW optimizer variants on an ill-conditioned diagonal quadratic with injected
    heavy-tailed +/-25-sigma gradient outliers (mimicking Transformer LayerNorm/Attention outlier channels).
    """
    rng = np.random.default_rng(seed)
    # Ill-conditioned curvature spanning 4 orders of magnitude
    curv = np.geomspace(1e-3, 10.0, dim, dtype=np.float64)
    w_init = rng.standard_normal(dim).astype(np.float64) * 0.5
    # Pre-generate deterministic heavy-tailed noise with sparse 25-sigma outlier spikes in block 0
    noise_steps = []
    for t in range(steps):
        z = rng.standard_normal(dim).astype(np.float64) * 0.01
        # Inject 25-sigma outlier in channel 0 (block 0) to stress per-tensor vs blockwise isolation
        z[0] += (25.0 if (t % 2 == 0) else -25.0) * 0.4
        noise_steps.append(z)

    def simulate(mode: str) -> Tuple[float, List[np.ndarray], bool]:
        w = w_init.copy()
        m = np.zeros(dim, dtype=np.float64)
        v = np.zeros(dim, dtype=np.float64)
        local_rng = np.random.default_rng(seed + 7)
        updates: List[np.ndarray] = []
        diverged = False

        for t in range(1, steps + 1):
            g = curv * w + noise_steps[t - 1]
            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * (g * g)

            if mode == "A1_BlockwiseDynamic8Bit":
                m = quantize_dequantize_blockwise_dynamic(m, SIGNED_LUT, block_size=block_size, stochastic=False)
                v = quantize_dequantize_blockwise_dynamic(v, UNSIGNED_LUT, block_size=block_size, stochastic=False)
            elif mode == "A2_StochasticFloorBlockwise8Bit":
                m = quantize_dequantize_blockwise_dynamic(
                    m, SIGNED_LUT, block_size=block_size, stochastic=True, rng=local_rng
                )
                v = quantize_dequantize_blockwise_dynamic(
                    v, UNSIGNED_LUT, block_size=block_size, stochastic=True, rng=local_rng, min_floor=1e-16
                )
            elif mode == "D1_GlobalPerTensorInt8":
                m = quantize_dequantize_pertensor_linear_int8(m, signed=True)
                v = quantize_dequantize_pertensor_linear_int8(v, signed=False)
            elif mode == "D2_UnscaledFixedFP8":
                m = quantize_dequantize_unscaled_fp8_e4m3(m)
                v = np.maximum(0.0, quantize_dequantize_unscaled_fp8_e4m3(v))
            elif mode == "D3_FP32Uncompressed":
                pass

            m_hat = m / (1.0 - beta1 ** t)
            v_hat = v / (1.0 - beta2 ** t)
            step_upd = lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * w)
            if not np.all(np.isfinite(step_upd)) or float(np.max(np.abs(step_upd))) > 1e3:
                diverged = True
                step_upd = np.clip(np.nan_to_num(step_upd, nan=1e3, posinf=1e3, neginf=-1e3), -1e3, 1e3)
            w = w - step_upd
            updates.append(step_upd)

        final_loss = float(0.5 * np.mean(curv * (w * w)))
        if not np.isfinite(final_loss) or final_loss > 10.0:
            diverged = True
        return final_loss, updates, diverged

    ref_loss, ref_updates, _ = simulate("D3_FP32Uncompressed")
    bpp_map = {
        "A1_BlockwiseDynamic8Bit": 2.0 + 8.0 / block_size,
        "A2_StochasticFloorBlockwise8Bit": 2.0 + 8.0 / block_size,
        "D1_GlobalPerTensorInt8": 2.0,
        "D2_UnscaledFixedFP8": 2.0,
        "D3_FP32Uncompressed": 8.0,
    }

    results: Dict[str, OptResult] = {}
    for mode in [
        "A1_BlockwiseDynamic8Bit",
        "A2_StochasticFloorBlockwise8Bit",
        "D1_GlobalPerTensorInt8",
        "D2_UnscaledFixedFP8",
        "D3_FP32Uncompressed",
    ]:
        loss, updates, div = simulate(mode)
        drifts = [float(np.mean(np.abs(u - ru))) for u, ru in zip(updates, ref_updates)]
        bpp = bpp_map[mode]
        hbm_70b = (70e9 * bpp) / 1e9
        rel_gap = ((loss - ref_loss) / max(ref_loss, 1e-12)) * 100.0
        results[mode] = OptResult(
            name=mode,
            final_loss=round(loss, 6),
            rel_loss_gap_pct=round(rel_gap, 4),
            max_update_drift=round(max(drifts), 6),
            mean_update_drift=round(float(np.mean(drifts)), 6),
            bytes_per_param=round(bpp, 5),
            hbm_70b_gb=round(hbm_70b, 2),
            compression_vs_fp32=round(8.0 / bpp, 4),
            diverged=div,
        )
    return results


def verify_outlier_isolation_metric(seed: int = 42, block_size: int = 256) -> Tuple[float, float]:
    """
    Measures quantization L1 error on normal channels (blocks 1..7) when block 0 contains a 1000x outlier.
    Returns (blockwise_normal_err, global_int8_normal_err).
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(8 * block_size).astype(np.float64) * 1e-2
    x[0] = 50.0  # 5000x outlier in block 0
    q_bw = quantize_dequantize_blockwise_dynamic(x, SIGNED_LUT, block_size=block_size)
    q_gl = quantize_dequantize_pertensor_linear_int8(x, signed=True)
    bw_err = float(np.mean(np.abs(q_bw[block_size:] - x[block_size:])))
    gl_err = float(np.mean(np.abs(q_gl[block_size:] - x[block_size:])))
    return bw_err, gl_err


if __name__ == "__main__":
    bw_err, gl_err = verify_outlier_isolation_metric()
    print(f"Outlier isolation (normal blocks L1 err): blockwise={bw_err:.2e}, global_int8={gl_err:.2e} ({gl_err/max(bw_err,1e-15):.1f}x worse)")
    res = run_adamw_benchmark()
    for k, v in res.items():
        print(f"  {k:32s}: {v}")
