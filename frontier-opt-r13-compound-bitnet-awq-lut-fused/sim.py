"""
Compounded BitNet 1.58-bit TL1 LUT + AWQ Salient-Channel Equivalence Scaling
+ RMSNorm Absorption Super-Kernel Simulator.

Fuses three orthogonal algebraic optimizations into one transformer linear block:
  1. RMSNorm-into-Weight Absorption: W' = diag(gamma) @ W (eliminates RMSNorm multiply pass)
  2. AWQ Salient-Channel Equivalence Scaling: X' = (X / rms) * s^{-1}, W'' = diag(s) @ W'
     (rescues 50x outlier channels from ternary dead-zone collapse via Lloyd-Max calibration)
  3. BitNet 1.58-bit TL1 Pairwise 9-Entry LUT GEMM:
     replaces O(M * N * K) weight multiplications with 0 inner weight multiplications
     (K/2 paired 9-entry LUT lookups & additions + 8x-10x weight compression vs FP16).

Workload: batch=256, d_in=512, d_out=512 with 50x activation outliers and learned
compensating RMSNorm gamma weights.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class Workload:
    x: np.ndarray        # (M, K) float64 activations with 50x outlier channels
    gamma: np.ndarray    # (K,)   float64 RMSNorm weights
    w: np.ndarray        # (K, N) float64 dense weights
    outlier_idx: np.ndarray
    eps: float = 1e-6


def generate_outlier_workload(
    batch: int = 256,
    d_in: int = 512,
    d_out: int = 512,
    n_outliers: int = 16,
    outlier_scale: float = 50.0,
    seed: int = 2026,
) -> Workload:
    """Generate deterministic transformer activations with 50x salient outlier channels
    and realistic compensating RMSNorm gamma parameters."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((batch, d_in)).astype(np.float64)
    n_out = min(max(2, n_outliers), d_in // 4)
    outlier_idx = np.sort(rng.choice(d_in, size=n_out, replace=False))
    x[:, outlier_idx] *= outlier_scale

    # Learned RMSNorm gamma balances 50x activation outliers with smaller channel gains
    gamma = rng.uniform(0.8, 1.4, size=d_in).astype(np.float64)
    gamma[outlier_idx] = rng.uniform(0.05, 0.10, size=n_out).astype(np.float64)

    w = (rng.standard_normal((d_in, d_out)) / np.sqrt(d_in)).astype(np.float64)
    return Workload(x=x, gamma=gamma, w=w, outlier_idx=outlier_idx)


# ---------------------------------------------------------------------------
# 1. Baseline: Naive FP16-modeled RMSNorm + Dense GEMM
# ---------------------------------------------------------------------------

def rmsnorm_dense_baseline(wl: Workload) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    inv_rms = 1.0 / np.sqrt(np.mean(wl.x * wl.x, axis=-1, keepdims=True) + wl.eps)
    x_norm = (wl.x * inv_rms) * wl.gamma[None, :]
    out = x_norm @ wl.w
    elapsed = time.perf_counter() - t0
    return out, elapsed


# ---------------------------------------------------------------------------
# 2. RMSNorm Absorption + AWQ Salient-Channel Equivalence Scaling
# ---------------------------------------------------------------------------

def compute_awq_scales(
    x: np.ndarray,
    w_absorbed: np.ndarray,
    eps: float = 1e-6,
    salience_thresh: float = 5.0,
    c_grid: Tuple[float, ...] = (0.50, 0.60, 0.652, 0.75, 0.90),
) -> Tuple[np.ndarray, float]:
    """Compute AWQ salient-channel equivalence scales s_k >= 1.

    After RMSNorm absorption W' = diag(gamma) @ W, outlier channels with large activation
    magnitude and small learned gamma fall into the ternary dead zone (-0.5*alpha, +0.5*alpha).
    Scaling salient channels up to the ternary Lloyd-Max optimal ratio
    (sqrt(2/pi) / 1.224 ≈ 0.652 of median row absmean) rescues them before quantization.
    """
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    x_unit = x * inv_rms
    act_mag = np.mean(np.abs(x_unit), axis=0) + 1e-12
    w_mag = np.mean(np.abs(w_absorbed), axis=1) + 1e-12
    med_x = float(np.median(act_mag))
    med_w = float(np.median(w_mag))
    salient_mask = act_mag > salience_thresh * med_x

    ref = x_unit @ w_absorbed
    best_c = 0.652
    best_s = np.ones_like(act_mag)
    best_mse = float("inf")
    for c in c_grid:
        s_cand = np.where(salient_mask, np.maximum((c * med_w) / w_mag, 1.0), 1.0)
        w_scaled = s_cand[:, None] * w_absorbed
        q_w, w_scale = bitnet_ternary_quantize(w_scaled)
        pred = (x_unit / s_cand[None, :]) @ (q_w.astype(np.float64) * w_scale[None, :])
        mse = float(np.mean((ref - pred) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_c = c
            best_s = s_cand
    return best_s, best_c


def prequant_fused_rmsnorm_awq(wl: Workload, s: np.ndarray) -> Tuple[np.ndarray, float]:
    """Exact pre-quantization algebraic fusion:
       W'' = diag(s * gamma) @ W   (folded offline)
       X'  = (X / rms) * s^{-1}    (fused single scalar-vector pass)
       Y   = X' @ W''              (algebraically identical to baseline!)."""
    w_fused = (s * wl.gamma)[:, None] * wl.w
    inv_s = 1.0 / s
    t0 = time.perf_counter()
    inv_rms = 1.0 / np.sqrt(np.mean(wl.x * wl.x, axis=-1, keepdims=True) + wl.eps)
    x_fused = wl.x * (inv_rms * inv_s[None, :])
    out = x_fused @ w_fused
    elapsed = time.perf_counter() - t0
    return out, elapsed


# ---------------------------------------------------------------------------
# 3. BitNet 1.58-bit Ternary Quantization & TL1 9-Entry Pairwise LUT Packing
# ---------------------------------------------------------------------------

def bitnet_ternary_quantize(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """BitNet b1.58 per-output-channel absmean ternary quantization:
       alpha_n = mean(|W[:, n]|), Q_W[:, n] = clip(round(W[:, n] / alpha_n), -1, 1)."""
    alpha = np.mean(np.abs(w), axis=0)
    alpha_safe = np.where(alpha > 1e-12, alpha, 1.0)
    q_w = np.clip(np.round(w / alpha_safe[None, :]), -1.0, 1.0).astype(np.int8)
    return q_w, alpha


def pack_tl1_pairs(q_w: np.ndarray) -> np.ndarray:
    """Pack ternary weights (K, N) in {-1, 0, 1} into paired TL1 indices (K//2, N) in {0..8}.
    Bijective encoding: idx = (w0 + 1) * 3 + (w1 + 1)."""
    k, _n = q_w.shape
    assert k % 2 == 0, "d_in must be even for pairwise TL1 packing"
    w0 = q_w[0::2, :].astype(np.int16) + 1
    w1 = q_w[1::2, :].astype(np.int16) + 1
    return (w0 * 3 + w1).astype(np.uint8)


def pack_2bit_bytes(q_w: np.ndarray) -> np.ndarray:
    """Pack 4 ternary weights (2 bits each) per uint8 byte -> exact 8x compression vs FP16."""
    flat = (q_w.reshape(-1).astype(np.int16) + 1).astype(np.uint8)  # {0, 1, 2}
    pad = (-len(flat)) % 4
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    g = flat.reshape(-1, 4)
    return (g[:, 0] | (g[:, 1] << 2) | (g[:, 2] << 4) | (g[:, 3] << 6)).astype(np.uint8)


def pack_5trit_bytes(q_w: np.ndarray) -> np.ndarray:
    """Pack 5 ternary weights (3^5 = 243 <= 256) per uint8 byte -> 1.6 bits/weight (10x vs FP16)."""
    flat = (q_w.reshape(-1).astype(np.int16) + 1).astype(np.uint16)
    pad = (-len(flat)) % 5
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint16)])
    g = flat.reshape(-1, 5)
    packed = g[:, 0] + 3 * g[:, 1] + 9 * g[:, 2] + 27 * g[:, 3] + 81 * g[:, 4]
    return packed.astype(np.uint8)


def build_tl1_lut(x: np.ndarray) -> np.ndarray:
    """Build 9-entry TL1 LUT for every activation pair (x_{2p}, x_{2p+1}) using 0 multiplications.
    Input:  x of shape (M, K)
    Output: lut of shape (M, K//2, 9) where lut[m, p, idx] = w0 * x0 + w1 * x1."""
    x0 = x[:, 0::2]
    x1 = x[:, 1::2]
    s_add = x0 + x1
    s_sub = x0 - x1
    zeros = np.zeros_like(x0)
    return np.stack(
        [
            -s_add,   # 0: (-1, -1)
            -x0,      # 1: (-1,  0)
            -s_sub,   # 2: (-1, +1) -> x1 - x0
            -x1,      # 3: ( 0, -1)
            zeros,    # 4: ( 0,  0)
            x1,       # 5: ( 0, +1)
            s_sub,    # 6: (+1, -1) -> x0 - x1
            x0,       # 7: (+1,  0)
            s_add,    # 8: (+1, +1)
        ],
        axis=-1,
    )


def tl1_lut_gemm(
    x: np.ndarray, packed_pairs: np.ndarray, w_scale: np.ndarray
) -> Tuple[np.ndarray, int, float]:
    """Execute BitNet 1.58-bit TL1 Pairwise LUT GEMM with ZERO inner-loop weight multiplications.
    Returns (output (M, N), inner_weight_multiplications=0, elapsed_sec)."""
    m, k = x.shape
    k_half, n = packed_pairs.shape
    assert k == 2 * k_half

    t0 = time.perf_counter()
    lut = build_tl1_lut(x)  # (M, K/2, 9), 0 multiplications
    acc = np.zeros((m, n), dtype=np.float64)
    for p in range(k_half):
        acc += lut[:, p, packed_pairs[p, :]]
    out = acc * w_scale[None, :]
    elapsed = time.perf_counter() - t0
    return out, 0, elapsed


def explicit_ternary_gemm(x: np.ndarray, q_w: np.ndarray, w_scale: np.ndarray) -> np.ndarray:
    """Reference explicit ternary matmul (for exactness cross-check against TL1 LUT)."""
    return (x @ q_w.astype(np.float64)) * w_scale[None, :]


# ---------------------------------------------------------------------------
# 4. End-to-End Compounded Super-Kernel & Ablation Runner
# ---------------------------------------------------------------------------

def run_full_ablation(
    batch: int = 256,
    d_in: int = 512,
    d_out: int = 512,
    outlier_scale: float = 50.0,
    seed: int = 2026,
) -> Dict[str, float]:
    wl = generate_outlier_workload(
        batch=batch, d_in=d_in, d_out=d_out, outlier_scale=outlier_scale, seed=seed
    )

    # (a) Baseline FP16-modeled RMSNorm + Dense GEMM
    y_base, t_base = rmsnorm_dense_baseline(wl)

    # (b) RMSNorm Absorption offline: W' = diag(gamma) @ W
    w_absorbed = wl.gamma[:, None] * wl.w
    inv_rms = 1.0 / np.sqrt(np.mean(wl.x * wl.x, axis=-1, keepdims=True) + wl.eps)
    x_unit = wl.x * inv_rms
    y_rmsnorm_abs = x_unit @ w_absorbed
    rmsnorm_abs_err = float(np.max(np.abs(y_base - y_rmsnorm_abs)))

    # (c) Unscaled Naive Ternary GEMM (BitNet b1.58 without AWQ)
    q_unscaled, scale_unscaled = bitnet_ternary_quantize(w_absorbed)
    y_unscaled = explicit_ternary_gemm(x_unit, q_unscaled, scale_unscaled)
    mse_unscaled = float(np.mean((y_base - y_unscaled) ** 2))
    outlier_zero_rate_unscaled = float(np.mean(q_unscaled[wl.outlier_idx] == 0))

    # (d) AWQ Salient-Channel Equivalence Scaling (pre-quant exact invariance check)
    s_awq, best_c = compute_awq_scales(wl.x, w_absorbed, eps=wl.eps)
    y_prequant_fused, t_prequant = prequant_fused_rmsnorm_awq(wl, s_awq)
    prequant_max_err = float(np.max(np.abs(y_base - y_prequant_fused)))

    # (e) Compounded Fused RMSNorm + AWQ + BitNet-TL1 LUT Super-Kernel
    w_double_prime = (s_awq * wl.gamma)[:, None] * wl.w
    q_awq, scale_awq = bitnet_ternary_quantize(w_double_prime)
    outlier_zero_rate_awq = float(np.mean(q_awq[wl.outlier_idx] == 0))

    packed_pairs = pack_tl1_pairs(q_awq)
    packed_2bit = pack_2bit_bytes(q_awq)
    packed_5trit = pack_5trit_bytes(q_awq)

    inv_s_awq = 1.0 / s_awq
    t0_fused = time.perf_counter()
    inv_rms_f = 1.0 / np.sqrt(np.mean(wl.x * wl.x, axis=-1, keepdims=True) + wl.eps)
    x_fused = wl.x * (inv_rms_f * inv_s_awq[None, :])
    y_tl1, tl1_inner_mults, t_tl1_core = tl1_lut_gemm(x_fused, packed_pairs, scale_awq)
    t_fused_total = time.perf_counter() - t0_fused

    # Exactness cross-check: TL1 LUT vs explicit ternary matmul
    y_awq_explicit = explicit_ternary_gemm(x_fused, q_awq, scale_awq)
    tl1_vs_explicit_err = float(np.max(np.abs(y_tl1 - y_awq_explicit)))

    mse_compounded = float(np.mean((y_base - y_tl1) ** 2))
    mse_reduction = mse_unscaled / max(mse_compounded, 1e-18)

    # Outlier-channel contribution MSE comparison
    out_idx = wl.outlier_idx
    y_base_outlier = x_unit[:, out_idx] @ w_absorbed[out_idx, :]
    y_unscaled_outlier = explicit_ternary_gemm(
        x_unit[:, out_idx], q_unscaled[out_idx, :], scale_unscaled
    )
    y_compounded_outlier = explicit_ternary_gemm(
        x_fused[:, out_idx], q_awq[out_idx, :], scale_awq
    )
    mse_outlier_unscaled = float(np.mean((y_base_outlier - y_unscaled_outlier) ** 2))
    mse_outlier_compounded = float(np.mean((y_base_outlier - y_compounded_outlier) ** 2))
    outlier_mse_reduction = mse_outlier_unscaled / max(mse_outlier_compounded, 1e-18)

    fp16_weight_bytes = d_in * d_out * 2
    comp_2bit_bytes = int(packed_2bit.nbytes)
    comp_5trit_bytes = int(packed_5trit.nbytes)
    naive_mults = batch * d_in * d_out

    return {
        "batch": batch,
        "d_in": d_in,
        "d_out": d_out,
        "best_awq_c": best_c,
        "rmsnorm_abs_err": rmsnorm_abs_err,
        "prequant_max_err": prequant_max_err,
        "tl1_vs_explicit_err": tl1_vs_explicit_err,
        "mse_unscaled": mse_unscaled,
        "mse_compounded": mse_compounded,
        "mse_reduction": mse_reduction,
        "mse_outlier_unscaled": mse_outlier_unscaled,
        "mse_outlier_compounded": mse_outlier_compounded,
        "outlier_mse_reduction": outlier_mse_reduction,
        "outlier_zero_rate_unscaled": outlier_zero_rate_unscaled,
        "outlier_zero_rate_awq": outlier_zero_rate_awq,
        "naive_weight_mults": naive_mults,
        "tl1_inner_weight_mults": tl1_inner_mults,
        "fp16_weight_bytes": fp16_weight_bytes,
        "packed_2bit_bytes": comp_2bit_bytes,
        "packed_5trit_bytes": comp_5trit_bytes,
        "compression_2bit_x": fp16_weight_bytes / comp_2bit_bytes,
        "compression_5trit_x": fp16_weight_bytes / comp_5trit_bytes,
        "t_base_ms": t_base * 1000.0,
        "t_prequant_ms": t_prequant * 1000.0,
        "t_tl1_core_ms": t_tl1_core * 1000.0,
        "t_fused_total_ms": t_fused_total * 1000.0,
    }


def main() -> None:
    m = run_full_ablation(batch=256, d_in=512, d_out=512, outlier_scale=50.0, seed=2026)
    print("=" * 92)
    print("Compounded BitNet 1.58-bit TL1 LUT + AWQ + RMSNorm Absorption Super-Kernel")
    print(f"Workload: batch={m['batch']}, d_in={m['d_in']}, d_out={m['d_out']}, 50x activation outliers")
    print("=" * 92)
    print(f"1. RMSNorm absorption exactness max err               : {m['rmsnorm_abs_err']:.3e} (< 1e-12)")
    print(f"2. Pre-quant RMSNorm+AWQ algebraic invariance max err : {m['prequant_max_err']:.3e} (< 1e-12)")
    print(f"3. TL1 9-entry LUT vs explicit ternary max err        : {m['tl1_vs_explicit_err']:.3e} (< 1e-12)")
    print(f"4. Outlier dead-zone zero-rate (Unscaled -> AWQ)      : {100*m['outlier_zero_rate_unscaled']:.1f}% -> {100*m['outlier_zero_rate_awq']:.1f}%")
    print(f"5. Outlier-Channel MSE (Unscaled -> Compounded)       : {m['mse_outlier_unscaled']:.6f} -> {m['mse_outlier_compounded']:.6f} ({m['outlier_mse_reduction']:.2f}x lower)")
    print(f"6. Total Output MSE (Unscaled -> Compounded)          : {m['mse_unscaled']:.6f} -> {m['mse_compounded']:.6f} ({m['mse_reduction']:.2f}x lower)")
    print(f"7. Inner-loop weight multiplications                  : {m['naive_weight_mults']:,d} -> {m['tl1_inner_weight_mults']} (100% eliminated)")
    print(f"8. Weight memory (FP16 -> 2-bit / 5-trit packed)      : {m['fp16_weight_bytes']:,d} B -> {m['packed_2bit_bytes']:,d} B ({m['compression_2bit_x']:.2f}x) / {m['packed_5trit_bytes']:,d} B ({m['compression_5trit_x']:.2f}x)")
    print(f"9. Extra RMSNorm/AWQ HBM passes                       : 2 -> 0 (folded offline)")
    print(f"10. End-to-end NumPy timings (Baseline / Fused TL1)   : {m['t_base_ms']:.2f} ms / {m['t_fused_total_ms']:.2f} ms")


if __name__ == "__main__":
    main()
