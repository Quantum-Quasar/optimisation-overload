"""Deterministic NumPy simulator for Two-Level NVFP4 Dual-Scale Hadamard GEMM (`NVFP4-DualHadamard`).

Compares four formats on heavy-tailed LLM activation/weight GEMMs (`Y = X @ W^T`):
  1. `BF16`                (16.00 bits/elem baseline)
  2. `Naive-FP4`           (4.00 bits/elem, per-tensor FP4-E2M1)
  3. `MXFP4-E8M0`          (4.25 bits/elem, block-32 E2M1 + power-of-2 E8M0 scales, unrotated)
  4. `NVFP4-DualHadamard`  (4.50 bits/elem, block-16 E2M1 + E4M3 micro-scales + FP32 tensor
                            scale + randomized Hadamard block-16 outlier rotation)

Also benchmarks ablations for the graveyard:
  - `NVFP4-Unrotated`      (block-16 E4M3 dual-scale without Hadamard rotation)
  - `NVFP4-SingleScale`    (block-16 E4M3 without FP32 tensor-level rescaling -> overflow/underflow)
  - `MXFP4-ScaleRipple`    (power-of-2 E8M0 scale-phase sawtooth SNR loss vs E4M3)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

FP4_E2M1_MAX = 6.0
FP4_E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
FP8_E4M3_MAX = 448.0


def _build_e4m3_grid() -> np.ndarray:
    vals = []
    for e in range(16):
        for m in range(8):
            if e == 15 and m == 7:
                continue  # NaN in E4M3FN
            if e == 0:
                v = (m / 8.0) * (2.0 ** -6)
            else:
                v = (1.0 + m / 8.0) * (2.0 ** (e - 7))
            vals.append(v)
    return np.array(sorted(vals), dtype=np.float64)


FP8_E4M3_GRID = _build_e4m3_grid()


def _quantize_grid_rtne(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    sign = np.sign(arr)
    ax = np.minimum(np.abs(arr), grid[-1])
    hi = np.clip(np.searchsorted(grid, ax, side="left"), 1, len(grid) - 1)
    lo = hi - 1
    v_lo, v_hi = grid[lo], grid[hi]
    d_lo, d_hi = ax - v_lo, v_hi - ax
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
    chosen = np.where(choose_hi, v_hi, v_lo)
    out = sign * chosen
    return np.where(chosen == 0.0, 0.0, out)


def quantize_fp4_e2m1(x: np.ndarray) -> np.ndarray:
    return _quantize_grid_rtne(x, FP4_E2M1_LEVELS)


def quantize_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    return _quantize_grid_rtne(x, FP8_E4M3_GRID)


def quantize_e8m0_ceil(s: np.ndarray) -> np.ndarray:
    """OCP MXFP4 E8M0 power-of-2 scale (ceil to power of 2 in [2^-127, 2^127])."""
    arr = np.asarray(s, dtype=np.float64)
    pos = arr > 0.0
    out = np.zeros_like(arr)
    if np.any(pos):
        exp = np.ceil(np.log2(arr[pos]))
        exp = np.clip(exp, -127.0, 127.0)
        out[pos] = np.power(2.0, exp)
    return out


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    f32 = np.asarray(x, dtype=np.float32)
    bits = f32.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).astype(np.float64)


def hadamard_matrix(n: int) -> np.ndarray:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"n must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def rademacher_hadamard(n: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=n)
    return hadamard_matrix(n) * signs[:, None]


def apply_block_hadamard(x: np.ndarray, h_blk: np.ndarray) -> np.ndarray:
    """Apply orthogonal block-wise Hadamard rotation along last dimension."""
    b = h_blk.shape[0]
    orig = x.shape
    assert orig[-1] % b == 0
    return (x.reshape(-1, b) @ h_blk).reshape(orig)


def quantize_naive_fp4(x: np.ndarray) -> np.ndarray:
    amax = float(np.max(np.abs(x)))
    if amax == 0.0:
        return np.zeros_like(x)
    scale = amax / FP4_E2M1_MAX
    return quantize_fp4_e2m1(x / scale) * scale


def quantize_mxfp4_e8m0(x: np.ndarray, block_size: int = 32) -> np.ndarray:
    """OCP MXFP4: block-32 FP4-E2M1 with power-of-2 E8M0 shared exponent."""
    orig = x.shape
    blocks = x.reshape(-1, block_size)
    b_amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    raw_scale = b_amax / FP4_E2M1_MAX
    q_scale = quantize_e8m0_ceil(raw_scale)
    safe = np.where(q_scale > 0.0, q_scale, 1.0)
    q = quantize_fp4_e2m1(np.where(q_scale > 0.0, blocks / safe, 0.0))
    return (q * q_scale).reshape(orig)


def quantize_nvfp4_dual_scale(
    x: np.ndarray,
    block_size: int = 16,
    use_tensor_scale: bool = True,
) -> np.ndarray:
    """Blackwell NVFP4: block-16 FP4-E2M1 + E4M3 micro-scales + FP32 tensor-level scale."""
    orig = x.shape
    blocks = x.reshape(-1, block_size)
    b_amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    global_amax = float(np.max(b_amax))
    if global_amax == 0.0:
        return np.zeros_like(x)

    desired_local = b_amax / FP4_E2M1_MAX
    if use_tensor_scale:
        # Two-level scaling: FP32 tensor scale maps max block scale onto FP8_E4M3_MAX (448.0)
        s_tensor = (global_amax / FP4_E2M1_MAX) / FP8_E4M3_MAX
        norm_local = desired_local / s_tensor
        q_local = quantize_fp8_e4m3(norm_local)
        eff_scale = q_local * s_tensor
    else:
        # Graveyard ablation: single-level E4M3 scale without FP32 tensor scale
        eff_scale = quantize_fp8_e4m3(desired_local)

    safe = np.where(eff_scale > 0.0, eff_scale, 1.0)
    q = quantize_fp4_e2m1(np.where(eff_scale > 0.0, blocks / safe, 0.0))
    return (q * eff_scale).reshape(orig)


def snr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    sig_pow = float(np.sum(ref ** 2)) + 1e-30
    err_pow = float(np.sum((approx - ref) ** 2)) + 1e-30
    return 10.0 * math.log10(sig_pow / err_pow)


def rel_l2(ref: np.ndarray, approx: np.ndarray) -> float:
    return float(np.linalg.norm(approx - ref) / (np.linalg.norm(ref) + 1e-30))


def generate_llm_gemm_workload(
    m: int = 128,
    k: int = 512,
    n: int = 256,
    mode: str = "outlier_12sigma",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate heavy-tailed LLM activation X (m x k) and weight W (n x k) for Y = X @ W^T."""
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((n, k)).astype(np.float64) * (1.0 / math.sqrt(float(k)))

    if mode == "gaussian":
        X = rng.standard_normal((m, k)).astype(np.float64)
    elif mode == "student_t3":
        X = rng.standard_t(df=3.0, size=(m, k)).astype(np.float64) / math.sqrt(3.0)
    elif mode == "outlier_12sigma_cross":
        # Unaligned ±12sigma activation and weight outliers in shared block-16 groups
        # (classic cross-operand intra-block masking regime for FP4 GEMMs)
        X = rng.standard_normal((m, k)).astype(np.float64)
        x_cols = np.arange(0, k, 64)
        w_cols = np.arange(7, k, 64)
        X[:, x_cols] = rng.choice([-1.0, 1.0], size=(m, len(x_cols))) * 12.0
        W[:, w_cols] = rng.choice([-1.0, 1.0], size=(n, len(w_cols))) * (12.0 / math.sqrt(float(k)))
    elif mode == "outlier_20sigma_cross":
        # Extreme ±20sigma unaligned activation/weight spikes (attention-sink / outlier cliff)
        X = rng.standard_normal((m, k)).astype(np.float64)
        x_cols = np.arange(0, k, 64)
        w_cols = np.arange(7, k, 64)
        X[:, x_cols] = rng.choice([-1.0, 1.0], size=(m, len(x_cols))) * 20.0
        W[:, w_cols] = rng.choice([-1.0, 1.0], size=(n, len(w_cols))) * (20.0 / math.sqrt(float(k)))
    elif mode == "extreme_scale_6000":
        # Tests single-level E4M3 overflow cliff (> 448 * 6 = 2688)
        X = rng.standard_normal((m, k)).astype(np.float64) * 2000.0
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return X, W


def run_gemm_comparison(
    modes: List[str] | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark BF16, Naive-FP4, MXFP4-E8M0, NVFP4-Unrotated, and NVFP4-DualHadamard."""
    if modes is None:
        modes = ["gaussian", "student_t3", "outlier_12sigma_cross", "outlier_20sigma_cross"]

    H16 = rademacher_hadamard(16, seed=seed + 101)
    # Full-dimension K=512 Hadamard or block-16 Hadamard (Blackwell tensor core uses block-16/64)
    # Using block-64 Hadamard along K preserves exact inner product (X H)(W H)^T = X W^T
    # while spreading sparse channel outliers across 64 channels (8x max-norm reduction!).
    H64 = rademacher_hadamard(64, seed=seed + 202)

    gemm_rows: List[Dict[str, Any]] = []
    for idx, mode in enumerate(modes):
        X, W = generate_llm_gemm_workload(m=128, k=512, n=256, mode=mode, seed=seed + idx)
        Y_ref = X @ W.T

        # 1. BF16
        Y_bf16 = quantize_bf16(X) @ quantize_bf16(W).T
        # 2. Naive per-tensor FP4
        Y_naive = quantize_naive_fp4(X) @ quantize_naive_fp4(W).T
        # 3. MXFP4-E8M0 (block-32, power-of-2 scales)
        Y_mxfp4 = quantize_mxfp4_e8m0(X, block_size=32) @ quantize_mxfp4_e8m0(W, block_size=32).T
        # 4. NVFP4-Unrotated (block-16 E4M3 dual-scale, no Hadamard)
        Y_nv_unrot = quantize_nvfp4_dual_scale(X, block_size=16) @ quantize_nvfp4_dual_scale(W, block_size=16).T
        # 5. Novel NVFP4-DualHadamard (block-64 Rademacher Hadamard + block-16 E4M3 + FP32 tensor scale)
        X_rot = apply_block_hadamard(X, H64)
        W_rot = apply_block_hadamard(W, H64)
        Y_nv_dual = (
            quantize_nvfp4_dual_scale(X_rot, block_size=16)
            @ quantize_nvfp4_dual_scale(W_rot, block_size=16).T
        )

        # Measure outlier infinity-norm flattening ratio on X
        inf_before = float(np.max(np.abs(X)))
        inf_after = float(np.max(np.abs(X_rot)))

        gemm_rows.append(
            {
                "mode": mode,
                "inf_flatten_x": inf_before / max(inf_after, 1e-12),
                "bf16_snr": snr_db(Y_ref, Y_bf16),
                "naive_fp4_snr": snr_db(Y_ref, Y_naive),
                "naive_fp4_l2": rel_l2(Y_ref, Y_naive),
                "mxfp4_snr": snr_db(Y_ref, Y_mxfp4),
                "mxfp4_l2": rel_l2(Y_ref, Y_mxfp4),
                "nvfp4_unrot_snr": snr_db(Y_ref, Y_nv_unrot),
                "nvfp4_unrot_l2": rel_l2(Y_ref, Y_nv_unrot),
                "nvfp4_dual_snr": snr_db(Y_ref, Y_nv_dual),
                "nvfp4_dual_l2": rel_l2(Y_ref, Y_nv_dual),
            }
        )

    # Scale-phase ripple test (E8M0 power-of-2 sawtooth vs E4M3 fractional micro-scales)
    rng = np.random.default_rng(seed + 500)
    base_vec = rng.standard_normal((256, 512))
    # Normalize each block-32 amax to 6.0 * (1.0 + eps) = just past a power of 2!
    # E8M0 must ceil 1.05 -> 2.0 (wasting 47.5% of dynamic range!), while E4M3 represents 1.125!
    phases = [1.0, 1.05, 1.25, 1.50, 1.95]
    ripple_rows: List[Dict[str, float]] = []
    for mult in phases:
        b32 = base_vec.reshape(-1, 32)
        b32_norm = b32 / (np.max(np.abs(b32), axis=-1, keepdims=True) + 1e-12) * (FP4_E2M1_MAX * mult)
        X_ph = b32_norm.reshape(base_vec.shape)
        q_mx = quantize_mxfp4_e8m0(X_ph, block_size=32)
        q_nv = quantize_nvfp4_dual_scale(X_ph, block_size=16)
        ripple_rows.append(
            {
                "phase_mult": mult,
                "mxfp4_snr": snr_db(X_ph, q_mx),
                "nvfp4_snr": snr_db(X_ph, q_nv),
                "nv_advantage_db": snr_db(X_ph, q_nv) - snr_db(X_ph, q_mx),
            }
        )

    # Single-scale E4M3 overflow test (Graveyard 3: omitting FP32 tensor scale at large magnitude)
    X_big, W_big = generate_llm_gemm_workload(m=64, k=512, n=128, mode="extreme_scale_6000", seed=seed + 700)
    Y_big_ref = X_big @ W_big.T
    Y_single = quantize_nvfp4_dual_scale(X_big, block_size=16, use_tensor_scale=False) @ quantize_nvfp4_dual_scale(W_big, block_size=16, use_tensor_scale=False).T
    Y_dual = quantize_nvfp4_dual_scale(apply_block_hadamard(X_big, H64), block_size=16, use_tensor_scale=True) @ quantize_nvfp4_dual_scale(apply_block_hadamard(W_big, H64), block_size=16, use_tensor_scale=True).T

    # Check H16 orthogonality for reporting
    h16_ortho_err = float(np.max(np.abs(H16.T @ H16 - np.eye(16))))
    h64_ortho_err = float(np.max(np.abs(H64.T @ H64 - np.eye(64))))

    return {
        "gemm_rows": gemm_rows,
        "ripple_rows": ripple_rows,
        "single_scale_overflow": {
            "single_snr": snr_db(Y_big_ref, Y_single),
            "single_l2": rel_l2(Y_big_ref, Y_single),
            "dual_snr": snr_db(Y_big_ref, Y_dual),
            "dual_l2": rel_l2(Y_big_ref, Y_dual),
        },
        "h16_ortho_err": h16_ortho_err,
        "h64_ortho_err": h64_ortho_err,
    }


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    res = run_gemm_comparison(seed=42)
    print("=== 1. Heavy-Tailed LLM GEMM Comparison (Y = X @ W^T, 128x512 @ 512x256) ===")
    for r in res["gemm_rows"]:
        print(
            f"{r['mode']:16s} | flatten={r['inf_flatten_x']:.2f}x | "
            f"Naive-FP4={r['naive_fp4_snr']:5.2f} dB (l2={r['naive_fp4_l2']:.4f}) | "
            f"MXFP4-E8M0={r['mxfp4_snr']:5.2f} dB (l2={r['mxfp4_l2']:.4f}) | "
            f"NVFP4-Unrot={r['nvfp4_unrot_snr']:5.2f} dB | "
            f"NVFP4-DualHadamard={r['nvfp4_dual_snr']:5.2f} dB (l2={r['nvfp4_dual_l2']:.4f}) | "
            f"BF16={r['bf16_snr']:5.2f} dB"
        )

    print("\n=== 2. Scale-Phase Ripple Test (E8M0 Power-of-2 Sawtooth vs E4M3 Micro-Scale) ===")
    for r in res["ripple_rows"]:
        print(
            f"phase={r['phase_mult']:.2f}x | MXFP4-E8M0={r['mxfp4_snr']:5.2f} dB | "
            f"NVFP4-E4M3={r['nvfp4_snr']:5.2f} dB | advantage={r['nv_advantage_db']:+5.2f} dB"
        )

    ss = res["single_scale_overflow"]
    print(
        f"\n=== 3. Single-Level E4M3 Overflow vs Two-Level FP32+E4M3 (X_std=2000) ===\n"
        f"Single-Scale E4M3: SNR={ss['single_snr']:.2f} dB (l2={ss['single_l2']:.4f}) | "
        f"Dual-Scale NVFP4: SNR={ss['dual_snr']:.2f} dB (l2={ss['dual_l2']:.4f})"
    )
    print(f"\nTotal runtime: {time.perf_counter() - t0:.2f}s")
