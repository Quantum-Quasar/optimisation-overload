"""NVFP4 E2M1 Microscaling (block=16, FP8 E4M3 scales) + Randomized Hadamard Backward Pass.

Implements:
- Exact FP64 reference backward pass (dW = X @ dY)
- NVFP4 E2M1 quantizer (grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}, signed) with RTN and unbiased SR
- FP8 E4M3 scale quantizer (3 mantissa bits, max 448.0) and UE8M0 power-of-2 scale quantizer
- Orthogonal Randomized Hadamard Transform (block=16, R = (1/4) H_16 diag(sigma))
- Novel Algorithm 1: NVFP4-RHT16-SR-Bwd (Block-16 RHT + FP8 E4M3 + Unbiased E2M1 SR)
- Novel Algorithm 2: DualScale-RHT-Adaptive-SR (Global FP32 + Local FP8 E4M3 + Unbiased SR)
- Dead End D1: Naive-NVFP4-RTN-Bwd (Round-to-Nearest NVFP4 without RHT or SR)
- Dead End D2: UE8M0-NoHadamard-SR-Bwd (MXFP4 block=32 power-of-2 scales, no Hadamard)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

E2M1_POS_GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN_SUBNORM = 2.0 ** -9  # 1/512


def hadamard_matrix(n: int) -> np.ndarray:
    """Return unnormalized Sylvester Hadamard matrix H_n with entries in {-1, +1}."""
    if n == 1:
        return np.array([[1.0]], dtype=np.float64)
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {n}")
    h = hadamard_matrix(n // 2)
    return np.block([[h, h], [h, -h]])


H16_ORTH = hadamard_matrix(16) / 4.0  # Exact orthonormal 16x16 Hadamard matrix


def quantize_fp8_e4m3_scale(scales: np.ndarray) -> np.ndarray:
    """Quantize positive scales to FP8 E4M3 (4 exp bits, 3 mantissa bits, bias 7, max 448)."""
    s = np.clip(np.asarray(scales, dtype=np.float64), 0.0, FP8_E4M3_MAX)
    out = np.zeros_like(s)
    normal = s >= (2.0 ** -6)
    if np.any(normal):
        sn = s[normal]
        exp = np.floor(np.log2(sn))
        mant = np.round((sn / (2.0 ** exp) - 1.0) * 8.0) / 8.0
        q = (1.0 + mant) * (2.0 ** exp)
        out[normal] = np.clip(q, 2.0 ** -6, FP8_E4M3_MAX)
    sub = (s > 0.0) & (~normal)
    if np.any(sub):
        out[sub] = np.round(s[sub] / FP8_E4M3_MIN_SUBNORM) * FP8_E4M3_MIN_SUBNORM
    return out


def quantize_ue8m0_scale(scales: np.ndarray) -> np.ndarray:
    """Quantize positive scales to MXFP4 UE8M0 power-of-2 ceiling scale."""
    s = np.asarray(scales, dtype=np.float64)
    out = np.zeros_like(s)
    pos = s > 0.0
    if np.any(pos):
        exp = np.ceil(np.log2(s[pos]))
        out[pos] = 2.0 ** np.clip(exp, -127.0, 127.0)
    return out


def quantize_e2m1_rtn(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest quantization onto signed NVFP4 E2M1 grid."""
    sign = np.sign(x)
    ax = np.clip(np.abs(x), 0.0, E2M1_MAX)
    idx = np.argmin(np.abs(ax[..., None] - E2M1_POS_GRID), axis=-1)
    return sign * E2M1_POS_GRID[idx]


def quantize_e2m1_sr(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Unbiased stochastic rounding onto signed NVFP4 E2M1 grid."""
    sign = np.sign(x)
    ax = np.clip(np.abs(x), 0.0, E2M1_MAX)
    hi_idx = np.searchsorted(E2M1_POS_GRID, ax, side="right")
    hi_idx = np.clip(hi_idx, 1, len(E2M1_POS_GRID) - 1)
    lo_idx = hi_idx - 1
    q_lo = E2M1_POS_GRID[lo_idx]
    q_hi = E2M1_POS_GRID[hi_idx]
    prob_hi = (ax - q_lo) / np.maximum(q_hi - q_lo, 1e-30)
    u = rng.random(size=ax.shape)
    q_mag = np.where(u < prob_hi, q_hi, q_lo)
    return sign * q_mag


def apply_rht16(mat: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Apply block-16 randomized Hadamard transform along the last axis: X @ diag(s) @ H16^T."""
    orig_shape = mat.shape
    k = orig_shape[-1]
    if k % 16 != 0:
        raise ValueError(f"Last dimension must be divisible by 16, got {k}")
    blocks = mat.reshape(-1, k // 16, 16)
    signed = blocks * signs[None, :, :]
    rotated = signed @ H16_ORTH.T
    return rotated.reshape(orig_shape)


def quantize_microscale_blocks(
    mat: np.ndarray,
    block_size: int,
    scale_fmt: str,
    rounding: str,
    rng: np.random.Generator,
    use_global_scale: bool = False,
) -> np.ndarray:
    """Quantize and dequantize matrix along last axis using microscaled E2M1."""
    orig_shape = mat.shape
    k = orig_shape[-1]
    if k % block_size != 0:
        raise ValueError(f"Last dim {k} not divisible by block_size {block_size}")
    blocks = mat.reshape(-1, k // block_size, block_size)

    if use_global_scale:
        global_amax = float(np.max(np.abs(blocks)))
        global_scale = max(global_amax / (E2M1_MAX * 64.0), 1e-30)
    else:
        global_scale = 1.0

    scaled_blocks = blocks / global_scale
    amax = np.max(np.abs(scaled_blocks), axis=-1, keepdims=True)
    raw_scales = amax / E2M1_MAX

    if scale_fmt == "fp8_e4m3":
        q_scales = quantize_fp8_e4m3_scale(raw_scales)
        if rounding == "sr":
            under = (q_scales < raw_scales) & (raw_scales <= FP8_E4M3_MAX)
            if np.any(under):
                q_scales = np.where(
                    under,
                    quantize_fp8_e4m3_scale(raw_scales * 1.125 + FP8_E4M3_MIN_SUBNORM),
                    q_scales,
                )
    elif scale_fmt == "ue8m0":
        q_scales = quantize_ue8m0_scale(raw_scales)
    else:
        raise ValueError(f"Unknown scale_fmt: {scale_fmt}")

    safe_scales = np.where(q_scales > 0.0, q_scales, 1.0)
    normed = np.where(q_scales > 0.0, scaled_blocks / safe_scales, 0.0)

    if rounding == "rtn":
        q_vals = quantize_e2m1_rtn(normed)
    elif rounding == "sr":
        q_vals = quantize_e2m1_sr(normed, rng)
    else:
        raise ValueError(f"Unknown rounding: {rounding}")

    deq = q_vals * q_scales * global_scale
    return deq.reshape(orig_shape)


def generate_outlier_workload(
    m: int = 32,
    k: int = 128,
    n: int = 32,
    outlier_sigma: float = 13.0,
    grad_scale: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic transformer backward workload X (m x k), dY (k x n).

    Activations X carry 1 heavy-tailed channel outlier per 16-element block
    (magnitude = outlier_sigma, e.g. 13.0 just above 6*2=12.0 to stress UE8M0
    power-of-2 rounding), while upstream gradients dY are dense Gaussian.
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((m, k)) * 0.5
    dy = rng.standard_normal((k, n)) * grad_scale
    for b in range(k // 16):
        lane = b * 16 + (b % 16)
        x[:, lane] = rng.choice([-1.0, 1.0], size=m) * outlier_sigma
    return x, dy


def bwd_matmul_method(
    x: np.ndarray,
    dy: np.ndarray,
    method: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute dW = X @ dY (contraction along k) under the specified quantization method."""
    k = x.shape[1]
    if method == "fp64_exact":
        return x @ dy
    if method == "nvfp4_rht16_sr":
        signs = rng.choice([-1.0, 1.0], size=(k // 16, 16))
        x_rot = apply_rht16(x, signs)
        dy_rot = apply_rht16(dy.T, signs)
        xq = quantize_microscale_blocks(x_rot, 16, "fp8_e4m3", "sr", rng, use_global_scale=False)
        dyq = quantize_microscale_blocks(dy_rot, 16, "fp8_e4m3", "sr", rng, use_global_scale=False)
        return xq @ dyq.T
    if method == "dualscale_rht16_sr":
        signs = rng.choice([-1.0, 1.0], size=(k // 16, 16))
        x_rot = apply_rht16(x, signs)
        dy_rot = apply_rht16(dy.T, signs)
        xq = quantize_microscale_blocks(x_rot, 16, "fp8_e4m3", "sr", rng, use_global_scale=True)
        dyq = quantize_microscale_blocks(dy_rot, 16, "fp8_e4m3", "sr", rng, use_global_scale=True)
        return xq @ dyq.T
    if method == "naive_nvfp4_rtn":
        xq = quantize_microscale_blocks(x, 16, "fp8_e4m3", "rtn", rng, use_global_scale=False)
        dyq = quantize_microscale_blocks(dy.T, 16, "fp8_e4m3", "rtn", rng, use_global_scale=False)
        return xq @ dyq.T
    if method == "ue8m0_no_rht_sr":
        xq = quantize_microscale_blocks(x, 32, "ue8m0", "sr", rng, use_global_scale=False)
        dyq = quantize_microscale_blocks(dy.T, 32, "ue8m0", "sr", rng, use_global_scale=False)
        return xq @ dyq.T
    raise ValueError(f"Unknown method: {method}")


@dataclass
class MethodStats:
    method: str
    rel_bias_norm: float
    single_step_mse: float
    accum_mse: float
    bits_per_elem: float


def evaluate_bwd_methods(
    m: int = 32,
    k: int = 128,
    n: int = 32,
    outlier_sigma: float = 13.0,
    grad_scale: float = 1.0,
    n_trials: int = 64,
    seed: int = 2026,
) -> Dict[str, MethodStats]:
    """Monte Carlo bias, single-step MSE, and T-microbatch accumulated gradient MSE."""
    x, dy = generate_outlier_workload(
        m=m, k=k, n=n, outlier_sigma=outlier_sigma, grad_scale=grad_scale, seed=seed
    )
    exact = x @ dy
    exact_norm = float(np.linalg.norm(exact))
    bits_map = {
        "nvfp4_rht16_sr": 4.5,
        "dualscale_rht16_sr": 4.5,
        "naive_nvfp4_rtn": 4.5,
        "ue8m0_no_rht_sr": 4.25,
    }
    results: Dict[str, MethodStats] = {}
    for method, bpe in bits_map.items():
        rng = np.random.default_rng(seed + 101)
        preds = np.stack([bwd_matmul_method(x, dy, method, rng) for _ in range(n_trials)], axis=0)
        mean_pred = np.mean(preds, axis=0)
        rel_bias = float(np.linalg.norm(mean_pred - exact) / max(exact_norm, 1e-30))
        single_mse = float(np.mean((preds - exact[None, :, :]) ** 2))
        accum_mse = float(np.mean((mean_pred - exact) ** 2))
        results[method] = MethodStats(
            method=method,
            rel_bias_norm=rel_bias,
            single_step_mse=single_mse,
            accum_mse=accum_mse,
            bits_per_elem=bpe,
        )
    return results


def effective_bits_per_elem(block_size: int, elem_bits: int, scale_bits: int) -> float:
    return (block_size * elem_bits + scale_bits) / float(block_size)
