"""Microscaling (MX / NVFP4) and FP8 (per-tensor, per-channel, tile-128) quantizers.

Includes:
  - FP8 E4M3 & E5M2: per-tensor, per-channel (row-wise), tile-wise (128x128 & 1x128 DeepSeek-V3)
  - OCP MXFP4 (E2M1+E8M0), MXFP6 (E3M2/E2M3+E8M0), MXFP8 (E4M3/E5M2+E8M0) at any block size B
  - Blackwell NVFP4 (E2M1 + FP8-E4M3 block scale at B=16 + FP32 global scale), plus
    generalized FP8-E4M3 block-scaled quantizer for controlled block-size & scale-format ablations
  - Exact orthogonal Rademacher Fast Walsh-Hadamard Transform (FWHT) pre-rotation
  - Optimal MSE outlier clipping (golden-section search over clip ratio alpha in (0, 1])
  - Exact effective-bits/element metadata accounting, SQNR, GEMM Frobenius error, and
    underflow/overflow rate diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from formats import (
    FP4_E2M1,
    FP6_E2M3,
    FP6_E3M2,
    FP8_E4M3,
    FP8_E5M2,
    FloatFormatSpec,
    decode_e8m0,
    decode_float,
    encode_e8m0,
    encode_float,
)


@dataclass
class QuantResult:
    dequant: np.ndarray
    effective_bits: float
    underflow_rate: float
    overflow_rate: float
    scale_bits_per_elem: float


def _underflow_overflow(
    x: np.ndarray,
    x_hat: np.ndarray,
    scaled_abs: np.ndarray,
    max_normal: float,
) -> tuple[float, float]:
    nonzero = np.abs(x) > 0.0
    n_nz = int(np.sum(nonzero))
    if n_nz == 0:
        return 0.0, 0.0
    uf = float(np.sum(nonzero & (x_hat == 0.0)) / n_nz)
    ovf = float(np.sum(nonzero & (scaled_abs > max_normal)) / n_nz)
    return uf, ovf


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def sqnr_db(x: np.ndarray, x_hat: np.ndarray) -> float:
    sig_pow = float(np.sum(x.astype(np.float64) ** 2))
    err_pow = float(np.sum((x.astype(np.float64) - x_hat.astype(np.float64)) ** 2))
    if err_pow == 0.0:
        return float("inf")
    if sig_pow == 0.0:
        return 0.0
    return float(10.0 * np.log10(sig_pow / err_pow))


def rel_frobenius_error(ref: np.ndarray, approx: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref))
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(ref - approx) / denom)


def effective_bits_per_element(
    elem_bits: int,
    scale_bits: int,
    block_size: int,
    global_scale_bits: int = 0,
    num_elements: int = 1,
) -> float:
    """Exact effective bits/element including block and optional global scale metadata."""
    return float(elem_bits + (scale_bits / block_size) + (global_scale_bits / max(1, num_elements)))


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard Transform (Exact Orthogonal Rademacher-FWHT)
# ---------------------------------------------------------------------------


def _fwht_last_axis(x: np.ndarray) -> np.ndarray:
    """Normalized orthonormal Walsh-Hadamard transform along the last axis (power-of-2)."""
    n = x.shape[-1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT length must be a power of 2, got {n}")
    y = x.astype(np.float64, copy=True)
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :].copy()
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(*x.shape[:-1], n)
        h <<= 1
    y /= np.sqrt(float(n))
    return y


def make_rademacher_signs(block_size: int, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 1.0], size=(block_size,)).astype(np.float64)


def apply_rademacher_hadamard(x: np.ndarray, hadamard_size: int, signs: np.ndarray) -> np.ndarray:
    """Apply block-diagonal orthogonal Rademacher-FWHT (H_d @ diag(signs)) along last axis."""
    orig_shape = x.shape
    K = orig_shape[-1]
    if K % hadamard_size != 0:
        raise ValueError(f"Last dim {K} must be divisible by hadamard_size {hadamard_size}")
    blocks = x.reshape(*orig_shape[:-1], K // hadamard_size, hadamard_size)
    rotated = _fwht_last_axis(blocks * signs)
    return rotated.reshape(orig_shape)


def invert_rademacher_hadamard(y: np.ndarray, hadamard_size: int, signs: np.ndarray) -> np.ndarray:
    """Exact inverse of apply_rademacher_hadamard: diag(signs) @ H_d."""
    orig_shape = y.shape
    K = orig_shape[-1]
    blocks = y.reshape(*orig_shape[:-1], K // hadamard_size, hadamard_size)
    inv = _fwht_last_axis(blocks) * signs
    return inv.reshape(orig_shape)


# ---------------------------------------------------------------------------
# FP8 Quantizers (Per-Tensor, Per-Channel, Tile-Wise 128x128 & 1x128)
# ---------------------------------------------------------------------------


def quantize_fp8_tensor(
    x: np.ndarray,
    spec: FloatFormatSpec = FP8_E4M3,
    clip_alpha: float = 1.0,
) -> QuantResult:
    arr = np.asarray(x, dtype=np.float64)
    amax = float(np.max(np.abs(arr))) * clip_alpha
    scale = amax / spec.max_normal if amax > 0.0 else 1.0
    scaled = arr / scale
    codes = encode_float(scaled, spec, saturate=True)
    x_hat = decode_float(codes, spec) * scale
    uf, ovf = _underflow_overflow(arr, x_hat, np.abs(scaled), spec.max_normal)
    s_bits = 32.0 / max(1, arr.size)
    return QuantResult(
        dequant=x_hat,
        effective_bits=spec.total_bits + s_bits,
        underflow_rate=uf,
        overflow_rate=ovf,
        scale_bits_per_elem=s_bits,
    )


def quantize_fp8_channel(
    x: np.ndarray,
    spec: FloatFormatSpec = FP8_E4M3,
    clip_alpha: float = 1.0,
) -> QuantResult:
    """Row-wise (per-token / per-output-channel) FP32 scaling."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("quantize_fp8_channel expects a 2D array")
    amax = np.max(np.abs(arr), axis=1, keepdims=True) * clip_alpha
    scale = np.where(amax > 0.0, amax / spec.max_normal, 1.0)
    scaled = arr / scale
    codes = encode_float(scaled, spec, saturate=True)
    x_hat = decode_float(codes, spec) * scale
    uf, ovf = _underflow_overflow(arr, x_hat, np.abs(scaled), spec.max_normal)
    s_bits = 32.0 / arr.shape[1]
    return QuantResult(
        dequant=x_hat,
        effective_bits=spec.total_bits + s_bits,
        underflow_rate=uf,
        overflow_rate=ovf,
        scale_bits_per_elem=s_bits,
    )


def quantize_fp8_tile(
    x: np.ndarray,
    spec: FloatFormatSpec = FP8_E4M3,
    tile_shape: tuple[int, int] = (128, 128),
    clip_alpha: float = 1.0,
) -> QuantResult:
    """DeepSeek-V3 style tile-wise FP8 quantization (128x128 for weights, 1x128 for activations)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("quantize_fp8_tile expects a 2D array")
    M, K = arr.shape
    tm, tk = tile_shape
    if M % tm != 0 or K % tk != 0:
        raise ValueError(f"Shape {(M, K)} must be divisible by tile_shape {tile_shape}")

    tiled = arr.reshape(M // tm, tm, K // tk, tk)
    amax = np.max(np.abs(tiled), axis=(1, 3), keepdims=True) * clip_alpha
    scale = np.where(amax > 0.0, amax / spec.max_normal, 1.0)
    scaled = tiled / scale
    codes = encode_float(scaled, spec, saturate=True)
    x_hat = (decode_float(codes, spec) * scale).reshape(M, K)
    uf, ovf = _underflow_overflow(arr, x_hat, np.abs(scaled).reshape(M, K), spec.max_normal)
    s_bits = 32.0 / (tm * tk)
    return QuantResult(
        dequant=x_hat,
        effective_bits=spec.total_bits + s_bits,
        underflow_rate=uf,
        overflow_rate=ovf,
        scale_bits_per_elem=s_bits,
    )


# ---------------------------------------------------------------------------
# OCP Microscaling (MXFP4, MXFP6-E3M2, MXFP6-E2M3, MXFP8) with E8M0 Scale
# ---------------------------------------------------------------------------


def quantize_mx(
    x: np.ndarray,
    spec: FloatFormatSpec,
    block_size: int = 32,
    e8m0_mode: str = "ceil",
    clip_alpha: float = 1.0,
) -> QuantResult:
    """OCP Microscaling block quantizer with exact E8M0 shared power-of-two scales.

    Scale modes:
      - 'ceil':      E8M0 = ceil(log2(amax / max_normal))  -> zero clipping, max 2x bin waste
      - 'ocp_floor': OCP MX v1.0 spec: E8M0 = floor(log2(amax)) - floor(log2(max_normal))
                     (clips peaks in (max_normal * 2^X, 2^(floor(log2(max_normal))+1) * 2^X))
      - 'nearest':   E8M0 = round(log2(amax / max_normal))
    """
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    K = orig_shape[-1]
    if K % block_size != 0:
        raise ValueError(f"Last dim {K} must be divisible by block_size {block_size}")

    blocks = arr.reshape(-1, block_size)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True) * clip_alpha
    nz_block = amax > 0.0

    if e8m0_mode == "ocp_floor":
        # OCP MX Spec v1.0 Section 6.3: shared_exp = floor(log2(amax)) - floor(log2(max_normal))
        max_exp_elem = int(np.floor(np.log2(spec.max_normal)))
        ideal_scale = np.where(nz_block, amax / (2.0 ** max_exp_elem), 0.0)
        e8m0_codes = encode_e8m0(ideal_scale, mode="floor")
    else:
        ideal_scale = np.where(nz_block, amax / spec.max_normal, 0.0)
        e8m0_codes = encode_e8m0(ideal_scale, mode=e8m0_mode)

    scales = decode_e8m0(e8m0_codes)
    safe_scales = np.where(nz_block, scales, 1.0)
    scaled = np.where(nz_block, blocks / safe_scales, 0.0)
    codes = encode_float(scaled, spec, saturate=True)
    x_hat = np.where(nz_block, decode_float(codes, spec) * safe_scales, 0.0).reshape(orig_shape)

    uf, ovf = _underflow_overflow(arr, x_hat, np.abs(scaled).reshape(orig_shape), spec.max_normal)
    s_bits = 8.0 / block_size
    return QuantResult(
        dequant=x_hat,
        effective_bits=spec.total_bits + s_bits,
        underflow_rate=uf,
        overflow_rate=ovf,
        scale_bits_per_elem=s_bits,
    )


# ---------------------------------------------------------------------------
# Blackwell NVFP4 (E2M1 + FP8-E4M3 Block Scale + FP32 Global Scale)
# ---------------------------------------------------------------------------


def quantize_nvfp4(
    x: np.ndarray,
    block_size: int = 16,
    elem_spec: FloatFormatSpec = FP4_E2M1,
    clip_alpha: float = 1.0,
) -> QuantResult:
    """Blackwell NVFP4 two-level microscaling quantizer.

    Level 1 (per-tensor FP32 global scale):
        S_global = amax_tensor / (elem_spec.max_normal * FP8_E4M3.max_normal)
    Level 2 (per-block FP8-E4M3 local scale, B=16 by default):
        s_b = E4M3_RTNE( (amax_block * clip_alpha) / (elem_spec.max_normal * S_global) )
    Effective block scale = S_global * s_b.
    """
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    K = orig_shape[-1]
    if K % block_size != 0:
        raise ValueError(f"Last dim {K} must be divisible by block_size {block_size}")

    blocks = arr.reshape(-1, block_size)
    amax_tensor = float(np.max(np.abs(blocks))) * clip_alpha
    if amax_tensor == 0.0:
        s_bits = 8.0 / block_size + 32.0 / max(1, arr.size)
        return QuantResult(
            dequant=np.zeros_like(arr),
            effective_bits=elem_spec.total_bits + s_bits,
            underflow_rate=0.0,
            overflow_rate=0.0,
            scale_bits_per_elem=s_bits,
        )

    s_global = amax_tensor / (elem_spec.max_normal * FP8_E4M3.max_normal)
    amax_block = np.max(np.abs(blocks), axis=1, keepdims=True) * clip_alpha
    nz_block = amax_block > 0.0

    # Local block scale encoded in FP8 E4M3 (non-power-of-two, 3-bit mantissa -> <= 6.25% step)
    s_local_ideal = np.where(nz_block, amax_block / (elem_spec.max_normal * s_global), 0.0)
    s_local_codes = encode_float(s_local_ideal, FP8_E4M3, saturate=True)
    s_local_hat = decode_float(s_local_codes, FP8_E4M3)

    # Guard against tiny non-zero blocks underflowing E4M3 scale to 0
    s_eff = s_global * s_local_hat
    valid_scale = nz_block & (s_eff > 0.0)
    safe_s_eff = np.where(valid_scale, s_eff, 1.0)
    scaled = np.where(valid_scale, blocks / safe_s_eff, 0.0)

    codes = encode_float(scaled, elem_spec, saturate=True)
    x_hat = np.where(valid_scale, decode_float(codes, elem_spec) * safe_s_eff, 0.0).reshape(orig_shape)

    uf, ovf = _underflow_overflow(arr, x_hat, np.abs(scaled).reshape(orig_shape), elem_spec.max_normal)
    s_bits = 8.0 / block_size + 32.0 / max(1, arr.size)
    return QuantResult(
        dequant=x_hat,
        effective_bits=elem_spec.total_bits + s_bits,
        underflow_rate=uf,
        overflow_rate=ovf,
        scale_bits_per_elem=s_bits,
    )


# ---------------------------------------------------------------------------
# Optimal MSE Outlier Clipping & Hadamard Pre-Rotation Wrappers
# ---------------------------------------------------------------------------


def find_optimal_clip_alpha(
    x: np.ndarray,
    quant_fn,
    alpha_min: float = 0.20,
    alpha_max: float = 1.00,
    grid_points: int = 17,
    refine_iters: int = 8,
) -> tuple[float, QuantResult]:
    """Coarse-to-fine search for MSE-optimal global clipping ratio alpha* in [alpha_min, alpha_max]."""
    alphas = np.linspace(alpha_min, alpha_max, grid_points)
    best_alpha = 1.0
    best_res = quant_fn(x, clip_alpha=1.0)
    best_mse = float(np.mean((x - best_res.dequant) ** 2))

    for a in alphas:
        res = quant_fn(x, clip_alpha=float(a))
        mse = float(np.mean((x - res.dequant) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(a)
            best_res = res

    # Local golden-section refinement around best_alpha
    step = (alpha_max - alpha_min) / max(1, grid_points - 1)
    lo = max(alpha_min, best_alpha - step)
    hi = min(alpha_max, best_alpha + step)
    phi = (np.sqrt(5.0) - 1.0) / 2.0

    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    res_c = quant_fn(x, clip_alpha=float(c))
    mse_c = float(np.mean((x - res_c.dequant) ** 2))
    res_d = quant_fn(x, clip_alpha=float(d))
    mse_d = float(np.mean((x - res_d.dequant) ** 2))

    for _ in range(refine_iters):
        if mse_c < mse_d:
            if mse_c < best_mse:
                best_mse, best_alpha, best_res = mse_c, float(c), res_c
            hi = d
            d, res_d, mse_d = c, res_c, mse_c
            c = hi - phi * (hi - lo)
            res_c = quant_fn(x, clip_alpha=float(c))
            mse_c = float(np.mean((x - res_c.dequant) ** 2))
        else:
            if mse_d < best_mse:
                best_mse, best_alpha, best_res = mse_d, float(d), res_d
            lo = c
            c, res_c, mse_c = d, res_d, mse_d
            d = lo + phi * (hi - lo)
            res_d = quant_fn(x, clip_alpha=float(d))
            mse_d = float(np.mean((x - res_d.dequant) ** 2))

    return best_alpha, best_res


def quantize_with_hadamard(
    x: np.ndarray,
    quant_fn,
    hadamard_size: int = 32,
    seed: int = 2026,
    clip_alpha: float = 1.0,
) -> QuantResult:
    """Apply Rademacher-FWHT, quantize in rotated space, and invert back to original basis."""
    signs = make_rademacher_signs(hadamard_size, seed=seed)
    x_rot = apply_rademacher_hadamard(x, hadamard_size, signs)
    res = quant_fn(x_rot, clip_alpha=clip_alpha)
    x_hat = invert_rademacher_hadamard(res.dequant, hadamard_size, signs)
    return QuantResult(
        dequant=x_hat,
        effective_bits=res.effective_bits,
        underflow_rate=res.underflow_rate,
        overflow_rate=res.overflow_rate,
        scale_bits_per_elem=res.scale_bits_per_elem,
    )


def quantized_gemm_rel_error(
    X: np.ndarray,
    W: np.ndarray,
    quant_x_fn,
    quant_w_fn,
    hadamard_size: int | None = None,
    seed: int = 2026,
) -> float:
    """Compute relative Frobenius error ||X W^T - Q(X) Q(W)^T||_F / ||X W^T||_F.

    When hadamard_size is set, applies matched orthogonal Rademacher-FWHT along the
    contraction dimension K to both X and W so (X R^T)(W R^T)^T = X (R^T R) W^T = X W^T.
    """
    ref = X @ W.T
    if hadamard_size is not None:
        signs = make_rademacher_signs(hadamard_size, seed=seed)
        X_in = apply_rademacher_hadamard(X, hadamard_size, signs)
        W_in = apply_rademacher_hadamard(W, hadamard_size, signs)
        X_hat = quant_x_fn(X_in).dequant
        W_hat = quant_w_fn(W_in).dequant
        approx = X_hat @ W_hat.T
    else:
        X_hat = quant_x_fn(X).dequant
        W_hat = quant_w_fn(W).dequant
        approx = X_hat @ W_hat.T
    return rel_frobenius_error(ref, approx)
