"""Deterministic quantizers, orthonormal block Walsh-Hadamard transforms, and LLM distributions."""

from __future__ import annotations

import numpy as np


def _hadamard_matrix(n: int) -> np.ndarray:
    """Construct exact orthonormal Walsh-Hadamard matrix H_n / sqrt(n) of size n x n (n = 2^k)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Block size must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(n))


_H_CACHE: dict[int, np.ndarray] = {}


def get_hadamard_matrix(block_size: int = 64) -> np.ndarray:
    if block_size not in _H_CACHE:
        _H_CACHE[block_size] = _hadamard_matrix(block_size)
    return _H_CACHE[block_size]


def rademacher_signs(block_size: int = 64, seed: int = 42) -> np.ndarray:
    """Deterministic Rademacher diagonal D in {-1, +1}^B."""
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=block_size)


def block_fwht_rotate(x: np.ndarray, block_size: int = 64, seed: int = 42) -> np.ndarray:
    """Apply orthonormal randomized block Walsh-Hadamard transform y = (H_B D) x."""
    orig_shape = x.shape
    flat = np.asarray(x, dtype=np.float64).reshape(-1)
    n = flat.size
    pad = (-n) % block_size
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float64)])
    blocks = flat.reshape(-1, block_size)
    h = get_hadamard_matrix(block_size)
    d = rademacher_signs(block_size, seed=seed)
    rotated = (blocks * d) @ h.T
    out = rotated.reshape(-1)
    if pad:
        out = out[:n]
    return out.reshape(orig_shape)


def block_fwht_inverse(y: np.ndarray, block_size: int = 64, seed: int = 42) -> np.ndarray:
    """Apply exact inverse orthonormal randomized block WHT x = D H_B^T y."""
    orig_shape = y.shape
    flat = np.asarray(y, dtype=np.float64).reshape(-1)
    n = flat.size
    pad = (-n) % block_size
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float64)])
    blocks = flat.reshape(-1, block_size)
    h = get_hadamard_matrix(block_size)
    d = rademacher_signs(block_size, seed=seed)
    inv = (blocks @ h) * d
    out = inv.reshape(-1)
    if pad:
        out = out[:n]
    return out.reshape(orig_shape)


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    """Simulate IEEE BF16 (1 sign, 8 exponent, 7 mantissa bits) round-to-nearest-even."""
    arr32 = np.asarray(x, dtype=np.float32)
    bits = arr32.view(np.uint32)
    lsb = (bits >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (bits + rounding_bias) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).astype(np.float64)


def quantize_int4_groupwise(
    x: np.ndarray, group_size: int = 64
) -> tuple[np.ndarray, float]:
    """Symmetric groupwise INT4 quantization (levels {-7..+7}, FP16 scale per group).

    Returns (dequantized_fp64, effective_bits_per_element).
    """
    orig_shape = x.shape
    flat = np.asarray(x, dtype=np.float64).reshape(-1)
    n = flat.size
    pad = (-n) % group_size
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float64)])
    groups = flat.reshape(-1, group_size)
    amax = np.max(np.abs(groups), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 7.0, 1.0)
    q = np.clip(np.round(groups / scale), -7.0, 7.0)
    deq = (q * scale).reshape(-1)
    if pad:
        deq = deq[:n]
    eff_bits = 4.0 + 16.0 / float(group_size)
    return deq.reshape(orig_shape), eff_bits


def _quantize_fp8_blockwise(
    x: np.ndarray,
    exp_bits: int,
    mant_bits: int,
    max_val: float,
    block_size: int = 64,
) -> tuple[np.ndarray, float]:
    """Simulate blockwise scaled FP8 (E4M3 or E5M2) quantization."""
    orig_shape = x.shape
    flat = np.asarray(x, dtype=np.float64).reshape(-1)
    n = flat.size
    pad = (-n) % block_size
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float64)])
    blocks = flat.reshape(-1, block_size)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax / max_val, 1.0)
    scaled = np.clip(blocks / scale, -max_val, max_val)

    bias = (1 << (exp_bits - 1)) - 1
    min_normal_exp = 1 - bias
    min_subnormal = 2.0 ** (min_normal_exp - mant_bits)

    sign = np.sign(scaled)
    mag = np.abs(scaled)

    with np.errstate(divide="ignore"):
        exp = np.floor(np.log2(np.maximum(mag, 1e-300)))
    is_normal = mag >= (2.0 ** min_normal_exp)

    step_norm = np.power(2.0, np.clip(exp, min_normal_exp, bias) - mant_bits)
    q_norm = np.round(mag / step_norm) * step_norm
    q_sub = np.round(mag / min_subnormal) * min_subnormal

    q_mag = np.where(is_normal, q_norm, q_sub)
    q_mag = np.minimum(q_mag, max_val)
    deq = (sign * q_mag * scale).reshape(-1)
    if pad:
        deq = deq[:n]
    eff_bits = 8.0 + 16.0 / float(block_size)
    return deq.reshape(orig_shape), eff_bits


def quantize_fp8_e4m3(x: np.ndarray, block_size: int = 64) -> tuple[np.ndarray, float]:
    """Blockwise FP8-E4M3 (4-bit exp, 3-bit mantissa, max 448.0)."""
    return _quantize_fp8_blockwise(x, exp_bits=4, mant_bits=3, max_val=448.0, block_size=block_size)


def quantize_fp8_e5m2(x: np.ndarray, block_size: int = 64) -> tuple[np.ndarray, float]:
    """Blockwise FP8-E5M2 (5-bit exp, 2-bit mantissa, max 57344.0)."""
    return _quantize_fp8_blockwise(x, exp_bits=5, mant_bits=2, max_val=57344.0, block_size=block_size)


def quantize_fp8_e4m3_tensor(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-tensor FP8-E4M3 quantization (single global absmax scale, vulnerable to outliers)."""
    flat = np.asarray(x, dtype=np.float64)
    return _quantize_fp8_blockwise(flat, exp_bits=4, mant_bits=3, max_val=448.0, block_size=max(1, flat.size))


def quantize_outlier_split(
    x: np.ndarray,
    outlier_frac: float = 0.01,
    base_fmt: str = "fp8_e5m2",
    block_size: int = 64,
) -> tuple[np.ndarray, float]:
    """Dynamic outlier-channel separation: top-`outlier_frac` channels in BF16, rest in FP8/INT4."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr2d = arr.reshape(1, -1)
    else:
        arr2d = arr.reshape(-1, arr.shape[-1])

    d = arr2d.shape[1]
    k = max(1, int(round(d * outlier_frac)))
    col_max = np.max(np.abs(arr2d), axis=0)
    outlier_idx = np.argpartition(col_max, -k)[-k:]
    mask = np.zeros(d, dtype=bool)
    mask[outlier_idx] = True

    out = np.empty_like(arr2d)
    out[:, mask] = quantize_bf16(arr2d[:, mask])
    if base_fmt == "fp8_e5m2":
        q_rest, base_bits = quantize_fp8_e5m2(arr2d[:, ~mask], block_size=block_size)
    elif base_fmt == "fp8_e4m3":
        q_rest, base_bits = quantize_fp8_e4m3(arr2d[:, ~mask], block_size=block_size)
    elif base_fmt == "int4":
        q_rest, base_bits = quantize_int4_groupwise(arr2d[:, ~mask], group_size=block_size)
    else:
        raise ValueError(f"Unsupported base_fmt: {base_fmt}")
    out[:, ~mask] = q_rest

    actual_frac = float(k) / float(d)
    eff_bits = actual_frac * 16.0 + (1.0 - actual_frac) * base_bits
    return out.reshape(arr.shape), eff_bits


def quantize_dispatch(
    x: np.ndarray,
    fmt: str,
    group_size: int = 64,
    hadamard: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Unified quantization entry point with optional block Walsh-Hadamard pre/post rotation."""
    work = block_fwht_rotate(x, block_size=group_size, seed=seed) if hadamard else np.asarray(x, dtype=np.float64)
    if fmt == "fp32":
        q, bits = work.astype(np.float32).astype(np.float64), 32.0
    elif fmt == "bf16":
        q, bits = quantize_bf16(work), 16.0
    elif fmt == "fp8_e4m3":
        q, bits = quantize_fp8_e4m3(work, block_size=group_size)
    elif fmt == "fp8_e4m3_tensor":
        q, bits = quantize_fp8_e4m3_tensor(work)
    elif fmt == "fp8_e5m2":
        q, bits = quantize_fp8_e5m2(work, block_size=group_size)
    elif fmt == "int4":
        q, bits = quantize_int4_groupwise(work, group_size=group_size)
    else:
        raise ValueError(f"Unknown format: {fmt}")
    if hadamard:
        q = block_fwht_inverse(q, block_size=group_size, seed=seed)
    return q, bits


# ---------------------------------------------------------------------------
# Realistic LLM Gradient & Activation Distribution Generators
# ---------------------------------------------------------------------------

def generate_distribution(
    dist_name: str,
    shape: tuple[int, ...],
    seed: int = 0,
) -> np.ndarray:
    """Generate realistic LLM gradient / activation tensors.

    Supported distributions:
      - 'gaussian': standard N(0, 1)
      - 'heavy_tailed_12sigma': N(0, 1) with channel-aligned +/-12 sigma outlier spikes
        (1 outlier coordinate per 64-element block, shared across DP ranks as in LLM
        LayerNorm/MLP outlier channels, preserving coherent spikes after intra-node reduction)
      - 'sparse_moe': sparse MoE activations (75% zeros, active entries with channel-aligned
        heavy-tailed outliers up to +/-12 sigma)
      - 'biased_small_grad': small persistent gradient buried under +/-12 sigma outlier channels
    """
    rng = np.random.default_rng(seed)
    if dist_name == "gaussian":
        return rng.standard_normal(shape).astype(np.float64)

    if dist_name == "heavy_tailed_12sigma":
        x = rng.standard_normal(shape).astype(np.float64)
        d = shape[-1]
        # 1 coherent outlier channel per 64-element block (1.56% of coordinates)
        n_blocks = max(1, d // 64)
        outlier_cols = np.array([b * 64 + int(rng.integers(0, min(64, d - b * 64))) for b in range(n_blocks)])
        col_signs = rng.choice(np.array([-1.0, 1.0]), size=outlier_cols.size)
        # Coherent +/-12 sigma spike across ranks with +/-10% per-rank jitter
        jitter = 1.0 + 0.1 * rng.standard_normal(shape[:-1] + (outlier_cols.size,))
        x[..., outlier_cols] = col_signs * 12.0 * jitter
        return x

    if dist_name == "sparse_moe":
        x = rng.standard_normal(shape).astype(np.float64)
        active = rng.random(shape) < 0.25
        d = shape[-1]
        n_blocks = max(1, d // 64)
        outlier_cols = np.array([b * 64 + int(rng.integers(0, min(64, d - b * 64))) for b in range(n_blocks)])
        x[..., outlier_cols] *= 12.0
        return np.where(active, x, 0.0)

    if dist_name == "biased_small_grad":
        x = rng.standard_normal(shape).astype(np.float64) * 0.20 + 0.03
        d = shape[-1]
        n_blocks = max(1, d // 64)
        outlier_cols = np.array([b * 64 + int(rng.integers(0, min(64, d - b * 64))) for b in range(n_blocks)])
        col_signs = rng.choice(np.array([-1.0, 1.0]), size=outlier_cols.size)
        x[..., outlier_cols] = col_signs * 12.0
        return x

    raise ValueError(f"Unknown distribution: {dist_name}")


def compute_metrics(ref: np.ndarray, approx: np.ndarray) -> dict[str, float]:
    """Compute MSE, relative L2 error, SNR (dB), and max abs error vs exact reference."""
    ref = np.asarray(ref, dtype=np.float64)
    approx = np.asarray(approx, dtype=np.float64)
    diff = approx - ref
    mse = float(np.mean(diff * diff))
    sig_pow = float(np.mean(ref * ref))
    rel_l2 = float(np.sqrt(mse / max(sig_pow, 1e-30)))
    snr_db = float(10.0 * np.log10(max(sig_pow, 1e-30) / max(mse, 1e-30)))
    max_abs = float(np.max(np.abs(diff)))
    return {
        "mse": mse,
        "rel_l2": rel_l2,
        "snr_db": snr_db,
        "max_abs": max_abs,
    }
