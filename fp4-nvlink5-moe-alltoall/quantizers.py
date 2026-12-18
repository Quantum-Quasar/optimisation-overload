"""
quantizers.py — Hardware-accurate NVFP4, FP8-E4M3, BF16, Hybrid Outlier-Split,
and orthonormal Block-32 Fast Walsh-Hadamard Transform (FWHT) primitives
for `fp4-nvlink5-moe-alltoall/`.
"""

from __future__ import annotations

import numpy as np

# Blackwell NVFP4 (FP4 E2M1) representable non-negative magnitudes:
# {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
NVFP4_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
NVFP4_MAX = 6.0

# Effective wire footprint in bytes per element (including block microscales)
BYTES_BF16 = 2.0
BYTES_FP8_BLK32 = 1.0 + 1.0 / 32.0        # 1.03125 B/elem (FP8 E4M3 + UE8M0 scale/32)
BYTES_NVFP4_BLK16 = 0.5 + 1.0 / 16.0      # 0.56250 B/elem (FP4 E2M1 + UE4M3 scale/16)


def hybrid_outlier_bytes_per_elem(outlier_frac: float = 0.015) -> float:
    """
    Effective bytes/element for FP8-E4M3 bulk + BF16 outlier-channel bypass.
    Includes per-32 bulk scale and compact 2-byte channel index metadata amortized
    across a micro-batch of >=64 tokens (negligible per-element overhead).
    """
    return (1.0 - outlier_frac) * BYTES_FP8_BLK32 + outlier_frac * BYTES_BF16


def _fwht_matrix(n: int) -> np.ndarray:
    """Construct exact orthonormal Walsh-Hadamard matrix H_n (H_n @ H_n.T == I_n)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard block size must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(n))


_H_CACHE: dict[int, np.ndarray] = {}


def get_hadamard_matrix(block_size: int = 32) -> np.ndarray:
    if block_size not in _H_CACHE:
        _H_CACHE[block_size] = _fwht_matrix(block_size)
    return _H_CACHE[block_size]


def block_fwht(x: np.ndarray, block_size: int = 32) -> np.ndarray:
    """
    Apply orthonormal block Walsh-Hadamard transform along the last dimension.
    Since H_B is symmetric and orthonormal (H_B = H_B^T = H_B^{-1}), this transform
    is self-inverse up to FP64 machine epsilon (< 1e-13).
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] % block_size != 0:
        raise ValueError(
            f"Last dim {arr.shape[-1]} must be divisible by block_size={block_size}"
        )
    h = get_hadamard_matrix(block_size)
    orig_shape = arr.shape
    reshaped = arr.reshape(-1, block_size)
    rotated = reshaped @ h
    return rotated.reshape(orig_shape)


def block_ifwht(x: np.ndarray, block_size: int = 32) -> np.ndarray:
    """Exact inverse of `block_fwht` (H_B is symmetric orthonormal)."""
    return block_fwht(x, block_size=block_size)


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    """Simulate IEEE BF16 round-to-nearest-even (1 sign, 8 exp, 7 mantissa bits)."""
    arr32 = np.asarray(x, dtype=np.float32)
    u32 = arr32.view(np.uint32)
    # Round to nearest even on the lower 16 bits
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).astype(np.float64)


def _quantize_ue4m3_scale(scale: np.ndarray) -> np.ndarray:
    """
    Simulate Blackwell NVFP4 UE4M3 micro-block scale (unsigned, 4-bit exp, 3-bit mantissa).
    Provides 8 sub-levels per power-of-2 octave (far finer than MXFP4's power-of-2 E8M0).
    """
    s = np.maximum(np.asarray(scale, dtype=np.float64), 1e-12)
    exp = np.floor(np.log2(s))
    mant = s / (2.0 ** exp)  # in [1.0, 2.0)
    mant_q = np.round((mant - 1.0) * 8.0) / 8.0
    return (1.0 + mant_q) * (2.0 ** exp)


def quantize_nvfp4(x: np.ndarray, block_size: int = 16) -> np.ndarray:
    """
    Blackwell NVFP4 (FP4 E2M1 + UE4M3 per-16 micro-block scale + FP32 tensor scale).
    Effective wire size: 4.5 bits/elem (0.5625 B/elem).
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] % block_size != 0:
        raise ValueError(
            f"Last dim {arr.shape[-1]} must be divisible by block_size={block_size}"
        )
    orig_shape = arr.shape
    blocks = arr.reshape(-1, block_size)

    # Tensor-level FP32 scale normalizes global dynamic range into UE4M3 range
    tensor_amax = float(np.max(np.abs(blocks)))
    if tensor_amax == 0.0:
        return np.zeros_like(arr, dtype=np.float64)
    tensor_scale = tensor_amax / (6.0 * 448.0)
    norm_blocks = blocks / tensor_scale

    blk_amax = np.max(np.abs(norm_blocks), axis=1, keepdims=True)
    raw_scale = np.where(blk_amax > 0.0, blk_amax / NVFP4_MAX, 1.0)
    q_scale = _quantize_ue4m3_scale(raw_scale)

    scaled = norm_blocks / q_scale
    signs = np.where(scaled < 0.0, -1.0, 1.0)
    mags = np.abs(scaled)

    # Nearest E2M1 level lookup
    diffs = np.abs(mags[..., None] - NVFP4_LEVELS[None, None, :])
    idx = np.argmin(diffs, axis=-1)
    q_mags = NVFP4_LEVELS[idx]

    dequant = signs * q_mags * q_scale * tensor_scale
    return dequant.reshape(orig_shape)


def quantize_fp8_e4m3(x: np.ndarray, block_size: int = 32) -> np.ndarray:
    """
    Block-32 FP8 E4M3 quantization (3 mantissa bits -> 8 steps per octave, max 448.0).
    Effective wire size: 1.03125 B/elem.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] % block_size != 0:
        raise ValueError(
            f"Last dim {arr.shape[-1]} must be divisible by block_size={block_size}"
        )
    orig_shape = arr.shape
    blocks = arr.reshape(-1, block_size)

    blk_amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scale = np.where(blk_amax > 0.0, blk_amax / 448.0, 1.0)
    scaled = np.clip(blocks / scale, -448.0, 448.0)

    signs = np.sign(scaled)
    mags = np.abs(scaled)
    # Normal range quantization for 3-bit mantissa
    nonzero = mags > 1e-6
    q_mags = np.zeros_like(mags)
    if np.any(nonzero):
        m_nz = mags[nonzero]
        exp = np.floor(np.log2(m_nz))
        mant = m_nz / (2.0 ** exp)
        mant_q = np.round((mant - 1.0) * 8.0) / 8.0
        q_mags[nonzero] = (1.0 + mant_q) * (2.0 ** exp)

    dequant = signs * q_mags * scale
    return dequant.reshape(orig_shape)


def quantize_nvfp4_hadamard(
    x: np.ndarray,
    had_block: int = 32,
    fp4_block: int = 16,
) -> np.ndarray:
    """
    Hardware-fused Block-32 FWHT + NVFP4 (E2M1 + UE4M3 block-16) round-trip.
    Spreads +/-12 sigma outlier spikes across 32 coordinates before block-16 quantization.
    """
    rot = block_fwht(x, block_size=had_block)
    q_rot = quantize_nvfp4(rot, block_size=fp4_block)
    return block_ifwht(q_rot, block_size=had_block)


def quantize_hybrid_outlier_combine(
    x: np.ndarray,
    outlier_frac: float = 0.015,
    fp8_block: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """
    NVLS-SHARP Hybrid Combine quantization:
      - Top `outlier_frac` channels by RMS/absmax are bypassed in exact BF16.
      - Remaining bulk channels are quantized in block-32 FP8 E4M3 (zeroing outlier
        slots before block-32 scaling so +/-12 sigma channels never inflate bulk scales).
    Returns (reconstructed_x, outlier_channel_mask).
    """
    arr = np.asarray(x, dtype=np.float64)
    d = arr.shape[-1]
    k_out = max(1, int(round(d * outlier_frac)))
    chan_max = np.max(np.abs(arr.reshape(-1, d)), axis=0)
    top_idx = np.argpartition(chan_max, -k_out)[-k_out:]
    mask = np.zeros(d, dtype=bool)
    mask[top_idx] = True

    # Zero out outlier channels before block-32 FP8 quantization so bulk scales stay tight
    bulk_in = arr.copy()
    bulk_in[..., mask] = 0.0
    bulk_q = quantize_fp8_e4m3(bulk_in, block_size=fp8_block)

    out = bulk_q
    out[..., mask] = quantize_bf16(arr[..., mask])
    return out, mask


def snr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    """Signal-to-Noise Ratio in dB: 10 * log10(||ref||_2^2 / ||ref - approx||_2^2)."""
    r = np.asarray(ref, dtype=np.float64)
    a = np.asarray(approx, dtype=np.float64)
    sig = float(np.sum(r * r))
    noise = float(np.sum((r - a) ** 2))
    if noise <= 1e-30:
        return 120.0
    return float(10.0 * np.log10(sig / noise))


def rel_l2_error(ref: np.ndarray, approx: np.ndarray) -> float:
    """Relative L2 error: ||ref - approx||_2 / ||ref||_2."""
    r = np.asarray(ref, dtype=np.float64)
    a = np.asarray(approx, dtype=np.float64)
    denom = float(np.linalg.norm(r))
    if denom <= 1e-30:
        return 0.0
    return float(np.linalg.norm(r - a) / denom)


def bulk_and_outlier_snr(
    ref: np.ndarray,
    approx: np.ndarray,
    outlier_mask: np.ndarray,
) -> dict[str, float]:
    """Compute overall SNR, BulkSNR (non-outlier channels), OutlierSNR, and Rel-L2."""
    bulk_mask = ~outlier_mask
    return {
        "overall_snr_db": snr_db(ref, approx),
        "bulk_snr_db": snr_db(ref[..., bulk_mask], approx[..., bulk_mask]),
        "outlier_snr_db": snr_db(ref[..., outlier_mask], approx[..., outlier_mask]),
        "rel_l2": rel_l2_error(ref, approx),
    }
