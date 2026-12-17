"""Exact OCP MXFP4 (E2M1 + block-32 E8M0) quantizer and O(d log d) Fast Walsh-Hadamard Transform.

Implements:
- Exact FP4 E2M1 element quantization with Round-to-Nearest-Even (RTNE) and
  hardware-emulated Stochastic Rounding (SR).
- Block-32 E8M0 power-of-two shared scaling supporting both:
    * `ocp_floor`: OCP MX v1.0 Section 6.3 (`X = floor(log2(amax)) - 2`), which
      saturates values in (6 * 2^X, 8 * 2^X).
    * `ceil_max`: Zero-clipping power-of-two scale (`X = ceil(log2(amax / 6.0))`),
      which guarantees |x / S| <= 6.0 so Stochastic Rounding is strictly unbiased.
- Exact O(d log d) normalized Fast Walsh-Hadamard Transform (FWHT) and
  Rademacher-randomized Hadamard Transform (RHT: R = H @ diag(s)), satisfying
  R^T R = I.
- Quantized GEMM primitive (`mxfp4_matmul`) that applies online FWHT along the
  contracting dimension of both operands so R^T R = I cancels algebraically.
- Simulated BF16 rounding helper for baseline comparisons.
"""

from __future__ import annotations

import numpy as np

# OCP FP4 E2M1 non-negative representable levels (indices 0..7 correspond to 3-bit mag codes)
# Code:  000   001   010   011   100   101   110   111
# Val:   0.0   0.5   1.0   1.5   2.0   3.0   4.0   6.0
# Note: Even indices (0, 2, 4, 6) have LSB=0 (even); odd indices (1, 3, 5, 7) have LSB=1 (odd).
FP4_E2M1_POS_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
FP4_E2M1_MAX = 6.0
FP4_E2M1_EMAX = 2  # largest power-of-two exponent in E2M1 (2^2 = 4, max normal = 1.5 * 4 = 6.0)
MX_BLOCK_SIZE = 32
E8M0_BIAS = 127
E8M0_MIN_EXP = -127
E8M0_MAX_EXP = 127


def round_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 (RTNE) and return as float32."""
    x32 = np.asarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    # Round-to-nearest-even on lower 16 bits
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u32_rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return u32_rounded.view(np.float32)


def fwht(x: np.ndarray, block_size: int | None = None) -> np.ndarray:
    """Exact O(d log d) normalized Fast Walsh-Hadamard Transform along the last axis.

    Args:
        x: Input array of shape (..., D).
        block_size: Power-of-two Hadamard block size B. If None, uses full D.
            D must be divisible by B.

    Returns:
        Transformed array of same shape (float32), normalized by 1 / sqrt(B)
        so that the operator H satisfies H^T H = I and H = H^T.
    """
    x = np.asarray(x, dtype=np.float32)
    d = x.shape[-1]
    b = d if block_size is None else block_size
    if b <= 0 or (b & (b - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {b}")
    if d % b != 0:
        raise ValueError(f"Last dimension {d} must be divisible by block_size {b}")

    orig_shape = x.shape
    y = x.reshape(-1, b).copy()
    n_rows = y.shape[0]

    h = 1
    while h < b:
        y = y.reshape(n_rows, b // (2 * h), 2, h)
        a = y[:, :, 0, :]
        c = y[:, :, 1, :]
        # Compute butterflies without aliasing
        s = a + c
        t = a - c
        y[:, :, 0, :] = s
        y[:, :, 1, :] = t
        h *= 2

    y = y.reshape(orig_shape)
    y *= np.float32(1.0 / np.sqrt(b))
    return y


def make_rademacher_signs(dim: int, seed: int = 0) -> np.ndarray:
    """Generate a deterministic Rademacher sign vector in {-1.0, +1.0}^dim."""
    rng = np.random.default_rng(seed)
    return np.where(rng.integers(0, 2, size=dim) == 0, -1.0, 1.0).astype(np.float32)


def rht(
    x: np.ndarray,
    signs: np.ndarray | None = None,
    block_size: int | None = None,
) -> np.ndarray:
    """Randomized Walsh-Hadamard Transform: y = (x * signs) @ H^T along the last axis.

    Because H = H^T and diag(signs)^2 = I, the combined transform R = H @ diag(signs)
    is strictly orthogonal (R^T R = I). Applying the same (signs, block_size) to both
    operands along a contracting GEMM dimension preserves the exact inner product:
        (x R^T)(w R^T)^T = x (R^T R) w^T = x w^T.
    """
    x32 = np.asarray(x, dtype=np.float32)
    if signs is not None:
        x32 = x32 * signs
    return fwht(x32, block_size=block_size)


def compute_e8m0_scales(
    blocks: np.ndarray,
    scale_mode: str = "ceil_max",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute E8M0 shared exponents and float32 power-of-two scales for block-32 inputs.

    Args:
        blocks: Array of shape (..., 32).
        scale_mode:
            - "ocp_floor": OCP MX v1.0 Sec 6.3: exp = floor(log2(amax)) - 2.
              Clips values in (6 * 2^exp, 8 * 2^exp).
            - "ceil_max": exp = ceil(log2(amax / 6.0)).
              Guarantees amax / 2^exp <= 6.0 (zero clipping, required for unbiased SR).

    Returns:
        scales: float32 array of shape (..., 1), exact powers of two (or 1.0 for zero blocks).
        e8m0_codes: uint8 array of shape (..., 1) with biased exponent (exp + 127).
    """
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    is_zero = amax == 0.0
    safe_amax = np.where(is_zero, 1.0, amax)

    if scale_mode == "ocp_floor":
        exp = np.floor(np.log2(safe_amax)).astype(np.int32) - FP4_E2M1_EMAX
    elif scale_mode == "ceil_max":
        exp = np.ceil(np.log2(safe_amax / FP4_E2M1_MAX)).astype(np.int32)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

    exp = np.clip(exp, E8M0_MIN_EXP, E8M0_MAX_EXP)
    exp = np.where(is_zero, 0, exp)
    e8m0_codes = (exp + E8M0_BIAS).astype(np.uint8)
    scales = np.ldexp(np.ones_like(safe_amax, dtype=np.float32), exp)
    return scales, e8m0_codes


def quantize_fp4_e2m1_rtne(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize scaled float32 values to FP4 E2M1 using exact Round-to-Nearest-Even.

    Args:
        v: Scaled float32 array (already divided by E8M0 block scale).

    Returns:
        q: Quantized float32 values in {-6, -4, -3, -2, -1.5, -1, -0.5, 0, ...}.
        codes: uint8 4-bit FP4 E2M1 codes (bit 3 = sign, bits 2..0 = magnitude index).
    """
    sign_bit = (v < 0).astype(np.uint8)
    av = np.abs(v)

    # Exact RTNE thresholds for [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    # Even indices (0:0.0, 2:1.0, 4:2.0, 6:4.0) win exact ties at midpoints
    # (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0).
    idx = np.zeros_like(sign_bit, dtype=np.uint8)
    idx = np.where(av > 0.25, np.uint8(1), idx)
    idx = np.where(av >= 0.75, np.uint8(2), idx)
    idx = np.where(av > 1.25, np.uint8(3), idx)
    idx = np.where(av >= 1.75, np.uint8(4), idx)
    idx = np.where(av > 2.50, np.uint8(5), idx)
    idx = np.where(av >= 3.50, np.uint8(6), idx)
    idx = np.where(av > 5.00, np.uint8(7), idx)

    codes = (sign_bit << np.uint8(3)) | idx
    q_mag = FP4_E2M1_POS_LEVELS[idx]
    q = np.where(sign_bit == 1, -q_mag, q_mag).astype(np.float32)
    return q, codes


def quantize_fp4_e2m1_sr(
    v: np.ndarray,
    rng: np.random.Generator,
    prng_bits: int = 23,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize scaled float32 values to FP4 E2M1 using hardware-emulated Stochastic Rounding.

    For |v| in [L_k, L_{k+1}], rounds up to L_{k+1} with probability
    p = (|v| - L_k) / (L_{k+1} - L_k), using a `prng_bits`-bit uniform hardware PRNG.
    Strictly unbiased whenever |v| <= 6.0.

    Args:
        v: Scaled float32 array.
        rng: NumPy random generator.
        prng_bits: Bit-width of hardware uniform PRNG (e.g., 16 or 23 bits).

    Returns:
        q: Quantized float32 values.
        codes: uint8 4-bit FP4 E2M1 codes.
    """
    sign_bit = (v < 0).astype(np.uint8)
    av = np.clip(np.abs(v), 0.0, FP4_E2M1_MAX)

    # Locate lower bracket index k in {0..6} such that levels[k] <= av <= levels[k+1]
    # Using right-side searchsorted minus 1, clipped to [0, 6]
    lo_idx = np.searchsorted(FP4_E2M1_POS_LEVELS, av, side="right") - 1
    lo_idx = np.clip(lo_idx, 0, 6).astype(np.uint8)
    hi_idx = lo_idx + np.uint8(1)

    lo_val = FP4_E2M1_POS_LEVELS[lo_idx]
    hi_val = FP4_E2M1_POS_LEVELS[hi_idx]
    prob_up = (av - lo_val) / (hi_val - lo_val)

    # Emulate hardware r-bit uniform PRNG in [0, 1)
    if prng_bits > 0:
        scale_int = 1 << prng_bits
        u = rng.integers(0, scale_int, size=av.shape, dtype=np.uint32).astype(np.float32) / np.float32(scale_int)
    else:
        u = rng.random(size=av.shape, dtype=np.float32)

    idx = np.where(u < prob_up, hi_idx, lo_idx).astype(np.uint8)
    codes = (sign_bit << np.uint8(3)) | idx
    q_mag = FP4_E2M1_POS_LEVELS[idx]
    q = np.where(sign_bit == 1, -q_mag, q_mag).astype(np.float32)
    return q, codes


def decode_fp4_e2m1(codes: np.ndarray) -> np.ndarray:
    """Decode uint8 4-bit FP4 E2M1 codes back to float32."""
    sign_bit = (codes >> np.uint8(3)) & np.uint8(1)
    mag_idx = codes & np.uint8(0x7)
    mag = FP4_E2M1_POS_LEVELS[mag_idx]
    return np.where(sign_bit == 1, -mag, mag).astype(np.float32)


def pack_mxfp4(codes: np.ndarray) -> np.ndarray:
    """Pack pairs of 4-bit FP4 codes along the last axis into uint8 bytes (lo | (hi << 4))."""
    if codes.shape[-1] % 2 != 0:
        raise ValueError("Last dimension must be even to pack 4-bit codes.")
    lo = codes[..., 0::2] & np.uint8(0x0F)
    hi = codes[..., 1::2] & np.uint8(0x0F)
    return (lo | (hi << np.uint8(4))).astype(np.uint8)


def unpack_mxfp4(packed: np.ndarray) -> np.ndarray:
    """Unpack uint8 bytes into pairs of 4-bit FP4 codes along the last axis."""
    lo = packed & np.uint8(0x0F)
    hi = (packed >> np.uint8(4)) & np.uint8(0x0F)
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


def quantize_dequantize_mxfp4(
    x: np.ndarray,
    rounding: str = "rtne",
    scale_mode: str = "ceil_max",
    block_size: int = MX_BLOCK_SIZE,
    rng: np.random.Generator | None = None,
    prng_bits: int = 23,
    return_packed: bool = False,
):
    """Quantize and dequantize along the last axis in OCP MXFP4 (E2M1 + block-32 E8M0).

    Args:
        x: Input array of shape (..., D). If D is not a multiple of block_size,
           zero-pads internally and slices back.
        rounding: "rtne" or "sr".
        scale_mode: "ceil_max" (zero-clipping) or "ocp_floor" (OCP MX v1.0 Sec 6.3).
        block_size: Shared exponent block size (default 32).
        rng: Random generator (required if rounding == "sr").
        prng_bits: Hardware PRNG bit-width for SR.
        return_packed: If True, also return (packed_uint8, e8m0_codes).

    Returns:
        x_hat (float32), or (x_hat, packed_uint8, e8m0_codes) if return_packed=True.
    """
    x32 = np.asarray(x, dtype=np.float32)
    orig_shape = x32.shape
    d = orig_shape[-1]
    pad = (block_size - (d % block_size)) % block_size
    if pad:
        pad_width = [(0, 0)] * (x32.ndim - 1) + [(0, pad)]
        x32 = np.pad(x32, pad_width, mode="constant")

    d_pad = x32.shape[-1]
    blocks = x32.reshape(-1, d_pad // block_size, block_size)
    scales, e8m0_codes = compute_e8m0_scales(blocks, scale_mode=scale_mode)
    scaled = blocks / scales

    if rounding == "rtne":
        q, codes = quantize_fp4_e2m1_rtne(scaled)
    elif rounding == "sr":
        if rng is None:
            rng = np.random.default_rng()
        q, codes = quantize_fp4_e2m1_sr(scaled, rng=rng, prng_bits=prng_bits)
    else:
        raise ValueError(f"Unknown rounding mode: {rounding!r}")

    dequant = (q * scales).reshape(orig_shape[:-1] + (d_pad,))
    if pad:
        dequant = dequant[..., :d]

    if return_packed:
        packed = pack_mxfp4(codes.reshape(orig_shape[:-1] + (d_pad,)))
        e8m0_out = e8m0_codes.reshape(orig_shape[:-1] + (d_pad // block_size,))
        return dequant, packed, e8m0_out
    return dequant


def mxfp4_matmul(
    a: np.ndarray,
    b: np.ndarray,
    rounding_a: str = "rtne",
    rounding_b: str = "rtne",
    use_hadamard: bool = False,
    hadamard_block_size: int = 32,
    hadamard_seed: int = 42,
    scale_mode: str = "ceil_max",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulated MXFP4 GEMM: C = A @ B with optional online FWHT along contracting dim K.

    Computes A (M, K) @ B (K, N) by transforming both operands along K:
        A_rot = A @ R^T,   B_rot^T = B^T @ R^T
        C_hat = Q(A_rot) @ Q(B_rot^T)^T
    Since R^T R = I, the transform cancels algebraically with no inverse transform needed.
    """
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    k = a32.shape[-1]
    assert b32.shape[0] == k, f"Inner dim mismatch: {a32.shape} vs {b32.shape}"

    # Transpose B to (N, K) so both operands quantize along their last axis (K)
    bt = np.ascontiguousarray(b32.T)

    if use_hadamard:
        hb = min(hadamard_block_size, k)
        # Ensure hb is a power of 2 dividing k
        while k % hb != 0 and hb > 1:
            hb //= 2
        signs = make_rademacher_signs(k, seed=hadamard_seed)
        a_in = rht(a32, signs=signs, block_size=hb)
        bt_in = rht(bt, signs=signs, block_size=hb)
    else:
        a_in = a32
        bt_in = bt

    a_q = quantize_dequantize_mxfp4(a_in, rounding=rounding_a, scale_mode=scale_mode, rng=rng)
    bt_q = quantize_dequantize_mxfp4(bt_in, rounding=rounding_b, scale_mode=scale_mode, rng=rng)

    # Accumulate in FP32 (matching Tensor Core FP32 accumulation)
    return a_q @ bt_q.T
