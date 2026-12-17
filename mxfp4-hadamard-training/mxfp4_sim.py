"""Exact OCP MXFP4, NVFP4, MXFP8 quantizers and O(d log d) Fast Walsh-Hadamard Transforms.

Implements:
- Exact OCP FP4 E2M1 element quantization with Round-to-Nearest-Even (RTNE) and
  hardware-emulated Stochastic Rounding (SR).
- Block-32 E8M0 power-of-two shared scaling supporting both:
    * `ocp_floor`: OCP MX v1.0 Section 6.3 (`X = floor(log2(amax)) - 2`).
    * `ceil_max`: Zero-clipping power-of-two scale (`X = ceil(log2(amax / 6.0))`).
- 2D Block-32x32 MXFP4 weight quantization + Dual-Axis Hadamard (R_N W R_K^T) for
  Fprop/Dgrad weight consistency without double-quantizing master weights (Pathway B).
- Exact NVIDIA Blackwell NVFP4: block-16 FP4 E2M1 with FP8 E4M3 micro-scales +
  FP32 tensor scale (Pathway C).
- Exact OCP MXFP8: FP8 E4M3 elements with block-32 E8M0 shared scales (Pathway D).
- Exact O(d log d) normalized Fast Walsh-Hadamard Transform (`fwht_butterfly`) and
  BLAS-accelerated small-block Hadamard (`fwht`) + Rademacher-Hadamard (`rht`).
- Simulated BF16 rounding helper for baseline comparisons.
"""

from __future__ import annotations

from functools import lru_cache
import numpy as np

# OCP FP4 E2M1 non-negative representable levels (indices 0..7)
FP4_E2M1_POS_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
FP4_E2M1_MAX = 6.0
FP4_E2M1_EMAX = 2  # largest power-of-two exponent in E2M1 (2^2 = 4, max normal = 6.0)
MX_BLOCK_SIZE = 32
NVFP4_BLOCK_SIZE = 16
E8M0_BIAS = 127
E8M0_MIN_EXP = -127
E8M0_MAX_EXP = 127

# Exact FP8 E4M3 positive representable codebook (bias=7, no Inf, 0x7F=NaN -> max=448.0)
# 127 non-negative finite values (0x00 .. 0x7E)
def _build_fp8_e4m3_pos_table() -> np.ndarray:
    vals = np.zeros(127, dtype=np.float32)
    for code in range(127):
        exp = (code >> 3) & 0xF
        man = code & 0x7
        if exp == 0:
            vals[code] = (man / 8.0) * (2.0 ** -6)
        else:
            vals[code] = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return vals


FP8_E4M3_POS_LEVELS = _build_fp8_e4m3_pos_table()
FP8_E4M3_MAX = 448.0
FP8_E4M3_EMAX = 8  # largest power-of-two exponent in E4M3 (2^8 = 256, max normal = 448.0)


def round_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 (RTNE) and return as float32."""
    x32 = np.asarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u32_rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return u32_rounded.view(np.float32)


def fwht_butterfly(x: np.ndarray, block_size: int | None = None) -> np.ndarray:
    """Exact O(d log d) in-place butterfly Fast Walsh-Hadamard Transform along the last axis."""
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
        s = a + c
        t = a - c
        y[:, :, 0, :] = s
        y[:, :, 1, :] = t
        h *= 2

    y = y.reshape(orig_shape)
    y *= np.float32(1.0 / np.sqrt(b))
    return y


@lru_cache(maxsize=16)
def _cached_hadamard_matrix(b: int) -> np.ndarray:
    """Cached normalized Sylvester Hadamard matrix (B, B) for fast BLAS small-block FWHT."""
    eye = np.eye(b, dtype=np.float32)
    return np.ascontiguousarray(fwht_butterfly(eye, block_size=b))


def fwht(x: np.ndarray, block_size: int | None = None) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform along the last axis (H^T H = I, H = H^T).

    Uses BLAS matmul against cached H_B for small blocks (B <= 128) and exact O(d log d)
    butterfly stages for larger blocks; both are mathematically identical up to FP32 tol.
    """
    x32 = np.asarray(x, dtype=np.float32)
    d = x32.shape[-1]
    b = d if block_size is None else block_size
    if b <= 0 or (b & (b - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {b}")
    if d % b != 0:
        raise ValueError(f"Last dimension {d} must be divisible by block_size {b}")

    if b <= 128:
        h_mat = _cached_hadamard_matrix(b)
        return (x32.reshape(-1, b) @ h_mat).reshape(x32.shape)
    return fwht_butterfly(x32, block_size=b)


@lru_cache(maxsize=64)
def make_rademacher_signs(dim: int, seed: int = 0) -> np.ndarray:
    """Generate a cached deterministic Rademacher sign vector in {-1.0, +1.0}^dim."""
    rng = np.random.default_rng(seed)
    arr = np.where(rng.integers(0, 2, size=dim) == 0, -1.0, 1.0).astype(np.float32)
    arr.setflags(write=False)
    return arr


def rht(
    x: np.ndarray,
    signs: np.ndarray | None = None,
    block_size: int | None = None,
) -> np.ndarray:
    """Randomized Walsh-Hadamard Transform: y = (x * signs) @ H^T along the last axis."""
    x32 = np.asarray(x, dtype=np.float32)
    if signs is not None:
        x32 = x32 * signs
    return fwht(x32, block_size=block_size)


def compute_e8m0_scales(
    blocks: np.ndarray,
    scale_mode: str = "ceil_max",
    elem_max: float = FP4_E2M1_MAX,
    elem_emax: int = FP4_E2M1_EMAX,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute E8M0 shared exponents and float32 power-of-two scales along the last axis."""
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    is_zero = amax == 0.0
    safe_amax = np.where(is_zero, 1.0, amax)

    if scale_mode == "ocp_floor":
        exp = np.floor(np.log2(safe_amax)).astype(np.int32) - elem_emax
    elif scale_mode == "ceil_max":
        exp = np.ceil(np.log2(safe_amax / elem_max)).astype(np.int32)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

    exp = np.clip(exp, E8M0_MIN_EXP, E8M0_MAX_EXP)
    exp = np.where(is_zero, 0, exp)
    e8m0_codes = (exp + E8M0_BIAS).astype(np.uint8)
    scales = np.ldexp(np.ones_like(safe_amax, dtype=np.float32), exp)
    return scales, e8m0_codes


def quantize_fp4_e2m1_rtne(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize scaled float32 values to FP4 E2M1 using exact Round-to-Nearest-Even."""
    sign_bit = (v < 0).astype(np.uint8)
    av = np.abs(v)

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
    """Quantize scaled float32 values to FP4 E2M1 using hardware-emulated Stochastic Rounding."""
    sign_bit = (v < 0).astype(np.uint8)
    av = np.clip(np.abs(v), 0.0, FP4_E2M1_MAX)

    lo_idx = np.searchsorted(FP4_E2M1_POS_LEVELS, av, side="right") - 1
    lo_idx = np.clip(lo_idx, 0, 6).astype(np.uint8)
    hi_idx = lo_idx + np.uint8(1)

    lo_val = FP4_E2M1_POS_LEVELS[lo_idx]
    hi_val = FP4_E2M1_POS_LEVELS[hi_idx]
    prob_up = (av - lo_val) / (hi_val - lo_val)

    if prng_bits == 23 or prng_bits <= 0:
        # Float32 uniform in [0, 1) has exact 23-bit mantissa granularity (3x faster than uint32 div)
        u = rng.random(size=av.shape, dtype=np.float32)
    else:
        scale_int = 1 << prng_bits
        u = rng.integers(0, scale_int, size=av.shape, dtype=np.uint32).astype(np.float32) / np.float32(scale_int)

    idx = np.where(u < prob_up, hi_idx, lo_idx).astype(np.uint8)
    codes = (sign_bit << np.uint8(3)) | idx
    q_mag = FP4_E2M1_POS_LEVELS[idx]
    q = np.where(sign_bit == 1, -q_mag, q_mag).astype(np.float32)
    return q, codes


def quantize_fp8_e4m3_unsigned(v: np.ndarray, mode: str = "ceil") -> np.ndarray:
    """Quantize non-negative float32 values to exact FP8 E4M3 (max 448.0).

    Args:
        v: Non-negative float32 array.
        mode: "ceil" (smallest E4M3 >= v, zero clipping) or "rtne" (nearest-even).
    """
    av = np.clip(np.asarray(v, dtype=np.float32), 0.0, FP8_E4M3_MAX)
    if mode == "ceil":
        idx = np.searchsorted(FP8_E4M3_POS_LEVELS, av, side="left")
        idx = np.clip(idx, 0, len(FP8_E4M3_POS_LEVELS) - 1)
        return FP8_E4M3_POS_LEVELS[idx]
    if mode == "rtne":
        hi_idx = np.clip(np.searchsorted(FP8_E4M3_POS_LEVELS, av, side="left"), 0, len(FP8_E4M3_POS_LEVELS) - 1)
        lo_idx = np.maximum(hi_idx - 1, 0)
        lo_v = FP8_E4M3_POS_LEVELS[lo_idx]
        hi_v = FP8_E4M3_POS_LEVELS[hi_idx]
        d_lo = av - lo_v
        d_hi = hi_v - av
        # Tie-break toward even index (LSB = 0)
        choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi_idx & 1) == 0))
        idx = np.where(choose_hi, hi_idx, lo_idx)
        return FP8_E4M3_POS_LEVELS[idx]
    raise ValueError(f"Unknown E4M3 mode: {mode!r}")


def quantize_fp8_e4m3_signed(
    v: np.ndarray,
    rounding: str = "rtne",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Quantize signed float32 values to exact FP8 E4M3 using RTNE or SR."""
    v32 = np.asarray(v, dtype=np.float32)
    sgn = np.where(v32 < 0, -1.0, 1.0).astype(np.float32)
    av = np.clip(np.abs(v32), 0.0, FP8_E4M3_MAX)

    if rounding == "rtne":
        q_mag = quantize_fp8_e4m3_unsigned(av, mode="rtne")
        return sgn * q_mag
    if rounding == "sr":
        if rng is None:
            rng = np.random.default_rng()
        lo_idx = np.clip(np.searchsorted(FP8_E4M3_POS_LEVELS, av, side="right") - 1, 0, len(FP8_E4M3_POS_LEVELS) - 2)
        hi_idx = lo_idx + 1
        lo_v = FP8_E4M3_POS_LEVELS[lo_idx]
        hi_v = FP8_E4M3_POS_LEVELS[hi_idx]
        prob_up = (av - lo_v) / np.maximum(hi_v - lo_v, 1e-12)
        u = rng.random(size=av.shape, dtype=np.float32)
        q_mag = np.where(u < prob_up, hi_v, lo_v)
        return sgn * q_mag
    raise ValueError(f"Unknown rounding mode: {rounding!r}")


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


# ---------------------------------------------------------------------------
# 1. OCP MXFP4 (1D Block-32 E8M0)
# ---------------------------------------------------------------------------

def quantize_dequantize_mxfp4(
    x: np.ndarray,
    rounding: str = "rtne",
    scale_mode: str = "ceil_max",
    block_size: int = MX_BLOCK_SIZE,
    rng: np.random.Generator | None = None,
    prng_bits: int = 23,
    return_packed: bool = False,
):
    """Quantize and dequantize along the last axis in OCP MXFP4 (E2M1 + block-32 E8M0)."""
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


# ---------------------------------------------------------------------------
# 2. Pathway B: 2D Block-32x32 MXFP4 Weight Quantization + Dual-Axis Hadamard
# ---------------------------------------------------------------------------

def quantize_dequantize_mxfp4_2d(
    w: np.ndarray,
    rounding: str = "rtne",
    scale_mode: str = "ceil_max",
    block_size: int = MX_BLOCK_SIZE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Quantize a 2D weight matrix (N, K) using shared 2D block_size x block_size E8M0 tiles."""
    w32 = np.asarray(w, dtype=np.float32)
    assert w32.ndim == 2
    n, k = w32.shape
    pad_n = (block_size - (n % block_size)) % block_size
    pad_k = (block_size - (k % block_size)) % block_size
    if pad_n or pad_k:
        w32 = np.pad(w32, ((0, pad_n), (0, pad_k)), mode="constant")

    np_, kp_ = w32.shape
    tiles = w32.reshape(np_ // block_size, block_size, kp_ // block_size, block_size)
    tiles = tiles.transpose(0, 2, 1, 3).reshape(-1, block_size * block_size)

    scales, _ = compute_e8m0_scales(tiles, scale_mode=scale_mode)
    scaled = tiles / scales
    if rounding == "rtne":
        q, _ = quantize_fp4_e2m1_rtne(scaled)
    elif rounding == "sr":
        if rng is None:
            rng = np.random.default_rng()
        q, _ = quantize_fp4_e2m1_sr(scaled, rng=rng)
    else:
        raise ValueError(f"Unknown rounding mode: {rounding!r}")

    dequant = (q * scales).reshape(np_ // block_size, kp_ // block_size, block_size, block_size)
    dequant = dequant.transpose(0, 2, 1, 3).reshape(np_, kp_)
    return dequant[:n, :k]


def dual_hadamard_2d_prepare_weight(
    w: np.ndarray,
    use_dual_hadamard: bool = True,
    hadamard_block_size: int = 32,
    seed_n: int = 11,
    seed_k: int = 22,
    scale_mode: str = "ceil_max",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, int, int]:
    """Prepare a SINGLE 2D block-32x32 quantized weight W_q for both Fprop and Dgrad.

    If `use_dual_hadamard=True`, computes W_rot = R_N @ W @ R_K^T and quantizes W_rot
    once with 2D 32x32 E8M0 tiles so both Fprop and Dgrad share the exact same quantized weight.
    """
    w32 = np.asarray(w, dtype=np.float32)
    n, k = w32.shape
    if not use_dual_hadamard:
        w_q = quantize_dequantize_mxfp4_2d(w32, rounding="rtne", scale_mode=scale_mode)
        return w_q, None, None, 1, 1

    hb_k = min(hadamard_block_size, k)
    while k % hb_k != 0 and hb_k > 1:
        hb_k //= 2
    hb_n = min(hadamard_block_size, n)
    while n % hb_n != 0 and hb_n > 1:
        hb_n //= 2

    signs_k = make_rademacher_signs(k, seed=seed_k)
    signs_n = make_rademacher_signs(n, seed=seed_n)

    # W_rot = R_N @ W @ R_K^T: first apply R_K along cols (last axis), then R_N along rows
    w_k = rht(w32, signs=signs_k, block_size=hb_k)
    w_rot = rht(w_k.T, signs=signs_n, block_size=hb_n).T
    w_q = quantize_dequantize_mxfp4_2d(w_rot, rounding="rtne", scale_mode=scale_mode)
    return w_q, signs_n, signs_k, hb_n, hb_k


def rht_inverse(x: np.ndarray, signs: np.ndarray, block_size: int) -> np.ndarray:
    """Inverse of RHT: since R = H @ diag(s) and H = H^T = H^{-1}, y @ R = (y @ H) * s."""
    return fwht(x, block_size=block_size) * signs


# ---------------------------------------------------------------------------
# 3. Pathway C: NVIDIA Blackwell NVFP4 (Block-16 FP8-E4M3 + FP32 Tensor Scale)
# ---------------------------------------------------------------------------

def quantize_dequantize_nvfp4(
    x: np.ndarray,
    rounding: str = "rtne",
    e4m3_scale_mode: str = "ceil",
    block_size: int = NVFP4_BLOCK_SIZE,
    rng: np.random.Generator | None = None,
    prng_bits: int = 23,
) -> np.ndarray:
    """Exact NVIDIA Blackwell NVFP4: block-16 FP4 E2M1 with FP8 E4M3 micro-scales + FP32 tensor scale.

    Two-level scaling:
      1. Tensor-level FP32 scale: S_global = amax(x) / (6.0 * 448.0).
      2. Block-16 micro-scale: s_b = quant_E4M3(amax(block) / (6.0 * S_global)).
         Using `e4m3_scale_mode="ceil"` guarantees |x_i / (S_global * s_b)| <= 6.0 (zero clipping
         for unbiased SR) with <= 12.5% bin-step overhead (vs up to 100% for E8M0).
    """
    x32 = np.asarray(x, dtype=np.float32)
    orig_shape = x32.shape
    tensor_amax = float(np.max(np.abs(x32)))
    if tensor_amax == 0.0:
        return np.zeros_like(x32)

    s_global = np.float32(tensor_amax / (FP4_E2M1_MAX * FP8_E4M3_MAX))

    d = orig_shape[-1]
    pad = (block_size - (d % block_size)) % block_size
    if pad:
        pad_width = [(0, 0)] * (x32.ndim - 1) + [(0, pad)]
        x32 = np.pad(x32, pad_width, mode="constant")

    d_pad = x32.shape[-1]
    blocks = x32.reshape(-1, d_pad // block_size, block_size)
    blk_amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    raw_micro_scale = blk_amax / (np.float32(FP4_E2M1_MAX) * s_global)

    # Quantize micro-scale to exact FP8 E4M3 (avoid 0 division on zero blocks)
    e4m3_micro = quantize_fp8_e4m3_unsigned(raw_micro_scale, mode=e4m3_scale_mode)
    eff_scale = np.where(blk_amax == 0.0, np.float32(1.0), s_global * e4m3_micro)
    # Guard against underflow of tiny non-zero blocks to 0 in E4M3
    eff_scale = np.where((blk_amax > 0.0) & (eff_scale == 0.0), s_global * FP8_E4M3_POS_LEVELS[1], eff_scale)

    scaled = blocks / eff_scale
    if rounding == "rtne":
        q, _ = quantize_fp4_e2m1_rtne(scaled)
    elif rounding == "sr":
        if rng is None:
            rng = np.random.default_rng()
        q, _ = quantize_fp4_e2m1_sr(scaled, rng=rng, prng_bits=prng_bits)
    else:
        raise ValueError(f"Unknown rounding mode: {rounding!r}")

    dequant = (q * eff_scale).reshape(orig_shape[:-1] + (d_pad,))
    if pad:
        dequant = dequant[..., :d]
    return dequant


# ---------------------------------------------------------------------------
# 4. Pathway D: OCP MXFP8 (FP8 E4M3 + Block-32 E8M0) for Selective Fallback
# ---------------------------------------------------------------------------

def quantize_dequantize_mxfp8(
    x: np.ndarray,
    rounding: str = "rtne",
    scale_mode: str = "ceil_max",
    block_size: int = MX_BLOCK_SIZE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Exact OCP MXFP8 (FP8 E4M3 elements + block-32 E8M0 shared scales)."""
    x32 = np.asarray(x, dtype=np.float32)
    orig_shape = x32.shape
    d = orig_shape[-1]
    pad = (block_size - (d % block_size)) % block_size
    if pad:
        pad_width = [(0, 0)] * (x32.ndim - 1) + [(0, pad)]
        x32 = np.pad(x32, pad_width, mode="constant")

    d_pad = x32.shape[-1]
    blocks = x32.reshape(-1, d_pad // block_size, block_size)
    scales, _ = compute_e8m0_scales(
        blocks, scale_mode=scale_mode, elem_max=FP8_E4M3_MAX, elem_emax=FP8_E4M3_EMAX
    )
    scaled = blocks / scales
    q = quantize_fp8_e4m3_signed(scaled, rounding=rounding, rng=rng)
    dequant = (q * scales).reshape(orig_shape[:-1] + (d_pad,))
    if pad:
        dequant = dequant[..., :d]
    return dequant


# ---------------------------------------------------------------------------
# Unified Quantized GEMM Wrappers
# ---------------------------------------------------------------------------

def _apply_online_rht(
    a: np.ndarray,
    bt: np.ndarray,
    use_hadamard: bool,
    hadamard_block_size: int,
    hadamard_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not use_hadamard:
        return a, bt
    k = a.shape[-1]
    hb = min(hadamard_block_size, k)
    while k % hb != 0 and hb > 1:
        hb //= 2
    signs = make_rademacher_signs(k, seed=hadamard_seed)
    return rht(a, signs=signs, block_size=hb), rht(bt, signs=signs, block_size=hb)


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
    """Simulated OCP MXFP4 GEMM: C = A @ B with optional online FWHT along K."""
    a32 = np.asarray(a, dtype=np.float32)
    bt = np.ascontiguousarray(np.asarray(b, dtype=np.float32).T)
    assert a32.shape[-1] == bt.shape[-1]

    a_in, bt_in = _apply_online_rht(a32, bt, use_hadamard, hadamard_block_size, hadamard_seed)
    a_q = quantize_dequantize_mxfp4(a_in, rounding=rounding_a, scale_mode=scale_mode, rng=rng)
    bt_q = quantize_dequantize_mxfp4(bt_in, rounding=rounding_b, scale_mode=scale_mode, rng=rng)
    return a_q @ bt_q.T


def nvfp4_matmul(
    a: np.ndarray,
    b: np.ndarray,
    rounding_a: str = "rtne",
    rounding_b: str = "rtne",
    use_hadamard: bool = False,
    hadamard_block_size: int = 32,
    hadamard_seed: int = 42,
    e4m3_scale_mode: str = "ceil",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulated NVIDIA Blackwell NVFP4 GEMM (block-16 E4M3 + FP32 global scale)."""
    a32 = np.asarray(a, dtype=np.float32)
    bt = np.ascontiguousarray(np.asarray(b, dtype=np.float32).T)
    assert a32.shape[-1] == bt.shape[-1]

    a_in, bt_in = _apply_online_rht(a32, bt, use_hadamard, hadamard_block_size, hadamard_seed)
    a_q = quantize_dequantize_nvfp4(a_in, rounding=rounding_a, e4m3_scale_mode=e4m3_scale_mode, rng=rng)
    bt_q = quantize_dequantize_nvfp4(bt_in, rounding=rounding_b, e4m3_scale_mode=e4m3_scale_mode, rng=rng)
    return a_q @ bt_q.T


def mxfp8_matmul(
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
    """Simulated OCP MXFP8 GEMM (FP8 E4M3 + block-32 E8M0)."""
    a32 = np.asarray(a, dtype=np.float32)
    bt = np.ascontiguousarray(np.asarray(b, dtype=np.float32).T)
    assert a32.shape[-1] == bt.shape[-1]

    a_in, bt_in = _apply_online_rht(a32, bt, use_hadamard, hadamard_block_size, hadamard_seed)
    a_q = quantize_dequantize_mxfp8(a_in, rounding=rounding_a, scale_mode=scale_mode, rng=rng)
    bt_q = quantize_dequantize_mxfp8(bt_in, rounding=rounding_b, scale_mode=scale_mode, rng=rng)
    return a_q @ bt_q.T
