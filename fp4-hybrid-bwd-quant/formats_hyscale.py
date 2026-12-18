"""Bit-exact FP4 E2M1, SignBit-HyScale (UE4M3/UE5M2), DynaBias, Dual-Axis FWHT,
and Variance-Optimal Stochastic Rounding simulators.

Hardware-native bit budgets:
  - SignBit-HyScale-FP4 (B=16): 4 + 8/16 = 4.50 bits/element (identical to NVFP4)
  - SignBit-HyScale-FP4 (B=32): 4 + 8/32 = 4.25 bits/element (identical to MXFP4)
  - Bit 7 (unused sign bit of positive 8-bit FP8 scale) selects format per block:
      bit7 == 0 -> UE4M3 (7-bit positive E4M3FN, 3 mantissa bits, [2^-9, 448.0])
      bit7 == 1 -> UE5M2 (7-bit positive E5M2,   2 mantissa bits, [2^-16, 57344.0])
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

# ---------------------------------------------------------------------------
# FP4 E2M1 (OCP MX v1.0: 1s 2e 1m, bias=1, no Inf/NaN, max=6.0)
# ---------------------------------------------------------------------------

FP4_POS_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
FP4_MAX = 6.0
FP4_DECODE_LUT = np.concatenate([FP4_POS_VALS, -FP4_POS_VALS])


def encode_fp4_rtne(x: np.ndarray) -> np.ndarray:
    """Bit-exact RTNE (round-to-nearest-ties-to-even) encoder to 4-bit codes (uint8)."""
    arr = np.asarray(x, dtype=np.float64)
    shape = arr.shape
    flat = arr.ravel()
    sign_bit = np.signbit(flat).astype(np.uint8)
    ax = np.abs(flat)

    hi = np.searchsorted(FP4_POS_VALS, ax, side="left")
    hi = np.minimum(hi, 7)
    lo = np.maximum(hi - 1, 0)

    d_lo = ax - FP4_POS_VALS[lo]
    d_hi = FP4_POS_VALS[hi] - ax
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
    mag = np.where(choose_hi, hi, lo).astype(np.uint8)
    mag = np.where(ax >= FP4_MAX, np.uint8(7), mag)
    return ((sign_bit << 3) | mag).reshape(shape)


def encode_fp4_sr(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Variance-Optimal Stochastic Rounding (VO-SR) encoder to 4-bit codes (uint8).

    For |x| in [q_k, q_{k+1}], rounds to q_{k+1} with probability
    (|x| - q_k) / (q_{k+1} - q_k), uniquely minimizing variance among all
    unbiased grid quantizers.
    """
    arr = np.asarray(x, dtype=np.float64)
    shape = arr.shape
    flat = arr.ravel()
    sign_bit = np.signbit(flat).astype(np.uint8)
    ax = np.clip(np.abs(flat), 0.0, FP4_MAX)

    hi = np.searchsorted(FP4_POS_VALS, ax, side="left")
    hi = np.minimum(hi, 7)
    lo = np.maximum(hi - 1, 0)

    q_lo = FP4_POS_VALS[lo]
    q_hi = FP4_POS_VALS[hi]
    width = q_hi - q_lo

    u = rng.random(flat.shape)
    round_up = (width > 0.0) & (u * width < (ax - q_lo))
    mag = np.where(round_up, hi, lo).astype(np.uint8)
    return ((sign_bit << 3) | mag).reshape(shape)


def decode_fp4(codes: np.ndarray) -> np.ndarray:
    """Bit-exact decoder from uint8 FP4 codes to float64."""
    return FP4_DECODE_LUT[np.asarray(codes, dtype=np.uint8) & 0x0F]


# ---------------------------------------------------------------------------
# Positive 7-bit Scale Tables: UE4M3 (bit7=0) and UE5M2 (bit7=1) + E8M0
# ---------------------------------------------------------------------------

def _build_ue4m3_lut() -> np.ndarray:
    lut = np.empty(128, dtype=np.float64)
    for c in range(128):
        exp = (c >> 3) & 0x0F
        mant = c & 0x07
        if exp == 15 and mant == 7:
            lut[c] = np.nan
        elif exp == 0:
            lut[c] = (2.0 ** -6) * (mant / 8.0)
        else:
            lut[c] = (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
    return lut


def _build_ue5m2_lut() -> np.ndarray:
    lut = np.empty(128, dtype=np.float64)
    for c in range(128):
        exp = (c >> 2) & 0x1F
        mant = c & 0x03
        if exp == 31:
            lut[c] = np.inf if mant == 0 else np.nan
        elif exp == 0:
            lut[c] = (2.0 ** -14) * (mant / 4.0)
        else:
            lut[c] = (2.0 ** (exp - 15)) * (1.0 + mant / 4.0)
    return lut


UE4M3_LUT = _build_ue4m3_lut()
UE4M3_FINITE = UE4M3_LUT[:127]  # codes 0..126, max = 448.0, min_sub = 2^-9
UE4M3_MAX = float(UE4M3_FINITE[-1])          # 448.0
UE4M3_MIN_NORMAL = float(2.0 ** -6)          # 0.015625
UE4M3_MIN_SUBNORMAL = float(2.0 ** -9)       # 0.001953125

UE5M2_LUT = _build_ue5m2_lut()
UE5M2_FINITE = UE5M2_LUT[:124]  # codes 0..123, max = 57344.0, min_sub = 2^-16
UE5M2_MAX = float(UE5M2_FINITE[-1])          # 57344.0
UE5M2_MIN_NORMAL = float(2.0 ** -14)         # 6.103515625e-5
UE5M2_MIN_SUBNORMAL = float(2.0 ** -16)      # 1.52587890625e-5

# Combined 256-entry LUT for SignBit-HyScale (bit7=0 -> UE4M3, bit7=1 -> UE5M2)
HYSCALE_DECODE_LUT = np.concatenate([UE4M3_LUT, UE5M2_LUT])

# E8M0 (OCP MX v1.0 power-of-two scale)
E8M0_BIAS = 127


def encode_ue4m3(x: np.ndarray, mode: str = "nearest") -> np.ndarray:
    """Encode non-negative scales to 7-bit UE4M3 codes (0..126)."""
    flat = np.asarray(x, dtype=np.float64).ravel()
    hi = np.searchsorted(UE4M3_FINITE, flat, side="left")
    hi = np.minimum(hi, 126)
    if mode == "ceil":
        codes = np.where(flat <= 0.0, 0, hi).astype(np.uint8)
    elif mode == "nearest":
        lo = np.maximum(hi - 1, 0)
        d_lo = flat - UE4M3_FINITE[lo]
        d_hi = UE4M3_FINITE[hi] - flat
        choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
        codes = np.where(choose_hi, hi, lo).astype(np.uint8)
        codes = np.where(flat >= UE4M3_MAX, np.uint8(126), codes)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return codes.reshape(np.asarray(x).shape)


def encode_ue5m2(x: np.ndarray, mode: str = "nearest") -> np.ndarray:
    """Encode non-negative scales to 7-bit UE5M2 codes (0..123, without bit7)."""
    flat = np.asarray(x, dtype=np.float64).ravel()
    hi = np.searchsorted(UE5M2_FINITE, flat, side="left")
    hi = np.minimum(hi, 123)
    if mode == "ceil":
        codes = np.where(flat <= 0.0, 0, hi).astype(np.uint8)
    elif mode == "nearest":
        lo = np.maximum(hi - 1, 0)
        d_lo = flat - UE5M2_FINITE[lo]
        d_hi = UE5M2_FINITE[hi] - flat
        choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
        codes = np.where(choose_hi, hi, lo).astype(np.uint8)
        codes = np.where(flat >= UE5M2_MAX, np.uint8(123), codes)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return codes.reshape(np.asarray(x).shape)


def encode_signbit_hyscale(scales: np.ndarray, mode: str = "ceil") -> np.ndarray:
    """Encode non-negative normalized block scales into 8-bit SignBit-HyScale codes.

    Selection rule:
      - If scale == 0: 0x00 (UE4M3 zero)
      - If UE4M3_MIN_NORMAL <= scale <= UE4M3_MAX ([2^-6, 448.0]):
          bit7 = 0, payload = UE4M3(scale) (3 mantissa bits)
      - Else (0 < scale < 2^-6 OR scale > 448.0):
          bit7 = 1, payload = UE5M2(scale) (2 mantissa bits, [2^-16, 57344.0])
    """
    arr = np.asarray(scales, dtype=np.float64)
    shape = arr.shape
    flat = arr.ravel()

    use_e4m3 = (flat == 0.0) | ((flat >= UE4M3_MIN_NORMAL) & (flat <= UE4M3_MAX))
    c_e4m3 = encode_ue4m3(flat, mode=mode)
    c_e5m2 = encode_ue5m2(flat, mode=mode) | np.uint8(0x80)
    codes = np.where(use_e4m3, c_e4m3, c_e5m2).astype(np.uint8)
    return codes.reshape(shape)


def decode_signbit_hyscale(codes: np.ndarray) -> np.ndarray:
    """Bit-exact 256-entry LUT decode for SignBit-HyScale uint8 codes."""
    return HYSCALE_DECODE_LUT[np.asarray(codes, dtype=np.uint8)]


def encode_e8m0(scales: np.ndarray, mode: str = "ceil") -> np.ndarray:
    """Encode positive scales into OCP E8M0 uint8 codes (2^(e-127), e in [0, 254])."""
    arr = np.asarray(scales, dtype=np.float64)
    shape = arr.shape
    flat = arr.ravel()
    out = np.zeros(flat.shape, dtype=np.uint8)
    pos = (flat > 0.0) & np.isfinite(flat)
    if np.any(pos):
        log2_s = np.log2(flat[pos])
        if mode == "ceil":
            exp_u = np.ceil(log2_s)
        elif mode == "nearest":
            exp_u = np.round(log2_s)
        else:
            raise ValueError(f"Unknown E8M0 mode: {mode}")
        out[pos] = np.clip(exp_u + E8M0_BIAS, 0, 254).astype(np.uint8)
    return out.reshape(shape)


def decode_e8m0(codes: np.ndarray) -> np.ndarray:
    c = np.asarray(codes, dtype=np.int32)
    return np.ldexp(1.0, c - E8M0_BIAS)


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard Transform (FWHT) + Dual-Axis Rademacher-Hadamard
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def hadamard_matrix(n: int) -> np.ndarray:
    """Orthonormal Walsh-Hadamard matrix H_n of size n x n (n power of 2)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"n must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(n))


def rademacher_hadamard_matrix(n: int, seed: int) -> np.ndarray:
    """Orthonormal randomized Hadamard matrix Q = H_n @ diag(s), Q^T Q = I."""
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=n)
    return hadamard_matrix(n) * signs[None, :]


def block_hadamard_transform(x: np.ndarray, q: np.ndarray, axis: int = -1) -> np.ndarray:
    """Apply orthonormal block transform Q (B x B) along the specified axis."""
    b = q.shape[0]
    arr = np.asarray(x, dtype=np.float64)
    if axis == -1 or axis == arr.ndim - 1:
        n = arr.shape[-1]
        if n % b != 0:
            raise ValueError(f"Last dim {n} not divisible by block size {b}")
        reshaped = arr.reshape(*arr.shape[:-1], n // b, b)
        return (reshaped @ q.T).reshape(arr.shape)
    elif axis == 0:
        n = arr.shape[0]
        if n % b != 0:
            raise ValueError(f"First dim {n} not divisible by block size {b}")
        reshaped = arr.reshape(n // b, b, *arr.shape[1:])
        return np.einsum("kj,ij...->ik...", q, reshaped).reshape(arr.shape)
    else:
        raise ValueError(f"Unsupported axis {axis}")


def dual_axis_hadamard_2d(w: np.ndarray, q_row: np.ndarray, q_col: np.ndarray) -> np.ndarray:
    """Apply 2D dual-axis block Hadamard Q_row @ W @ Q_col^T for fprop/dgrad parity."""
    tmp = block_hadamard_transform(w, q_col, axis=-1)
    return block_hadamard_transform(tmp, q_row, axis=0)


# ---------------------------------------------------------------------------
# Quantization Pipelines (Novel Algorithms + Baselines + Dead Ends)
# ---------------------------------------------------------------------------

@dataclass
class QuantResult:
    dequant: np.ndarray
    scale_underflow_rate: float      # fraction of nonzero blocks whose scale underflows to 0
    scale_overflow_rate: float       # fraction of blocks exceeding format max scale
    elem_underflow_rate: float       # fraction of nonzero elements quantized to exact 0
    e4m3_block_fraction: float       # fraction of blocks encoded in UE4M3 (vs UE5M2)
    effective_bits_per_elem: float   # exact hardware bit budget per element
    tensor_scale: float


def compute_dynabias_tensor_scale(block_amax: np.ndarray) -> float:
    """DynaBias optimal tensor anchor scale S_tensor.

    Maximizes UE4M3 residency (3 mantissa bits) on high-energy blocks while
    guaranteeing zero block-scale underflow for any tensor whose block dynamic
    range D_X = max(block_amax) / min_nz(block_amax) <= 57344 / 2^-16 (9.57 decades).
    """
    nz = block_amax[block_amax > 0.0]
    if nz.size == 0:
        return 1.0
    g_max = float(np.max(nz))
    g_min = float(np.min(nz))

    # Float64-safe upper anchor so g_max / (FP4_MAX * s_e4m3_top) <= UE4M3_MAX
    s_e4m3_top = (g_max / (FP4_MAX * UE4M3_MAX)) * (1.0 + 1e-12)
    if (g_min / (FP4_MAX * s_e4m3_top)) >= UE5M2_MIN_SUBNORMAL:
        return s_e4m3_top

    # Shift anchor down so g_min lands >= UE5M2_MIN_NORMAL (2^-14) or UE5M2_MIN_SUBNORMAL (2^-16),
    # clamped below by s_min_floor so g_max never exceeds UE5M2_MAX (57344).
    s_min_floor = (g_max / (FP4_MAX * UE5M2_MAX)) * (1.0 + 1e-12)
    s_for_normal_min = g_min / (FP4_MAX * UE5M2_MIN_NORMAL)
    s_for_sub_min = g_min / (FP4_MAX * UE5M2_MIN_SUBNORMAL)

    if s_for_normal_min >= s_min_floor:
        return min(s_e4m3_top, s_for_normal_min)
    return max(s_min_floor, min(s_e4m3_top, s_for_sub_min))


def quantize_fp4_block(
    x: np.ndarray,
    method: str,
    block_size: int = 16,
    stochastic_rounding: bool = False,
    hadamard_seed: int | None = None,
    global_loss_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> QuantResult:
    """Quantize and dequantize a 2D tensor using FP4 E2M1 + microscaling scheme.

    Supported methods:
      - 'dynabias_hyscale': Novel DynaBias + SignBit-HyScale (UE4M3/UE5M2, 0 extra bits)
                            Uses 'ceil' scale for backward SR (exact unbiasedness) and
                            'nearest' scale for forward RTNE (peak SQNR).
      - 'nvfp4_e4m3':       Baseline NVFP4 (uniform UE4M3 block scales + tensor scale)
      - 'nvfp4_loss_scale': Dead-end NVFP4 with naive global loss scaling factor
      - 'mxfp4_e8m0':       Baseline MXFP4 (OCP E8M0 power-of-two block scales)
      - 'uniform_e5m2':     Dead-end uniform UE5M2 block scales (loses 1 mantissa bit on dense)
    """
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {arr.shape[-1]} must be divisible by block_size {block_size}")

    q_mat = None
    work = arr
    if hadamard_seed is not None:
        q_mat = rademacher_hadamard_matrix(block_size, seed=hadamard_seed)
        work = block_hadamard_transform(work, q_mat, axis=-1)

    blocks = work.reshape(-1, block_size)
    block_amax = np.max(np.abs(blocks), axis=1)
    nz_blocks = block_amax > 0.0
    n_nz_blocks = int(np.sum(nz_blocks))
    scale_mode = "ceil"

    if method == "dynabias_hyscale":
        s_tensor = compute_dynabias_tensor_scale(block_amax)
        req_scale = block_amax / (FP4_MAX * s_tensor)
        uf_mask = nz_blocks & (req_scale < UE5M2_MIN_SUBNORMAL)
        ovf_mask = nz_blocks & (req_scale > UE5M2_MAX)
        codes_s = encode_signbit_hyscale(req_scale, mode=scale_mode)
        codes_s = np.where(uf_mask, np.uint8(0), codes_s)
        q_scales = decode_signbit_hyscale(codes_s) * s_tensor
        e4m3_frac = float(np.mean((codes_s & 0x80) == 0))
        eff_bits = 4.0 + 8.0 / block_size

    elif method == "nvfp4_e4m3":
        g_max = float(np.max(block_amax)) if n_nz_blocks > 0 else 1.0
        s_tensor = (g_max / (FP4_MAX * UE4M3_MAX)) * (1.0 + 1e-12) if g_max > 0 else 1.0
        req_scale = block_amax / (FP4_MAX * s_tensor)
        uf_mask = nz_blocks & (req_scale < UE4M3_MIN_SUBNORMAL)
        ovf_mask = nz_blocks & (req_scale > UE4M3_MAX)
        codes_s = encode_ue4m3(req_scale, mode="nearest")
        q_scales = UE4M3_LUT[codes_s] * s_tensor
        e4m3_frac = 1.0
        eff_bits = 4.0 + 8.0 / block_size

    elif method == "nvfp4_loss_scale":
        g_max = float(np.max(block_amax)) if n_nz_blocks > 0 else 1.0
        s_tensor = ((g_max / (FP4_MAX * UE4M3_MAX)) * (1.0 + 1e-12)) / max(global_loss_scale, 1e-12)
        req_scale = block_amax / (FP4_MAX * s_tensor)
        uf_mask = nz_blocks & (req_scale < UE4M3_MIN_SUBNORMAL)
        ovf_mask = nz_blocks & (req_scale > UE4M3_MAX)
        codes_s = encode_ue4m3(req_scale, mode="nearest")
        q_scales = UE4M3_LUT[codes_s] * s_tensor
        e4m3_frac = 1.0
        eff_bits = 4.0 + 8.0 / block_size

    elif method == "mxfp4_e8m0":
        s_tensor = 1.0
        req_scale = block_amax / FP4_MAX
        uf_mask = nz_blocks & (req_scale < (2.0 ** -127))
        ovf_mask = nz_blocks & (req_scale > (2.0 ** 127))
        codes_s = encode_e8m0(req_scale, mode="ceil")
        q_scales = np.where(nz_blocks, decode_e8m0(codes_s), 0.0)
        e4m3_frac = 0.0
        eff_bits = 4.0 + 8.0 / block_size

    elif method == "uniform_e5m2":
        g_max = float(np.max(block_amax)) if n_nz_blocks > 0 else 1.0
        s_tensor = (g_max / (FP4_MAX * UE5M2_MAX)) * (1.0 + 1e-12) if g_max > 0 else 1.0
        req_scale = block_amax / (FP4_MAX * s_tensor)
        uf_mask = nz_blocks & (req_scale < UE5M2_MIN_SUBNORMAL)
        ovf_mask = nz_blocks & (req_scale > UE5M2_MAX)
        codes_s = encode_ue5m2(req_scale, mode=scale_mode)
        codes_s = np.where(uf_mask, np.uint8(0), codes_s)
        q_scales = UE5M2_LUT[codes_s] * s_tensor
        e4m3_frac = 0.0
        eff_bits = 4.0 + 8.0 / block_size

    else:
        raise ValueError(f"Unknown quantization method: {method}")

    safe_scales = np.where(q_scales > 0.0, q_scales, 1.0)[:, None]
    scaled = np.where(q_scales[:, None] > 0.0, blocks / safe_scales, 0.0)

    if stochastic_rounding:
        if rng is None:
            rng = np.random.default_rng(0)
        q_codes = encode_fp4_sr(scaled, rng)
    else:
        q_codes = encode_fp4_rtne(scaled)

    deq_blocks = decode_fp4(q_codes) * q_scales[:, None]

    nz_elems = np.abs(blocks) > 0.0
    n_nz_elems = int(np.sum(nz_elems))
    elem_uf = float(np.sum(nz_elems & (deq_blocks == 0.0)) / n_nz_elems) if n_nz_elems > 0 else 0.0

    deq = deq_blocks.reshape(work.shape)
    if q_mat is not None:
        deq = block_hadamard_transform(deq, q_mat.T, axis=-1)

    scale_uf_rate = float(np.sum(uf_mask) / n_nz_blocks) if n_nz_blocks > 0 else 0.0
    scale_ovf_rate = float(np.sum(ovf_mask) / n_nz_blocks) if n_nz_blocks > 0 else 0.0

    return QuantResult(
        dequant=deq.reshape(orig_shape),
        scale_underflow_rate=scale_uf_rate,
        scale_overflow_rate=scale_ovf_rate,
        elem_underflow_rate=elem_uf,
        e4m3_block_fraction=e4m3_frac,
        effective_bits_per_elem=eff_bits,
        tensor_scale=float(s_tensor),
    )


def compute_sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    """Signal-to-Quantization-Noise Ratio in decibels."""
    sig = float(np.sum(np.square(ref, dtype=np.float64)))
    err = float(np.sum(np.square(ref - approx, dtype=np.float64)))
    if err == 0.0:
        return float("inf")
    if sig == 0.0:
        return 0.0
    return float(10.0 * np.log10(sig / err))


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    """Simulate exact BF16 (1s 8e 7m, RTNE) by rounding float32 mantissa to 7 bits."""
    f32 = np.asarray(x, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u32_rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return u32_rounded.view(np.float32).astype(np.float64)
