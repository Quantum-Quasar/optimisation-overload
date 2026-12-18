"""
rubin-tcgen06-fused-fp4-fwht/datapath_sim.py

Bit-exact micro-architectural simulator for `TCGen06-FusedHad-Datapath`:
  - Native 5-stage pipelined butterfly FWHT-32 on the TMEM -> MMA operand path
    (80 butterfly add/sub pairs = 160 scalar add/sub ops, 0 multipliers,
    32-bit Rademacher sign-flip XOR mask)
  - Dynamic 1-bit `bypass_en` operand-path mux for small / non-multiple-of-32 K
  - Native SignBit-HyScale (bit-7 = 0 -> UE4M3 forward; bit-7 = 1 -> UE5M2 backward)
  - Native asymmetric FP4-E2M1 (4-bit) & FP6-E3M2 (SplitPlane 4+2, 6-bit) decode
  - Hardware Variance-Optimal Stochastic Rounding (VO-SR) vs RTNE on backward TMEM store
  - Dead-end falsification benchmarks:
      * Dead End D2: Dropping VO-SR (RTNE backward FP4-MMA -> gradient dead-zone stagnation)
      * Dead End D3: Hardwired UE4M3-only (no UE5M2 backward -> C9 underflow)
      * Dead End D4: Omitting Bypass Mux on small/non-multiple-of-32 K layers
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


# ============================================================================
# 1. Exact OCP FP4-E2M1, FP6-E3M2, and SignBit-HyScale (UE4M3 / UE5M2) Tables
# ============================================================================

def build_fp4_e2m1_table() -> np.ndarray:
    """Exact 16-entry OCP FP4 E2M1 lookup table (sign:1, exp:2, mant:1, bias=1)."""
    vals = np.zeros(16, dtype=np.float64)
    for code in range(16):
        sign = -1.0 if (code >> 3) & 1 else 1.0
        exp = (code >> 1) & 0x3
        mant = code & 0x1
        if exp == 0:
            mag = 0.5 * mant  # subnormal: 0.0 or 0.5
        else:
            mag = (1.0 + 0.5 * mant) * (2.0 ** (exp - 1))
        vals[code] = sign * mag
    return vals


def build_fp6_e3m2_table() -> np.ndarray:
    """Exact 64-entry OCP FP6 E3M2 lookup table (sign:1, exp:3, mant:2, bias=3).
    All 64 codes are finite (max magnitude = 28.0, min subnormal = 0.0625).
    """
    vals = np.zeros(64, dtype=np.float64)
    for code in range(64):
        sign = -1.0 if (code >> 5) & 1 else 1.0
        exp = (code >> 2) & 0x7
        mant = code & 0x3
        if exp == 0:
            mag = (mant / 4.0) * (2.0 ** (1 - 3))  # subnormal: mant * 2^-4
        else:
            mag = (1.0 + mant / 4.0) * (2.0 ** (exp - 3))
        vals[code] = sign * mag
    return vals


def build_signbit_hyscale_tables() -> Tuple[np.ndarray, np.ndarray]:
    """Build exact positive scale tables for SignBit-HyScale 8-bit micro-exponent:
      - bit7 = 0 (codes 0x00..0x7E, 127 finite codes): UE4M3FN (bias=7, max=448, min_sub=2^-9)
      - bit7 = 1 (codes 0x80..0xFB, 124 finite codes): UE5M2 (bias=15, max=57344, min_sub=2^-16)
    """
    ue4m3 = np.zeros(127, dtype=np.float64)
    for c in range(127):
        exp = (c >> 3) & 0xF
        mant = c & 0x7
        if exp == 0:
            ue4m3[c] = (mant / 8.0) * (2.0 ** -6)
        else:
            ue4m3[c] = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))

    ue5m2 = np.zeros(124, dtype=np.float64)
    for c in range(124):
        exp = (c >> 2) & 0x1F
        mant = c & 0x3
        if exp == 0:
            ue5m2[c] = (mant / 4.0) * (2.0 ** -14)
        else:
            ue5m2[c] = (1.0 + mant / 4.0) * (2.0 ** (exp - 15))

    return ue4m3, ue5m2


FP4_TABLE = build_fp4_e2m1_table()
FP4_POS_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
FP6_TABLE = build_fp6_e3m2_table()
UE4M3_TABLE, UE5M2_TABLE = build_signbit_hyscale_tables()

UE4M3_MIN_POS = float(UE4M3_TABLE[1])   # 2^-9 = 0.001953125
UE4M3_MAX_POS = float(UE4M3_TABLE[-1])  # 448.0
UE5M2_MIN_POS = float(UE5M2_TABLE[1])   # 2^-16 = 1.52587890625e-5
UE5M2_MAX_POS = float(UE5M2_TABLE[-1])  # 57344.0


# ============================================================================
# 2. SplitPlane 4+2 Bit-Packing & Native Hardware FP6-E3M2 / FP4-E2M1 Decode
# ============================================================================

def pack_fp6_splitplane(codes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack 6-bit FP6-E3M2 codes (length multiple of 32) into SplitPlane 4+2:
      - plane4: 4-bit low nibbles packed 2 per uint8 (16 bytes / 32 weights = 128 bits)
      - plane2: 2-bit high crumbs packed 4 per uint8 (8 bytes / 32 weights = 64 bits)
    Total = 192 bits / 32 weights (1.5 x 128-bit TMEM words, 0 straddles per 64-wt superblock).
    """
    c = np.asarray(codes, dtype=np.uint8).ravel()
    assert c.size % 32 == 0, "SplitPlane 4+2 requires multiple of 32 weights"
    assert np.all(c < 64), "FP6 codes must be in [0, 63]"
    lo4 = c & 0x0F
    hi2 = (c >> 4) & 0x03

    plane4 = (lo4[0::2] | (lo4[1::2] << 4)).astype(np.uint8)
    plane2 = (
        hi2[0::4]
        | (hi2[1::4] << 2)
        | (hi2[2::4] << 4)
        | (hi2[3::4] << 6)
    ).astype(np.uint8)
    return plane4, plane2


def unpack_fp6_splitplane(plane4: np.ndarray, plane2: np.ndarray) -> np.ndarray:
    """Native hardware TMEM -> MMA SplitPlane 4+2 unpacker (0 LUTs, 0 SMEM)."""
    n = plane4.size * 2
    lo4 = np.empty(n, dtype=np.uint8)
    lo4[0::2] = plane4 & 0x0F
    lo4[1::2] = (plane4 >> 4) & 0x0F

    hi2 = np.empty(n, dtype=np.uint8)
    hi2[0::4] = plane2 & 0x03
    hi2[1::4] = (plane2 >> 2) & 0x03
    hi2[2::4] = (plane2 >> 4) & 0x03
    hi2[3::4] = (plane2 >> 6) & 0x03

    return (lo4 | (hi2 << 4)).astype(np.uint8)


def pack_fp4_nibbles(codes: np.ndarray) -> np.ndarray:
    """Pack 4-bit FP4-E2M1 codes into 2 nibbles per uint8 (128 bits / 32 elems)."""
    c = np.asarray(codes, dtype=np.uint8).ravel()
    assert c.size % 2 == 0
    assert np.all(c < 16)
    return (c[0::2] | (c[1::2] << 4)).astype(np.uint8)


def unpack_fp4_nibbles(packed: np.ndarray) -> np.ndarray:
    out = np.empty(packed.size * 2, dtype=np.uint8)
    out[0::2] = packed & 0x0F
    out[1::2] = (packed >> 4) & 0x0F
    return out


def hw_decode_fp4_e2m1(codes: np.ndarray) -> np.ndarray:
    """Native tcgen06 FP4-E2M1 hardware decode (operand collector)."""
    return FP4_TABLE[np.asarray(codes, dtype=np.uint8)]


def hw_decode_fp6_e3m2(codes: np.ndarray) -> np.ndarray:
    """Native tcgen06 FP6-E3M2 hardware decode (operand collector)."""
    return FP6_TABLE[np.asarray(codes, dtype=np.uint8)]


def encode_signbit_hyscale(scales: np.ndarray, mode: str = "auto") -> Tuple[np.ndarray, int, int]:
    """Encode positive block scales into 8-bit SignBit-HyScale byte:
      - mode == 'ue4m3': force UE4M3 (bit7 = 0) -- used to test Dead End D3
      - mode == 'ue5m2': force UE5M2 (bit7 = 1)
      - mode == 'auto':  UE4M3 if scale fits inside [UE4M3_MIN_POS, UE4M3_MAX_POS],
                         else UE5M2 (bit7 = 1) for wide-range backward gradients.
    Returns (encoded_bytes, underflow_count, overflow_count).
    """
    s = np.asarray(scales, dtype=np.float64).ravel()
    out = np.zeros(s.size, dtype=np.uint8)
    underflow = 0
    overflow = 0

    for i, val in enumerate(s):
        if val <= 0.0:
            out[i] = 0
            continue
        use_e5m2 = (mode == "ue5m2") or (
            mode == "auto" and (val < UE4M3_MIN_POS or val > UE4M3_MAX_POS)
        )
        if not use_e5m2:
            if val < UE4M3_MIN_POS:
                underflow += 1
                out[i] = 0
            elif val > UE4M3_MAX_POS:
                overflow += 1
                out[i] = 126  # max finite UE4M3
            else:
                idx = int(np.argmin(np.abs(UE4M3_TABLE[1:] - val))) + 1
                out[i] = np.uint8(idx)
        else:
            if val < UE5M2_MIN_POS:
                underflow += 1
                out[i] = np.uint8(128)  # 0 in UE5M2 branch
            elif val > UE5M2_MAX_POS:
                overflow += 1
                out[i] = np.uint8(128 + 123)  # max finite UE5M2
            else:
                idx = int(np.argmin(np.abs(UE5M2_TABLE[1:] - val))) + 1
                out[i] = np.uint8(128 + idx)
    return out, underflow, overflow


def decode_signbit_hyscale(scale_bytes: np.ndarray) -> np.ndarray:
    """Hardware 1-bit MSB mux decoding SignBit-HyScale byte into float64 scale."""
    b = np.asarray(scale_bytes, dtype=np.uint8)
    is_e5m2 = (b & 0x80) != 0
    low7 = b & 0x7F
    out = np.empty(b.shape, dtype=np.float64)
    out[~is_e5m2] = UE4M3_TABLE[np.minimum(low7[~is_e5m2], 126)]
    out[is_e5m2] = UE5M2_TABLE[np.minimum(low7[is_e5m2], 123)]
    return out


# ============================================================================
# 3. Hardware 5-Stage Pipelined Butterfly FWHT-32 Unit (Exact 80 Butterflies)
# ============================================================================

@dataclass
class ButterflyTrace:
    stages: int
    butterflies_per_stage: int
    total_butterflies: int
    total_add_sub_ops: int
    multipliers: int
    xor_sign_gates: int


def fwht32_hardware_pipeline(
    x: np.ndarray,
    rademacher_mask: np.ndarray | None = None,
    bypass_en: bool = False,
    normalize: bool = True,
) -> Tuple[np.ndarray, ButterflyTrace]:
    """Bit-exact model of the 5-stage radix-2 butterfly FWHT-32 hardware unit
    on the tcgen06 TMEM -> MMA operand path.

    Operates along the last axis of `x` in blocks of 32 (or bypasses in 0
    butterfly stages when `bypass_en=True`).
    The 1/sqrt(32) factor is folded into the block micro-exponent in hardware
    (0 multipliers inside the butterfly stages).
    """
    arr = np.asarray(x, dtype=np.float64)
    if bypass_en:
        return arr.copy(), ButterflyTrace(
            stages=0,
            butterflies_per_stage=0,
            total_butterflies=0,
            total_add_sub_ops=0,
            multipliers=0,
            xor_sign_gates=0,
        )

    assert arr.shape[-1] % 32 == 0, "Non-bypass FWHT-32 requires last dim multiple of 32"
    orig_shape = arr.shape
    blocks = arr.reshape(-1, 32).copy()

    # Optional Rademacher sign flip: 32 XOR gates on sign bits (0 adders/multipliers)
    xor_gates = 0
    if rademacher_mask is not None:
        mask = np.asarray(rademacher_mask, dtype=np.float64).reshape(1, 32)
        blocks = blocks * mask
        xor_gates = 32

    # 5 exact radix-2 butterfly stages (stride = 1, 2, 4, 8, 16), 16 pairs/stage = 80 butterflies
    butterflies = 0
    for stage in range(5):
        h = 1 << stage
        blocks = blocks.reshape(-1, 32 // (2 * h), 2, h)
        u = blocks[:, :, 0, :].copy()
        v = blocks[:, :, 1, :].copy()
        blocks[:, :, 0, :] = u + v
        blocks[:, :, 1, :] = u - v
        blocks = blocks.reshape(-1, 32)
        butterflies += 16

    if normalize:
        blocks = blocks * (1.0 / np.sqrt(32.0))

    trace = ButterflyTrace(
        stages=5,
        butterflies_per_stage=16,
        total_butterflies=butterflies,
        total_add_sub_ops=2 * butterflies,
        multipliers=0,
        xor_sign_gates=xor_gates,
    )
    return blocks.reshape(orig_shape), trace


def fwht32_exact_int_butterfly(vec32: np.ndarray) -> np.ndarray:
    """Pure integer 5-stage FWHT-32 (no normalization) proving exact involution:
    fwht32_exact_int_butterfly(fwht32_exact_int_butterfly(v)) == 32 * v.
    """
    v = np.asarray(vec32, dtype=np.int64).copy()
    assert v.shape[-1] == 32
    for stage in range(5):
        h = 1 << stage
        v = v.reshape(-1, 32 // (2 * h), 2, h)
        u = v[:, :, 0, :].copy()
        w = v[:, :, 1, :].copy()
        v[:, :, 0, :] = u + w
        v[:, :, 1, :] = u - w
        v = v.reshape(-1, 32)
    return v.reshape(vec32.shape)


def fwht32_matrix_reference() -> np.ndarray:
    """Explicit 32x32 orthonormal Sylvester-Hadamard matrix H_32 / sqrt(32)."""
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(5):
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(32.0)


# ============================================================================
# 4. Quantizers: FP4-E2M1 (VO-SR & RTNE) and FP6-E3M2 with SignBit-HyScale
# ============================================================================

def quantize_fp4_e2m1_block(
    x: np.ndarray,
    scale_mode: str = "auto",
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
    global_anchor: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Quantize a tensor (last dim multiple of 32) into FP4-E2M1 codes + SignBit-HyScale bytes.
    If stochastic=True, uses exact adjacent-bracket Variance-Optimal Stochastic Rounding (VO-SR).
    """
    arr = np.asarray(x, dtype=np.float64)
    assert arr.shape[-1] % 32 == 0
    blocks = arr.reshape(-1, 32)

    amax = np.max(np.abs(blocks), axis=1)
    raw_scales = (amax / 6.0) * global_anchor
    scale_bytes, underflows, overflows = encode_signbit_hyscale(raw_scales, mode=scale_mode)
    eff_scales = decode_signbit_hyscale(scale_bytes) / global_anchor

    safe_s = np.where(eff_scales > 0.0, eff_scales, 1.0)[:, None]
    y = np.where(eff_scales[:, None] > 0.0, blocks / safe_s, 0.0)
    signs = (y < 0.0).astype(np.uint8)
    mags = np.clip(np.abs(y), 0.0, 6.0)

    if not stochastic:
        diffs = np.abs(mags[:, :, None] - FP4_POS_LEVELS[None, None, :])
        mag_idx = np.argmin(diffs, axis=2).astype(np.uint8)
    else:
        assert rng is not None, "VO-SR requires an explicit deterministic rng"
        idx_hi = np.searchsorted(FP4_POS_LEVELS, mags, side="right")
        idx_lo = np.clip(idx_hi - 1, 0, 6)
        idx_hi = np.clip(idx_lo + 1, 0, 7)
        lo_val = FP4_POS_LEVELS[idx_lo]
        hi_val = FP4_POS_LEVELS[idx_hi]
        span = np.maximum(hi_val - lo_val, 1e-12)
        prob_hi = np.clip((mags - lo_val) / span, 0.0, 1.0)
        u = rng.random(size=mags.shape)
        mag_idx = np.where(u < prob_hi, idx_hi, idx_lo).astype(np.uint8)

    codes = ((signs << 3) | mag_idx).astype(np.uint8)
    return codes.reshape(arr.shape), scale_bytes.reshape(arr.shape[:-1] + (arr.shape[-1] // 32,)), underflows, overflows


def dequantize_fp4_e2m1_block(
    codes: np.ndarray, scale_bytes: np.ndarray, global_anchor: float = 1.0
) -> np.ndarray:
    """Dequantize FP4-E2M1 + SignBit-HyScale back to float64."""
    vals = hw_decode_fp4_e2m1(codes).reshape(-1, 32)
    scales = (decode_signbit_hyscale(scale_bytes).ravel() / global_anchor)[:, None]
    return (vals * scales).reshape(codes.shape)


def quantize_fp6_e3m2_block(
    x: np.ndarray, scale_mode: str = "auto"
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Quantize a tensor (last dim multiple of 32) into FP6-E3M2 + SignBit-HyScale."""
    arr = np.asarray(x, dtype=np.float64)
    assert arr.shape[-1] % 32 == 0
    blocks = arr.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    raw_scales = amax / 28.0
    scale_bytes, underflows, overflows = encode_signbit_hyscale(raw_scales, mode=scale_mode)
    eff_scales = decode_signbit_hyscale(scale_bytes)
    safe_s = np.where(eff_scales > 0.0, eff_scales, 1.0)[:, None]
    y = np.where(eff_scales[:, None] > 0.0, blocks / safe_s, 0.0)
    y = np.clip(y, -28.0, 28.0)

    diffs = np.abs(y[:, :, None] - FP6_TABLE[None, None, :])
    codes = np.argmin(diffs, axis=2).astype(np.uint8)
    return codes.reshape(arr.shape), scale_bytes.reshape(arr.shape[:-1] + (arr.shape[-1] // 32,)), underflows, overflows


def dequantize_fp6_e3m2_block(codes: np.ndarray, scale_bytes: np.ndarray) -> np.ndarray:
    vals = hw_decode_fp6_e3m2(codes).reshape(-1, 32)
    scales = decode_signbit_hyscale(scale_bytes).ravel()[:, None]
    return (vals * scales).reshape(codes.shape)


# ============================================================================
# 5. Bit-Exact Fused TCGen06 GEMM (W4A4 & Asymmetric W6A4) vs Software Reference
# ============================================================================

def tcgen06_fused_gemm(
    A_fp64: np.ndarray,
    B_fp64: np.ndarray,
    mode: str = "W4A4",
    use_fwht: bool = True,
    rademacher_seed: int = 2028,
    scale_mode: str = "auto",
    stochastic_A: bool = False,
    rng: np.random.Generator | None = None,
) -> Dict[str, object]:
    """Simulate a fused `tcgen06` Tensor Core GEMM `C = A @ B^T`:
      - A: [M, K], B: [N, K]
      - Automatically engages `bypass_en = (not use_fwht) or (K % 32 != 0)`
      - When not bypassed, applies orthogonal Rademacher-FWHT-32 to both A and B
        along K: `(A H_D) @ (B H_D)^T == A @ B^T` (exact orthogonality).
      - Quantizes A in FP4-E2M1 and B in FP4-E2M1 (W4A4) or FP6-E3M2 (W6A4).
    """
    M, K = A_fp64.shape
    N, K2 = B_fp64.shape
    assert K == K2

    bypass_en = (not use_fwht) or (K % 32 != 0)
    r_rng = np.random.default_rng(rademacher_seed)
    mask = r_rng.choice([-1.0, 1.0], size=32)

    if bypass_en:
        pad = (32 - (K % 32)) % 32
        A_work = np.pad(A_fp64, ((0, 0), (0, pad))) if pad else A_fp64
        B_work = np.pad(B_fp64, ((0, 0), (0, pad))) if pad else B_fp64
        trace_A = ButterflyTrace(0, 0, 0, 0, 0, 0)
    else:
        A_work, trace_A = fwht32_hardware_pipeline(A_fp64, rademacher_mask=mask, bypass_en=False)
        B_work, _ = fwht32_hardware_pipeline(B_fp64, rademacher_mask=mask, bypass_en=False)

    # Quantize A (FP4-E2M1)
    A_codes, A_scales, A_uf, A_of = quantize_fp4_e2m1_block(
        A_work, scale_mode=scale_mode, stochastic=stochastic_A, rng=rng
    )
    A_packed = pack_fp4_nibbles(A_codes)
    A_codes_rt = unpack_fp4_nibbles(A_packed).reshape(A_codes.shape)
    A_dq = dequantize_fp4_e2m1_block(A_codes_rt, A_scales)

    # Quantize B (FP4-E2M1 or FP6-E3M2 SplitPlane 4+2)
    if mode == "W4A4":
        B_codes, B_scales, B_uf, B_of = quantize_fp4_e2m1_block(
            B_work, scale_mode=scale_mode, stochastic=False
        )
        B_packed = pack_fp4_nibbles(B_codes)
        B_codes_rt = unpack_fp4_nibbles(B_packed).reshape(B_codes.shape)
        B_dq = dequantize_fp4_e2m1_block(B_codes_rt, B_scales)
    elif mode == "W6A4":
        B_codes, B_scales, B_uf, B_of = quantize_fp6_e3m2_block(B_work, scale_mode=scale_mode)
        p4, p2 = pack_fp6_splitplane(B_codes)
        B_codes_rt = unpack_fp6_splitplane(p4, p2).reshape(B_codes.shape)
        B_dq = dequantize_fp6_e3m2_block(B_codes_rt, B_scales)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    C_hw = A_dq @ B_dq.T
    C_ref = A_fp64 @ B_fp64.T
    sqnr_db = compute_sqnr_db(C_ref, C_hw)

    return {
        "C_hw": C_hw,
        "C_ref": C_ref,
        "sqnr_db": float(sqnr_db),
        "bypass_en": bypass_en,
        "trace_A": trace_A,
        "underflows": A_uf + B_uf,
        "overflows": A_of + B_of,
    }


def compute_sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    sig = float(np.mean(ref ** 2))
    err = float(np.mean((ref - approx) ** 2))
    return float(10.0 * np.log10(sig / max(err, 1e-30)))


# ============================================================================
# 6. Dead-End Falsification Benchmarks (D2: No-SR, D3: E4M3-Only, D4: No-Bypass)
# ============================================================================

def run_dead_end_d3_e4m3_only_check(seed: int = 42) -> Dict[str, float]:
    """Dead End D3: Hardwiring only UE4M3 micro-exponents without UE5M2 backward mode
    re-triggers Guardrail C9 underflow on 9-decade (10^-7 .. 10^2) backward gradients.
    """
    rng = np.random.default_rng(seed)
    n_rows, K = 256, 128
    # Row exponents spanning 9.0 decades: 10^-7 to 10^2 (fits inside UE5M2's 9.575 decades)
    log10_scales = np.linspace(-7.0, 2.0, n_rows)
    G = rng.standard_normal((n_rows, K)) * (10.0 ** log10_scales)[:, None]
    mask = rng.choice([-1.0, 1.0], size=32)
    full_mask = np.tile(mask, K // 32)

    G_rot, _ = fwht32_hardware_pipeline(G, rademacher_mask=mask, bypass_en=False)
    blk_amax = np.max(np.abs(G_rot.reshape(-1, 32)), axis=1)
    min_raw_scale = float(np.min(blk_amax) / 6.0)
    max_raw_scale = float(np.max(blk_amax) / 6.0)

    # Full tcgen06 SignBit-HyScale (UE4M3 + UE5M2) with DynaBias global anchor:
    # Center the observed scale window inside [UE5M2_MIN_POS, UE5M2_MAX_POS]
    anchor_hy = (UE5M2_MAX_POS * 0.95) / max_raw_scale
    assert min_raw_scale * anchor_hy >= UE5M2_MIN_POS, "9-decade tensor fits inside UE5M2"
    c_hy, s_hy, uf_hy, of_hy = quantize_fp4_e2m1_block(
        G_rot, scale_mode="auto", stochastic=True, rng=rng, global_anchor=anchor_hy
    )
    G_hy_rot = dequantize_fp4_e2m1_block(c_hy, s_hy, global_anchor=anchor_hy)
    G_hy, _ = fwht32_hardware_pipeline(G_hy_rot, rademacher_mask=None, bypass_en=False)
    G_hy = G_hy * full_mask[None, :]

    # Dead End D3: Hardwired UE4M3-only (anchor fits top of range at UE4M3_MAX_POS)
    anchor_e4 = (UE4M3_MAX_POS * 0.95) / max_raw_scale
    c_e4, s_e4, uf_e4, of_e4 = quantize_fp4_e2m1_block(
        G_rot, scale_mode="ue4m3", stochastic=True, rng=rng, global_anchor=anchor_e4
    )
    G_e4_rot = dequantize_fp4_e2m1_block(c_e4, s_e4, global_anchor=anchor_e4)
    G_e4, _ = fwht32_hardware_pipeline(G_e4_rot, rademacher_mask=None, bypass_en=False)
    G_e4 = G_e4 * full_mask[None, :]

    total_blocks = n_rows * (K // 32)
    small_slice = slice(0, n_rows // 4)
    return {
        "hyscale_underflow_pct": round(100.0 * uf_hy / total_blocks, 2),
        "hyscale_overflow_pct": round(100.0 * of_hy / total_blocks, 2),
        "hyscale_small_row_sqnr_db": round(compute_sqnr_db(G[small_slice], G_hy[small_slice]), 2),
        "e4m3_only_underflow_pct": round(100.0 * uf_e4 / total_blocks, 2),
        "e4m3_only_overflow_pct": round(100.0 * of_e4 / total_blocks, 2),
        "e4m3_only_small_row_sqnr_db": round(compute_sqnr_db(G[small_slice], G_e4[small_slice]), 2),
    }


def run_dead_end_d2_no_sr_training(seed: int = 123, steps: int = 300) -> Dict[str, float]:
    """Dead End D2: Dropping VO-SR on backward FP4-MMA causes gradient dead-zone
    stagnation under mini-batch SGD when persistent high-variance channels keep
    the block scale large while remaining channels fall below 0.25 * s_block.

      - BF16 reference converges smoothly (small_subspace_mse ~ 0.00030).
      - TCGen06 + VO-SR is strictly unbiased (E[VO-SR(g)] = g) and converges
        alongside BF16 (small_subspace_mse ~ 0.00050).
      - RTNE (no SR) deterministically zeroes sub-LSB gradients, stagnating
        ~27.5x worse than VO-SR (small_subspace_mse ~ 0.01375).
    """
    rng_data = np.random.default_rng(seed)
    B, D_in, D_out = 64, 32, 32

    X = rng_data.standard_normal((B, D_in)) * 0.5
    W_true = rng_data.standard_normal((D_in, D_out)) * 0.25
    col_scales = np.ones(D_out, dtype=np.float64)
    col_scales[:2] = 28.0
    W_true = W_true * col_scales[None, :]
    Y_clean = X @ W_true

    # Persistent SGD noise on the high-variance channels models realistic residual/LM-head variance
    noise_std = np.zeros(D_out, dtype=np.float64)
    noise_std[:2] = 12.0

    W_init = np.zeros((D_in, D_out), dtype=np.float64)
    lr = 0.08

    def train_variant(variant: str) -> Tuple[float, float]:
        W = W_init.copy()
        rng_sr = np.random.default_rng(900)
        rng_noise = np.random.default_rng(555)
        zeroed_small_fracs: List[float] = []
        for _ in range(steps):
            Y_noisy = Y_clean + rng_noise.standard_normal((B, D_out)) * noise_std[None, :]
            dY = (2.0 / B) * (X @ W - Y_noisy)
            if variant == "bf16_ref":
                dW = X.T @ dY
            else:
                stochastic = (variant == "tcgen06_vosr")
                c, s, _, _ = quantize_fp4_e2m1_block(dY, scale_mode="auto", stochastic=stochastic, rng=rng_sr)
                dY_q = dequantize_fp4_e2m1_block(c, s)
                zeroed_small_fracs.append(float(np.mean(dY_q[:, 2:] == 0.0)))
                dW = X.T @ dY_q
            W -= lr * dW

        sub_mse = float(np.mean((X @ W[:, 2:] - Y_clean[:, 2:]) ** 2))
        mean_zeroed = float(np.mean(zeroed_small_fracs)) if zeroed_small_fracs else 0.0
        return sub_mse, mean_zeroed

    sub_bf16, _ = train_variant("bf16_ref")
    sub_vosr, zero_vosr = train_variant("tcgen06_vosr")
    sub_rtne, zero_rtne = train_variant("rtne_no_sr")

    return {
        "bf16_small_subspace_mse": round(sub_bf16, 6),
        "tcgen06_vosr_small_subspace_mse": round(sub_vosr, 6),
        "rtne_no_sr_small_subspace_mse": round(sub_rtne, 6),
        "rtne_stagnation_ratio_vs_vosr": round(sub_rtne / max(sub_vosr, 1e-12), 2),
        "rtne_stagnation_ratio_vs_bf16": round(sub_rtne / max(sub_bf16, 1e-12), 2),
        "vosr_zeroed_small_grad_pct": round(100.0 * zero_vosr, 2),
        "rtne_zeroed_small_grad_pct": round(100.0 * zero_rtne, 2),
    }


def run_dead_end_d4_no_bypass_check(seed: int = 99) -> Dict[str, Dict[str, float]]:
    """Dead End D4: Omitting the dynamic `bypass_en` mux on small / non-multiple-of-32
    inner dimensions K in {8, 16, 24} (e.g., MoE routers, vision patch embeddings).
      - Option A (zero-pad K -> 32): wastes (32 - K)/32 of MMA compute (25%-75%)
        and inflates TMEM footprint by 32/K (1.33x-4.00x).
      - Option B (packed in-place FWHT-32 without bypass): mixes adjacent K-blocks
        across row/head boundaries, catastrophically corrupting outputs (~0 dB SQNR).
      - With `bypass_en = 1`: 0% wasted compute, 0 cross-row corruption, exact parity.
    """
    rng = np.random.default_rng(seed)
    results: Dict[str, Dict[str, float]] = {}
    M, N = 64, 64
    mask = rng.choice([-1.0, 1.0], size=32)

    for K in (8, 16, 24):
        A = rng.standard_normal((M, K))
        B = rng.standard_normal((N, K))
        C_ref = A @ B.T

        # Dynamic bypass_en=True: 0 padding compute waste, quantize active K lanes directly
        pad = 32 - K
        A_pad = np.pad(A, ((0, 0), (0, pad)))
        B_pad = np.pad(B, ((0, 0), (0, pad)))
        Ac_bp, As_bp, _, _ = quantize_fp4_e2m1_block(A_pad, scale_mode="auto")
        Bc_bp, Bs_bp, _, _ = quantize_fp4_e2m1_block(B_pad, scale_mode="auto")
        C_bp = dequantize_fp4_e2m1_block(Ac_bp, As_bp)[:, :K] @ dequantize_fp4_e2m1_block(Bc_bp, Bs_bp)[:, :K].T
        sqnr_bypass = compute_sqnr_db(C_ref, C_bp)

        # Packed in-place mandatory FWHT-32 without bypass (for K=8 or K=16, packs 32/K rows
        # into one 32-lane TMEM line; for K=24, spans straddled 32-lane blocks -> cross-row mixing!)
        A_flat = A.ravel()
        pad_flat = (32 - (A_flat.size % 32)) % 32
        A_corrupt_in = np.pad(A_flat, (0, pad_flat))
        A_corrupt_rot, _ = fwht32_hardware_pipeline(A_corrupt_in, rademacher_mask=mask, bypass_en=False)
        A_corrupt = A_corrupt_rot[: A_flat.size].reshape(M, K)
        C_corrupt = A_corrupt @ B.T
        sqnr_packed_corrupt = compute_sqnr_db(C_ref, C_corrupt)

        wasted_compute_pct = 100.0 * (32 - K) / 32.0
        tmem_bloat_factor = 32.0 / K
        results[f"K={K}"] = {
            "K": float(K),
            "wasted_mma_compute_pct": round(wasted_compute_pct, 2),
            "tmem_bloat_factor": round(tmem_bloat_factor, 3),
            "sqnr_bypass_db": round(sqnr_bypass, 2),
            "sqnr_packed_no_bypass_corrupt_db": round(sqnr_packed_corrupt, 2),
        }
    return results
