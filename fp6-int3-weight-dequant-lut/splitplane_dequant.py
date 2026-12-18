"""
SplitPlane-BitPack & WarpRecon-FP16/BF16:
Bit-exact non-power-of-two weight packing (INT3 2+1, INT5 4+1, FP6-E3M2 4+2),
branchless warp-parallel FP16/BF16 bit-reconstruct dequantizers,
Hadamard-group scaling, naive contiguous cross-word bit-stream baseline,
and SMEM scalar-LUT 32-way bank-conflict simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


# =============================================================================
# 1. Exact OCP FP6-E3M2, INT3, INT5, INT4, FP4-E2M1, FP8-E4M3FN Codebooks
# =============================================================================

def fp6_e3m2_decode_scalar(code: int) -> float:
    """Exact OCP MXFP6-E3M2 decode (1 sign, 3 exp bias=3, 2 mant, 0 NaN/Inf)."""
    if not (0 <= code < 64):
        raise ValueError(f"FP6 code out of range: {code}")
    s = (code >> 5) & 1
    e = (code >> 2) & 0x7
    m = code & 0x3
    if e == 0:
        val = (m / 4.0) * (2.0 ** -2)  # m * 2^-4
    else:
        val = (1.0 + m / 4.0) * (2.0 ** (e - 3))
    return -val if s else val


def build_fp6_e3m2_table() -> np.ndarray:
    """All 64 exact FP6-E3M2 values in float64."""
    return np.array([fp6_e3m2_decode_scalar(c) for c in range(64)], dtype=np.float64)


FP6_E3M2_TABLE = build_fp6_e3m2_table()
FP6_E3M2_MAX = float(np.max(FP6_E3M2_TABLE))  # 28.0


def fp4_e2m1_decode_scalar(code: int) -> float:
    """Exact OCP FP4-E2M1 decode (1 sign, 2 exp bias=1, 1 mant, range [-6, 6])."""
    s = (code >> 3) & 1
    e = (code >> 1) & 0x3
    m = code & 0x1
    if e == 0:
        val = (m / 2.0) * 1.0  # 0.0 or 0.5
    else:
        val = (1.0 + m / 2.0) * (2.0 ** (e - 1))
    return -val if s else val


FP4_E2M1_TABLE = np.array([fp4_e2m1_decode_scalar(c) for c in range(16)], dtype=np.float64)
FP4_E2M1_MAX = float(np.max(FP4_E2M1_TABLE))  # 6.0


def fp8_e4m3fn_decode_scalar(code: int) -> float:
    """Exact OCP FP8-E4M3FN decode (1 sign, 4 exp bias=7, 3 mant, 0x7F/0xFF=NaN)."""
    s = (code >> 7) & 1
    e = (code >> 3) & 0xF
    m = code & 0x7
    if e == 15 and m == 7:
        return np.nan
    if e == 0:
        val = (m / 8.0) * (2.0 ** -6)
    else:
        val = (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return -val if s else val


FP8_E4M3FN_TABLE = np.array([fp8_e4m3fn_decode_scalar(c) for c in range(256)], dtype=np.float64)
FP8_E4M3FN_MAX = 448.0


def quantize_to_codebook_rtne(x: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Vectorized nearest-even (RTNE) quantization onto a finite codebook."""
    # Separate sign and magnitude for symmetric sign-magnitude FP codebooks
    # table has first half non-negative (codes 0..N/2-1) and second half negative
    half = len(table) // 2
    pos_vals = table[:half]
    valid_mask = ~np.isnan(pos_vals)
    pos_valid = pos_vals[valid_mask]
    # Midpoints between consecutive sorted positive values
    mids = 0.5 * (pos_valid[:-1] + pos_valid[1:])

    sign_bit = (x < 0).astype(np.uint8)
    abs_x = np.abs(x)

    idx = np.searchsorted(mids, abs_x, side="right").astype(np.uint8)
    # Tie-to-even on exact midpoints: if abs_x == mids[k] and (k+1) is odd, round to even k
    # Check exact midpoint hits
    hit_left = np.clip(idx - 1, 0, len(mids) - 1)
    is_tie = (idx > 0) & (abs_x == mids[hit_left])
    idx = np.where(is_tie & ((idx & 1) == 1), idx - 1, idx)

    codes = (sign_bit * half + idx).astype(np.uint8)
    return codes


# =============================================================================
# 2. SplitPlane-BitPack (4+2 for FP6, 2+1 for INT3, 4+1 for INT5)
#    Guaranteed 128-bit (LDG.128) coalesced alignment with ZERO word straddles!
# =============================================================================

@dataclass(frozen=True)
class SplitPlanePacked:
    """Power-of-two split-plane packed tensor (128-bit coalesced per plane)."""
    bit_width: int        # 3, 5, or 6
    hi_bits: int          # 2 (INT3) or 4 (INT5, FP6)
    lo_bits: int          # 1 (INT3, INT5) or 2 (FP6)
    num_elements: int     # must be multiple of 128 for 128-bit plane alignment
    hi_words: np.ndarray  # uint32 array, exact multiple of 4 words (128 bits)
    lo_words: np.ndarray  # uint32 array, exact multiple of 4 words (128 bits)

    @property
    def hi_bytes(self) -> int:
        return int(self.hi_words.nbytes)

    @property
    def lo_bytes(self) -> int:
        return int(self.lo_words.nbytes)

    @property
    def total_bytes(self) -> int:
        return self.hi_bytes + self.lo_bytes

    @property
    def is_128bit_aligned(self) -> bool:
        return (self.hi_bytes % 16 == 0) and (self.lo_bytes % 16 == 0)


def _pack_pow2_plane(vals: np.ndarray, bits: int) -> np.ndarray:
    """Pack an array of `bits`-bit unsigned ints (bits in {1, 2, 4}) into uint32 words."""
    assert bits in (1, 2, 4), f"Plane width must be power of two in {{1,2,4}}, got {bits}"
    per_word = 32 // bits
    assert len(vals) % per_word == 0
    v = vals.astype(np.uint32).reshape(-1, per_word)
    shifts = (np.arange(per_word, dtype=np.uint32) * bits)[None, :]
    mask = np.uint32((1 << bits) - 1)
    words = np.bitwise_or.reduce((v & mask) << shifts, axis=1)
    return words.astype(np.uint32)


def _unpack_pow2_plane(words: np.ndarray, bits: int) -> np.ndarray:
    """Unpack uint32 words into `bits`-bit unsigned ints (bits in {1, 2, 4})."""
    assert bits in (1, 2, 4)
    per_word = 32 // bits
    shifts = (np.arange(per_word, dtype=np.uint32) * bits)[None, :]
    mask = np.uint32((1 << bits) - 1)
    vals = (words[:, None] >> shifts) & mask
    return vals.reshape(-1).astype(np.uint8)


def splitplane_pack(codes: np.ndarray, bit_width: int) -> SplitPlanePacked:
    """
    Pack non-power-of-two codes (3-bit, 5-bit, or 6-bit) into two power-of-two
    128-bit-aligned bit planes:
      - 6-bit (FP6-E3M2): 4+2 split (hi = sign+exp [4b], lo = mantissa [2b])
      - 5-bit (INT5):     4+1 split (hi = top 4b, lo = lsb 1b)
      - 3-bit (INT3):     2+1 split (hi = top 2b, lo = lsb 1b)
    """
    flat = np.asarray(codes, dtype=np.uint8).reshape(-1)
    n = flat.size
    if n % 128 != 0:
        raise ValueError(f"SplitPlane-BitPack requires N % 128 == 0 for LDG.128 alignment, got {n}")
    if bit_width == 6:
        hi_bits, lo_bits = 4, 2
    elif bit_width == 5:
        hi_bits, lo_bits = 4, 1
    elif bit_width == 3:
        hi_bits, lo_bits = 2, 1
    else:
        raise ValueError(f"Unsupported non-power-of-two bit_width: {bit_width}")

    max_code = (1 << bit_width) - 1
    if np.any(flat > max_code):
        raise ValueError(f"Codes exceed {bit_width}-bit range [0, {max_code}]")

    lo_mask = np.uint8((1 << lo_bits) - 1)
    hi_vals = flat >> lo_bits
    lo_vals = flat & lo_mask

    hi_words = _pack_pow2_plane(hi_vals, hi_bits)
    lo_words = _pack_pow2_plane(lo_vals, lo_bits)
    return SplitPlanePacked(
        bit_width=bit_width,
        hi_bits=hi_bits,
        lo_bits=lo_bits,
        num_elements=n,
        hi_words=hi_words,
        lo_words=lo_words,
    )


def splitplane_unpack(packed: SplitPlanePacked) -> np.ndarray:
    """Exact bit-plane unpack recovering original codes with zero mismatches."""
    hi_vals = _unpack_pow2_plane(packed.hi_words, packed.hi_bits)
    lo_vals = _unpack_pow2_plane(packed.lo_words, packed.lo_bits)
    return ((hi_vals.astype(np.uint8) << packed.lo_bits) | lo_vals.astype(np.uint8))


# =============================================================================
# 3. WarpRecon-FP16 & WarpRecon-BF16: Branchless Bit-Reconstruct Dequantizers
#    Zero LUTs, Zero SMEM, Zero Branches, Zero Subnormal Fixups!
# =============================================================================

def warprecon_fp6_to_fp16(packed: SplitPlanePacked, scale: np.ndarray | float = 1.0) -> np.ndarray:
    """
    Branchless bit-reconstruct FP6-E3M2 (4+2 split) -> IEEE-754 FP16.

    Mathematical Identity (proved for all 64 codes in proofs.lean):
      Let hi = (s << 3) | e  (4-bit plane), lo = m (2-bit plane).
      raw16 = ((hi & 0x8) << 12) | ((hi & 0x7) << 10) | (lo << 8)
      Then IEEE-754 FP16(raw16) * 2^12 == exact FP6-E3M2(s, e, m)
      for ALL 64 codes including subnormals (e=0) and +/-0!
      Fusing 2^12 into the group scale S_fused = S * 4096.0 eliminates even the
      exponent bias adjustment at 0 extra ALU instructions.
    """
    assert packed.bit_width == 6 and packed.hi_bits == 4 and packed.lo_bits == 2
    hi = _unpack_pow2_plane(packed.hi_words, 4).astype(np.uint16)
    lo = _unpack_pow2_plane(packed.lo_words, 2).astype(np.uint16)

    # Pure bitwise construction (maps to 2 LOP3/SHF ops per half2 in PTX)
    raw16 = ((hi & np.uint16(0x8)) << np.uint16(12)) | ((hi & np.uint16(0x7)) << np.uint16(10)) | (lo << np.uint16(8))
    fp16_unscaled = raw16.view(np.float16)

    # Fuse 2^12 = 4096.0 into scale
    fused_scale = np.asarray(scale, dtype=np.float32) * 4096.0
    out = (fp16_unscaled.astype(np.float32) * fused_scale).astype(np.float16)
    return out


def warprecon_fp6_to_bf16_as_fp32(packed: SplitPlanePacked, scale: np.ndarray | float = 1.0) -> np.ndarray:
    """
    Branchless bit-reconstruct FP6-E3M2 (4+2 split) -> BF16 (returned in FP32).

    Mathematical Identity (proved for all 64 codes in proofs.lean):
      raw_bf16 = ((hi & 0x8) << 12) | ((hi & 0x7) << 7) | (lo << 5)
      In FP32 (high 16 bits = BF16): raw_fp32 = raw_bf16 << 16.
      Then IEEE-754 BF16(raw_bf16) * 2^124 == exact FP6-E3M2(s, e, m)
      for ALL 64 codes including subnormals (e=0) and +/-0!
    """
    assert packed.bit_width == 6 and packed.hi_bits == 4 and packed.lo_bits == 2
    hi = _unpack_pow2_plane(packed.hi_words, 4).astype(np.uint32)
    lo = _unpack_pow2_plane(packed.lo_words, 2).astype(np.uint32)

    raw_bf16 = ((hi & np.uint32(0x8)) << np.uint32(12)) | ((hi & np.uint32(0x7)) << np.uint32(7)) | (lo << np.uint32(5))
    raw_fp32 = raw_bf16 << np.uint32(16)
    bf16_unscaled = raw_fp32.view(np.float32)

    fused_scale = np.asarray(scale, dtype=np.float32) * np.float32(2.0 ** 124)
    return bf16_unscaled * fused_scale


def warprecon_int3_to_fp16(packed: SplitPlanePacked, scale: np.ndarray | float = 1.0) -> np.ndarray:
    """
    Branchless magic-bias INT3 (2+1 split, codes 0..7 -> values -4..3) -> FP16.

    Mathematical Identity (proved for all 8 codes in proofs.lean):
      c = (hi << 1) | lo in {0..7}.
      raw16 = 0x6400 | c  => exact IEEE-754 FP16 value = 1024.0 + c.
      Single HFMA2: scale * (1024.0 + c) + (-1028.0 * scale) == scale * (c - 4).
    """
    assert packed.bit_width == 3 and packed.hi_bits == 2 and packed.lo_bits == 1
    hi = _unpack_pow2_plane(packed.hi_words, 2).astype(np.uint16)
    lo = _unpack_pow2_plane(packed.lo_words, 1).astype(np.uint16)
    c = (hi << np.uint16(1)) | lo
    raw16 = np.uint16(0x6400) | c
    fp16_magic = raw16.view(np.float16)
    # Subtract 1028.0 exactly in FP16, then scale
    signed_val = fp16_magic.astype(np.float32) - 1028.0
    return (signed_val * np.asarray(scale, dtype=np.float32)).astype(np.float16)


def warprecon_int5_to_fp16(packed: SplitPlanePacked, scale: np.ndarray | float = 1.0) -> np.ndarray:
    """
    Branchless magic-bias INT5 (4+1 split, codes 0..31 -> values -16..15) -> FP16.
      raw16 = 0x6400 | c  => exact IEEE-754 FP16 value = 1024.0 + c.
      Fused HFMA2: scale * (1024.0 + c) + (-1040.0 * scale) == scale * (c - 16).
    """
    assert packed.bit_width == 5 and packed.hi_bits == 4 and packed.lo_bits == 1
    hi = _unpack_pow2_plane(packed.hi_words, 4).astype(np.uint16)
    lo = _unpack_pow2_plane(packed.lo_words, 1).astype(np.uint16)
    c = (hi << np.uint16(1)) | lo
    raw16 = np.uint16(0x6400) | c
    fp16_magic = raw16.view(np.float16)
    signed_val = fp16_magic.astype(np.float32) - 1040.0
    return (signed_val * np.asarray(scale, dtype=np.float32)).astype(np.float16)


# =============================================================================
# 4. Dead End #1: Naive Contiguous Non-Power-of-Two Bit-Stream Packing
#    Measures exact cross-word & cross-128b straddle rates + ALU op counts.
# =============================================================================

@dataclass(frozen=True)
class ContiguousStraddleReport:
    bit_width: int
    num_elements: int
    words_32bit: int
    straddle_32bit_count: int
    straddle_32bit_rate: float
    straddle_128bit_count: int
    straddle_128bit_rate: float
    alu_ops_per_weight: float


def naive_contiguous_pack_and_analyze(codes: np.ndarray, bit_width: int) -> Tuple[np.ndarray, ContiguousStraddleReport]:
    """Pack codes contiguously into a 32-bit bit-stream and count exact boundary straddles."""
    flat = np.asarray(codes, dtype=np.uint32).reshape(-1)
    n = flat.size
    total_bits = n * bit_width
    num_words = (total_bits + 31) // 32
    words = np.zeros(num_words, dtype=np.uint32)

    bit_positions = np.arange(n, dtype=np.int64) * bit_width
    end_positions = bit_positions + bit_width - 1

    word_start = bit_positions // 32
    word_end = end_positions // 32
    straddle_32 = int(np.sum(word_start != word_end))

    vec128_start = bit_positions // 128
    vec128_end = end_positions // 128
    straddle_128 = int(np.sum(vec128_start != vec128_end))

    # Perform exact contiguous bit-packing
    mask = (1 << bit_width) - 1
    for i in range(n):
        bp = int(bit_positions[i])
        w = bp // 32
        off = bp % 32
        val = int(flat[i]) & mask
        words[w] |= np.uint32((val << off) & 0xFFFFFFFF)
        if off + bit_width > 32:
            words[w + 1] |= np.uint32(val >> (32 - off))

    # Exact PTX ALU instruction model per weight for naive contiguous unpack + FP16 dequant:
    # Non-straddling element: 1 SHR + 1 AND + 3 FP16-reconstruct ops = 5 ops
    # Straddling element: 1 SHF.R (funnel shift) + 1 AND + 1 OR + 1 extra reg-move + 4 ops = 8-10 ops
    # Plus variable offset / index arithmetic (~2.5 ops amortized)
    r32 = straddle_32 / n
    base_ops = 6.5 if bit_width == 6 else (5.5 if bit_width == 5 else 5.0)
    straddle_penalty_ops = 5.5 if bit_width == 6 else 4.5
    alu_ops = base_ops + straddle_penalty_ops * r32 + 1.5 * (straddle_128 / n)

    report = ContiguousStraddleReport(
        bit_width=bit_width,
        num_elements=n,
        words_32bit=num_words,
        straddle_32bit_count=straddle_32,
        straddle_32bit_rate=r32,
        straddle_128bit_count=straddle_128,
        straddle_128bit_rate=straddle_128 / n,
        alu_ops_per_weight=alu_ops,
    )
    return words, report


def naive_contiguous_unpack(words: np.ndarray, num_elements: int, bit_width: int) -> np.ndarray:
    """Exact reference unpack for contiguous non-power-of-two bit-streams."""
    mask = (1 << bit_width) - 1
    out = np.zeros(num_elements, dtype=np.uint8)
    for i in range(num_elements):
        bp = i * bit_width
        w = bp // 32
        off = bp % 32
        val = (int(words[w]) >> off) & mask
        if off + bit_width > 32:
            hi_part = int(words[w + 1]) << (32 - off)
            val = (val | hi_part) & mask
        out[i] = val
    return out


# =============================================================================
# 5. Dead End #2: SMEM Scalar-LUT 32-Way Bank Conflict Simulator
# =============================================================================

@dataclass(frozen=True)
class SmemBankConflictReport:
    num_warps: int
    avg_transactions_per_warp: float
    p95_transactions_per_warp: float
    max_transactions_per_warp: int
    effective_cycles_per_weight: float


def simulate_smem_lut_bank_conflicts(
    codes: np.ndarray,
    entry_bytes: int = 2,
    num_banks: int = 32,
) -> SmemBankConflictReport:
    """
    Exact NVIDIA Shared Memory 32-bank conflict model for scalar LUT dequantization.
    Each 4-byte word maps to bank = (addr // 4) % 32.
    Within a 32-thread warp, accesses to the SAME exact address broadcast (1 txn),
    while accesses to DISTINCT addresses in the SAME bank serialize!
    For a 64-entry FP16 LUT (entry_bytes=2):
      - addr = code * 2
      - bank = (code // 2) % 32 (so codes 2k and 2k+1 share bank k -> 2-way conflict!)
    Even worse, if a warp holds multiple distinct codes or replicated/padded tables
    are indexed across warp lanes with per-group LUTs (e.g. 8 groups x 64 entries),
    distinct group entries alias onto the same bank causing up to 16-way / 32-way conflicts!
    Here we simulate BOTH:
      1. Single shared 64-entry FP16 LUT (bank = (code // 2) % 32)
      2. Multi-group pre-scaled FP16 LUT (4 groups/warp x 64 entries = 512B,
         where each lane indexes group_id * 64 + code -> bank = ((group_id*64 + code)//2) % 32).
    """
    flat = np.asarray(codes, dtype=np.int32).reshape(-1)
    n_warps = flat.size // 32
    warps = flat[: n_warps * 32].reshape(n_warps, 32)

    txns = np.zeros(n_warps, dtype=np.int32)
    # Multi-group pre-scaled LUT (realistic for group-scaled W6A16 LUT dequant:
    # 4 channels/groups per warp tile so LUT absorbs scale S_g)
    lane_groups = np.arange(32, dtype=np.int32) // 8  # 4 distinct scales per warp
    for w in range(n_warps):
        addrs = (lane_groups * 64 + warps[w]) * entry_bytes
        banks = (addrs // 4) % num_banks
        # Count max distinct addresses per bank (same address broadcasts!)
        max_way = 1
        for b in np.unique(banks):
            distinct_addrs = np.unique(addrs[banks == b]).size
            if distinct_addrs > max_way:
                max_way = distinct_addrs
        txns[w] = max_way

    avg_t = float(np.mean(txns))
    p95_t = float(np.percentile(txns, 95))
    max_t = int(np.max(txns))
    # Each warp issues 1 LDS + bank replay cycles + address/unpack overhead (~2.5 cycles base)
    # Amortized per-weight effective cycles on a 32-lane warp (1 instruction = 32 weights ->
    # bank conflicts serialize the warp issue pipeline by avg_t cycles + 2.5 base)
    eff_cycles_per_wt = avg_t * 3.0 + 2.5
    return SmemBankConflictReport(
        num_warps=n_warps,
        avg_transactions_per_warp=avg_t,
        p95_transactions_per_warp=p95_t,
        max_transactions_per_warp=max_t,
        effective_cycles_per_weight=eff_cycles_per_wt,
    )


# =============================================================================
# 6. Fast Walsh-Hadamard Transform (FWHT) & Group Quantization Wrappers
# =============================================================================

def fwht_block(x: np.ndarray, block_size: int = 64) -> np.ndarray:
    """Orthonormal Fast Walsh-Hadamard Transform along the last axis in blocks."""
    orig_shape = x.shape
    assert orig_shape[-1] % block_size == 0
    assert (block_size & (block_size - 1)) == 0
    y = x.astype(np.float64).reshape(-1, block_size).copy()
    h = 1
    while h < block_size:
        y = y.reshape(-1, block_size // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, block_size)
        h *= 2
    y /= np.sqrt(float(block_size))
    return y.reshape(orig_shape)


def quantize_dequantize_group(
    w: np.ndarray,
    fmt: str,
    group_size: int = 128,
    use_hadamard: bool = False,
    hadamard_block: int = 64,
) -> Tuple[np.ndarray, float]:
    """
    Quantize and dequantize 2D weight matrix W [M, K] in specified format.
    Returns (W_hat, effective_bits_per_weight).
    Supported fmt:
      - 'fp6_e3m2'  (SplitPlane 4+2 + WarpRecon-FP16)
      - 'int5'      (SplitPlane 4+1 + WarpRecon-INT5)
      - 'int3'      (SplitPlane 2+1 + WarpRecon-INT3)
      - 'int4'      (group symmetric INT4, codes -8..7)
      - 'mxfp4'     (block-32 E8M0 power-of-two scale + FP4-E2M1)
      - 'nvfp4'     (block-16 FP8-E4M3 scale + FP4-E2M1)
      - 'fp8_e4m3'  (per-group FP8-E4M3FN)
      - 'fp16'      (FP16 baseline)
    """
    orig_shape = w.shape
    x = w.astype(np.float64)
    if use_hadamard:
        x = fwht_block(x, block_size=hadamard_block)

    flat = x.reshape(-1)
    n = flat.size
    assert n % group_size == 0

    if fmt == "fp16":
        w_hat = x.astype(np.float16).astype(np.float64)
        eff_bits = 16.0
    elif fmt == "fp6_e3m2":
        g = flat.reshape(-1, group_size)
        amax = np.max(np.abs(g), axis=1, keepdims=True)
        scales = np.maximum(amax / FP6_E3M2_MAX, 1e-12)
        scales_fp16 = scales.astype(np.float16).astype(np.float64)
        norm = g / scales_fp16
        codes = quantize_to_codebook_rtne(norm.reshape(-1), FP6_E3M2_TABLE)
        packed = splitplane_pack(codes, bit_width=6)
        scale_vec = np.repeat(scales_fp16.reshape(-1), group_size)
        w_hat = warprecon_fp6_to_fp16(packed, scale=scale_vec).astype(np.float64).reshape(orig_shape)
        eff_bits = 6.0 + 16.0 / group_size
    elif fmt == "int5":
        g = flat.reshape(-1, group_size)
        amax = np.max(np.abs(g), axis=1, keepdims=True)
        scales = np.maximum(amax / 15.0, 1e-12)
        scales_fp16 = scales.astype(np.float16).astype(np.float64)
        q = np.clip(np.rint(g / scales_fp16), -16, 15).astype(np.int32)
        codes = (q + 16).astype(np.uint8).reshape(-1)
        packed = splitplane_pack(codes, bit_width=5)
        scale_vec = np.repeat(scales_fp16.reshape(-1), group_size)
        w_hat = warprecon_int5_to_fp16(packed, scale=scale_vec).astype(np.float64).reshape(orig_shape)
        eff_bits = 5.0 + 16.0 / group_size
    elif fmt == "int3":
        g = flat.reshape(-1, group_size)
        amax = np.max(np.abs(g), axis=1, keepdims=True)
        # Symmetric range [-3, 3] avoids asymmetric bias while fitting in [-4, 3]
        scales = np.maximum(amax / 3.0, 1e-12)
        scales_fp16 = scales.astype(np.float16).astype(np.float64)
        q = np.clip(np.rint(g / scales_fp16), -4, 3).astype(np.int32)
        codes = (q + 4).astype(np.uint8).reshape(-1)
        packed = splitplane_pack(codes, bit_width=3)
        scale_vec = np.repeat(scales_fp16.reshape(-1), group_size)
        w_hat = warprecon_int3_to_fp16(packed, scale=scale_vec).astype(np.float64).reshape(orig_shape)
        eff_bits = 3.0 + 16.0 / group_size
    elif fmt == "int4":
        g = flat.reshape(-1, group_size)
        amax = np.max(np.abs(g), axis=1, keepdims=True)
        scales = np.maximum(amax / 7.0, 1e-12)
        scales_fp16 = scales.astype(np.float16).astype(np.float64)
        q = np.clip(np.rint(g / scales_fp16), -8, 7)
        w_hat = (q * scales_fp16).reshape(orig_shape)
        eff_bits = 4.0 + 16.0 / group_size
    elif fmt == "mxfp4":
        blk = 32
        g = flat.reshape(-1, blk)
        amax = np.max(np.abs(g), axis=1, keepdims=True)
        # E8M0 power-of-two ceil scale
        exp = np.ceil(np.log2(np.maximum(amax / FP4_E2M1_MAX, 2.0 ** -126)))
        scales = 2.0 ** exp
        codes = quantize_to_codebook_rtne((g / scales).reshape(-1), FP4_E2M1_TABLE)
        w_hat = (FP4_E2M1_TABLE[codes].reshape(-1, blk) * scales).reshape(orig_shape)
        eff_bits = 4.0 + 8.0 / blk
    elif fmt == "nvfp4":
        blk = 16
        g = flat.reshape(-1, blk)
        amax = np.max(np.abs(g), axis=1, keepdims=True)
        scales = np.maximum(amax / FP4_E2M1_MAX, 1e-12)
        # Quantize scale to FP8-E4M3FN
        global_s = float(np.max(scales)) / FP8_E4M3FN_MAX + 1e-12
        s_codes = quantize_to_codebook_rtne((scales / global_s).reshape(-1), FP8_E4M3FN_TABLE)
        scales_q = (FP8_E4M3FN_TABLE[s_codes].reshape(-1, 1) * global_s)
        scales_q = np.maximum(scales_q, 1e-12)
        codes = quantize_to_codebook_rtne((g / scales_q).reshape(-1), FP4_E2M1_TABLE)
        w_hat = (FP4_E2M1_TABLE[codes].reshape(-1, blk) * scales_q).reshape(orig_shape)
        eff_bits = 4.0 + 8.0 / blk
    elif fmt == "fp8_e4m3":
        g = flat.reshape(-1, group_size)
        amax = np.max(np.abs(g), axis=1, keepdims=True)
        scales = np.maximum(amax / FP8_E4M3FN_MAX, 1e-12)
        codes = quantize_to_codebook_rtne((g / scales).reshape(-1), FP8_E4M3FN_TABLE)
        w_hat = (FP8_E4M3FN_TABLE[codes].reshape(-1, group_size) * scales).reshape(orig_shape)
        eff_bits = 8.0 + 16.0 / group_size
    else:
        raise ValueError(f"Unknown format: {fmt}")

    if use_hadamard:
        w_hat = fwht_block(w_hat, block_size=hadamard_block)

    return w_hat, eff_bits


def compute_sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    """Signal-to-Quantization-Noise Ratio in dB."""
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    if err == 0.0:
        return float("inf")
    return 10.0 * np.log10(sig / err)
