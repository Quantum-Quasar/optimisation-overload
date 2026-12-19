"""BF16/FP8 E4M3 quantized GEMM, Attention, and Silent Data Corruption (SDC) fault injectors."""

from __future__ import annotations

import math
import numpy as np

# Machine unit roundoffs u = 2^(-(p+1)) for IEEE/AI formats
UNIT_ROUNDOFF: dict[str, float] = {
    "fp64": 2.0 ** -53,
    "fp32": 2.0 ** -24,
    "bf16": 2.0 ** -8,       # 7-bit mantissa -> u = 3.90625e-3
    "fp8_e4m3": 2.0 ** -4,   # 3-bit mantissa -> u = 6.25e-2
}


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    """Bit-faithful BF16 round-to-nearest-even via float32 uint32 bit manipulation."""
    arr = np.asarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32)
    # Round-to-nearest-even on lower 16 bits
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def quantize_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    """Simulated FP8 E4M3 (3-bit mantissa, max 448.0) with per-tensor amax scaling."""
    arr = np.asarray(x, dtype=np.float32)
    amax = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if amax == 0.0 or not math.isfinite(amax):
        return arr.copy()
    scale = 448.0 / amax
    scaled = np.clip(arr * scale, -448.0, 448.0)
    # Quantize mantissa to 3 bits (8 levels per binade)
    sign = np.sign(scaled)
    mag = np.abs(scaled)
    # Handle zeros safely
    nonzero = mag > 1e-6
    out = np.zeros_like(scaled)
    if np.any(nonzero):
        m_nz = mag[nonzero]
        exp = np.floor(np.log2(m_nz))
        mant = m_nz / np.power(2.0, exp)  # in [1, 2)
        mant_q = np.round((mant - 1.0) * 8.0) / 8.0 + 1.0
        out[nonzero] = sign[nonzero] * mant_q * np.power(2.0, exp)
    return (out / scale).astype(np.float32)


def quantize_tensor(x: np.ndarray, precision: str) -> np.ndarray:
    if precision == "fp64":
        return np.asarray(x, dtype=np.float64)
    if precision == "fp32":
        return np.asarray(x, dtype=np.float32)
    if precision == "bf16":
        return quantize_bf16(x)
    if precision == "fp8_e4m3":
        return quantize_fp8_e4m3(x)
    raise ValueError(f"Unsupported precision: {precision}")


def gemm_quantized(A: np.ndarray, B: np.ndarray, precision: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate Tensor Core GEMM: quantize operands to `precision`, accumulate in FP32, cast output."""
    if precision == "fp64":
        Aq = np.asarray(A, dtype=np.float64)
        Bq = np.asarray(B, dtype=np.float64)
        return Aq, Bq, Aq @ Bq

    Aq = quantize_tensor(A, precision)
    Bq = quantize_tensor(B, precision)
    C_fp32 = Aq.astype(np.float32) @ Bq.astype(np.float32)
    # Output cast to BF16/FP8 (realistic Tensor Core epilogue)
    C_out = quantize_tensor(C_fp32, precision)
    return Aq, Bq, C_out


def higham_gamma(k: int, precision: str) -> float:
    """Probabilistic Higham rounding-error scale factor sqrt(k) * u."""
    u = UNIT_ROUNDOFF[precision]
    return math.sqrt(max(1, k)) * u


def inject_sdc(
    C: np.ndarray,
    fault_type: str,
    rng: np.random.Generator,
    magnitude_scale: float = 1.0,
) -> np.ndarray:
    """Inject a realistic Tensor Core Silent Data Corruption (SDC) into output matrix C."""
    corrupted = C.copy()
    M, N = corrupted.shape
    col_std = float(np.std(corrupted)) + 1e-3

    if fault_type == "none":
        return corrupted
    if fault_type == "single_bitflip_exp":
        # Classic IEEE/BF16 exponent bit-flip on a single MAC output entry
        r = int(rng.integers(0, M))
        c = int(rng.integers(0, N))
        val = np.float32(corrupted[r, c])
        if abs(float(val)) < 1e-4:
            val = np.float32(col_std)
        bits = val.view(np.uint32)
        # Flip one of the upper exponent bits (bits 25..29) to simulate dramatic MAC spike
        bit_pos = int(rng.integers(25, 30))
        flipped = (bits ^ np.uint32(1 << bit_pos)).view(np.float32)
        if not np.isfinite(flipped) or abs(float(flipped) - float(val)) < 4.0 * col_std:
            flipped = np.float32(float(val) + (16.0 * magnitude_scale * col_std))
        corrupted[r, c] = flipped
        return corrupted
    if fault_type == "paired_cancellation":
        # Opposite-sign paired corruption (+delta, -delta) in same column (defeats unweighted e=[1..1])
        r1 = int(rng.integers(0, M))
        r2 = (r1 + int(rng.integers(1, M))) % M
        c = int(rng.integers(0, N))
        delta = 12.0 * magnitude_scale * col_std
        corrupted[r1, c] = corrupted[r1, c] + delta
        corrupted[r2, c] = corrupted[r2, c] - delta
        return corrupted
    if fault_type == "nan_inf_fault":
        r = int(rng.integers(0, M))
        c = int(rng.integers(0, N))
        corrupted[r, c] = np.nan if rng.random() < 0.5 else np.inf
        return corrupted
    if fault_type == "subtle_tile_burst":
        # Small 4-element MAC lane corruption in a single column
        c = int(rng.integers(0, N))
        rows = rng.choice(M, size=min(4, M), replace=False)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        for r in rows:
            corrupted[int(r), c] += sign * 6.0 * magnitude_scale * col_std
        return corrupted
    raise ValueError(f"Unknown fault_type: {fault_type}")


def attention_forward_with_sdc(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    precision: str,
    fault_type: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run quantized Scaled Dot-Product Attention (S = Q K^T, O = P V) with optional SDC on O."""
    d_head = Q.shape[1]
    Qq, Kq, S = gemm_quantized(Q, K.T, precision)
    S_scaled = S.astype(np.float32) / math.sqrt(d_head)
    S_max = np.max(S_scaled, axis=-1, keepdims=True)
    exp_s = np.exp(S_scaled - S_max)
    P = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    Pq, Vq, O_clean = gemm_quantized(P, V, precision)
    O_corrupted = inject_sdc(O_clean, fault_type, rng)
    return Pq, Vq, O_clean, O_corrupted, S
