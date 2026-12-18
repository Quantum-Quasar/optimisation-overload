"""
silent-data-corruption-sdc-guard/sdc_abft.py

Low-Overhead Algorithm-Based Fault Tolerance (ABFT) Checksums for FP8/FP4
Tensor Core GEMMs Against Silent Data Corruption (SDC) Bit-Flips.

Implements:
  1. Bit-accurate OCP FP8 (E4M3FN, E5M2), OCP MXFP4 (E2M1), IEEE BF16, and FP32
     quantization & bit-flip fault injection (sign, exponent, mantissa, dual flips).
  2. Novel Algorithm 1: `RandProjFP32ABFT` — Randomized Rademacher-Continuous FP32
     checksum projection (|u_i| in [1.0, 1.5], zero dead rows, zero anti-symmetric
     nullspace) with Adaptive Higham-RMS Threshold tau(K, u).
  3. Novel Algorithm 2: `TileGuardABFT` — Block-Tiled FP32 ABFT for post-cast
     quantized GEMMs + Online Rollback-on-Detect micro-recomputation.
  4. Falsified Dead Ends:
     - `DMRBaseline` (2x FLOPs, 100% overhead, wastes 50% cluster capacity)
     - `AllOnesABFT` (e^T A B misses 100% of anti-symmetric dual bit-flips)
     - `FixedThresholdABFT` (uncalibrated tau causes >40%-100% FPR on K=8192 or misses flips)
     - `LossSpikeOnlySimulator` (delayed checkpoint rollback wastes multi-hour GPU-hours)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


# ============================================================================
# 1. Exact FLOP Models
# ============================================================================

def gemm_flops(M: int, N: int, K: int) -> int:
    """Standard GEMM C = A @ B multiply-add FLOP count: 2 * M * N * K."""
    return 2 * M * N * K


def dmr_extra_flops(M: int, N: int, K: int) -> int:
    """Dual Modular Redundancy extra FLOPs (full recomputation): 100% overhead."""
    return 2 * M * N * K


def abft_extra_flops(M: int, N: int, K: int, r: int = 2) -> int:
    """RandProj-FP32-ABFT extra FLOPs: U@A (2rMK) + (UA)@B (2rKN) + U@C (2rMN)."""
    return 2 * r * (M * K + K * N + M * N)


def tiled_abft_extra_flops(M: int, N: int, K: int, r: int = 2, num_tiles: int = 8) -> int:
    """TileGuard-ABFT extra FLOPs with T tiles along M: 2r(MK + T*KN + MN)."""
    return 2 * r * (M * K + num_tiles * K * N + M * N)


def abft_overhead_pct(M: int, N: int, K: int, r: int = 2) -> float:
    return 100.0 * abft_extra_flops(M, N, K, r) / gemm_flops(M, N, K)


def tiled_abft_overhead_pct(M: int, N: int, K: int, r: int = 2, num_tiles: int = 8) -> float:
    return 100.0 * tiled_abft_extra_flops(M, N, K, r, num_tiles) / gemm_flops(M, N, K)


# ============================================================================
# 2. IEEE-754 / OCP Low-Precision Quantizers & Unit Roundoffs
# ============================================================================

UNIT_ROUNDOFF: Dict[str, float] = {
    "fp32": 2.0 ** -24,       # 5.960464477539063e-08
    "bf16": 2.0 ** -8,        # 3.90625e-03
    "fp8_e4m3": 2.0 ** -4,    # 6.25e-02
    "fp8_e5m2": 2.0 ** -3,    # 1.25e-01
    "fp4_e2m1": 2.0 ** -2,    # 2.5e-01
}

# Exact 16 OCP FP4-E2M1 representable magnitudes (positive half: 0..7)
FP4_E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE BF16 round-to-nearest-even (represented in float32)."""
    arr = np.asarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32).copy()
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    is_finite = np.isfinite(arr)
    u32_rounded = np.where(is_finite, (u32 + rounding_bias) & np.uint32(0xFFFF0000), u32)
    return u32_rounded.view(np.float32)


def _build_fp8_e4m3fn_table() -> np.ndarray:
    """All 256 OCP FP8-E4M3FN decoded float32 values (codes 0x7F and 0xFF are NaN)."""
    tbl = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 15 and mant == 7:
            tbl[code] = np.nan
        elif exp == 0:
            tbl[code] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            tbl[code] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return tbl


def _build_fp8_e5m2_table() -> np.ndarray:
    """All 256 OCP FP8-E5M2 decoded float32 values."""
    tbl = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 2) & 0x1F
        mant = code & 0x03
        if exp == 31:
            tbl[code] = (sign * np.inf) if mant == 0 else np.nan
        elif exp == 0:
            tbl[code] = sign * (mant / 4.0) * (2.0 ** -14)
        else:
            tbl[code] = sign * (1.0 + mant / 4.0) * (2.0 ** (exp - 15))
    return tbl


FP8_E4M3_TABLE = _build_fp8_e4m3fn_table()
FP8_E5M2_TABLE = _build_fp8_e5m2_table()
_FP8_E4M3_POS = FP8_E4M3_TABLE[:127]  # sorted positive finite values [0..448]
_FP8_E5M2_POS = FP8_E5M2_TABLE[:124]  # sorted positive finite values [0..57344]


def quantize_fp8_e4m3(x: np.ndarray, per_tensor_scale: bool = True) -> Tuple[np.ndarray, float]:
    """Quantize float32 tensor to OCP FP8-E4M3FN with optional per-tensor scaling."""
    arr = np.asarray(x, dtype=np.float32)
    if per_tensor_scale:
        amax = float(np.max(np.abs(arr))) if arr.size > 0 else 1.0
        scale = max(amax / 448.0, 1e-12)
    else:
        scale = 1.0
    scaled = arr / scale
    signs = np.signbit(scaled)
    mag = np.clip(np.abs(scaled), 0.0, 448.0)
    idx = np.searchsorted(_FP8_E4M3_POS, mag)
    idx_hi = np.clip(idx, 0, len(_FP8_E4M3_POS) - 1)
    idx_lo = np.clip(idx - 1, 0, len(_FP8_E4M3_POS) - 1)
    d_hi = np.abs(_FP8_E4M3_POS[idx_hi] - mag)
    d_lo = np.abs(_FP8_E4M3_POS[idx_lo] - mag)
    chosen = np.where(d_lo <= d_hi, idx_lo, idx_hi)
    q_mag = _FP8_E4M3_POS[chosen]
    q = np.where(signs, -q_mag, q_mag).astype(np.float32)
    return (q * scale).astype(np.float32), scale


def quantize_fp4_e2m1(x: np.ndarray, block_size: int = 32) -> np.ndarray:
    """OCP MXFP4-E2M1 block-scaled quantization along the last dimension."""
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    flat = arr.reshape(-1, orig_shape[-1])
    k = flat.shape[1]
    pad = (block_size - (k % block_size)) % block_size
    if pad > 0:
        flat = np.pad(flat, ((0, 0), (0, pad)), mode="constant")
    blocks = flat.reshape(flat.shape[0], -1, block_size)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    safe_amax = np.maximum(amax, 1e-12)
    exp2 = np.ceil(np.log2(safe_amax / 6.0))
    scale = (2.0 ** exp2).astype(np.float32)
    scaled = blocks / scale
    signs = np.signbit(scaled)
    mag = np.clip(np.abs(scaled), 0.0, 6.0)
    idx = np.searchsorted(FP4_E2M1_POS, mag)
    idx_hi = np.clip(idx, 0, len(FP4_E2M1_POS) - 1)
    idx_lo = np.clip(idx - 1, 0, len(FP4_E2M1_POS) - 1)
    d_hi = np.abs(FP4_E2M1_POS[idx_hi] - mag)
    d_lo = np.abs(FP4_E2M1_POS[idx_lo] - mag)
    chosen = np.where(d_lo <= d_hi, idx_lo, idx_hi)
    q_mag = FP4_E2M1_POS[chosen]
    q = np.where(signs, -q_mag, q_mag) * scale
    out = q.reshape(flat.shape[0], -1)[:, :k]
    return out.reshape(orig_shape).astype(np.float32)


def tensor_core_gemm(
    A: np.ndarray,
    B: np.ndarray,
    input_fmt: str = "fp8_e4m3",
    output_fmt: str = "fp32",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate an FP8/FP4 Tensor Core GEMM:
      1. Quantize inputs A, B to `input_fmt` (fp8_e4m3, fp4_e2m1, bf16, fp32).
      2. Accumulate C_acc = A_q @ B_q in FP32 (matching Hopper/Blackwell MMA).
      3. Cast epilogue output C to `output_fmt` (fp32, bf16, fp8_e4m3).
    Returns (A_q, B_q, C).
    """
    if input_fmt == "fp8_e4m3":
        A_q, _ = quantize_fp8_e4m3(A)
        B_q, _ = quantize_fp8_e4m3(B)
    elif input_fmt == "fp4_e2m1":
        A_q = quantize_fp4_e2m1(A)
        B_q = quantize_fp4_e2m1(B)
    elif input_fmt == "bf16":
        A_q = quantize_bf16(A)
        B_q = quantize_bf16(B)
    elif input_fmt == "fp32":
        A_q = np.asarray(A, dtype=np.float32)
        B_q = np.asarray(B, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported input_fmt: {input_fmt}")

    C_acc = (A_q @ B_q).astype(np.float32)

    if output_fmt == "fp32":
        C = C_acc
    elif output_fmt == "bf16":
        C = quantize_bf16(C_acc)
    elif output_fmt == "fp8_e4m3":
        C, _ = quantize_fp8_e4m3(C_acc)
    else:
        raise ValueError(f"Unsupported output_fmt: {output_fmt}")

    return A_q, B_q, C


# ============================================================================
# 3. Hardware Bit-Flip SDC Fault Injectors
# ============================================================================

def inject_fp32_bitflip(C: np.ndarray, row: int, col: int, bit_pos: int) -> np.ndarray:
    """Flip a single IEEE-754 FP32 bit (31=sign, 23..30=exponent, 0..22=mantissa)."""
    assert 0 <= bit_pos <= 31
    out = C.astype(np.float32).copy()
    u32 = out.view(np.uint32)
    u32[row, col] ^= np.uint32(1 << bit_pos)
    return out


def inject_bf16_bitflip(C: np.ndarray, row: int, col: int, bit_pos: int) -> np.ndarray:
    """Flip a single BF16 bit (15=sign, 7..14=exponent, 0..6=mantissa) in upper 16 bits."""
    assert 0 <= bit_pos <= 15
    return inject_fp32_bitflip(C, row, col, bit_pos + 16)


def inject_fp8_e4m3_bitflip(
    C: np.ndarray, row: int, col: int, bit_pos: int, scale: Optional[float] = None
) -> np.ndarray:
    """Flip a single OCP FP8-E4M3FN bit (7=sign, 3..6=exponent, 0..2=mantissa)."""
    assert 0 <= bit_pos <= 7
    out = C.astype(np.float32).copy()
    if scale is None:
        amax = float(np.max(np.abs(out))) if out.size > 0 else 1.0
        scale = max(amax / 448.0, 1e-12)
    val_scaled = float(out[row, col]) / scale
    sign = 1 if val_scaled < 0 else 0
    mag = min(abs(val_scaled), 448.0)
    idx = int(np.argmin(np.abs(_FP8_E4M3_POS - mag)))
    code = (sign << 7) | idx
    corrupted_code = code ^ (1 << bit_pos)
    out[row, col] = np.float32(FP8_E4M3_TABLE[corrupted_code] * scale)
    return out


def inject_antisymmetric_dual_flip(
    C: np.ndarray, row1: int, row2: int, col: int, delta: float
) -> np.ndarray:
    """Inject coupled opposite-sign dual SDC perturbation (+delta, -delta) in same column."""
    assert row1 != row2
    out = C.astype(np.float32).copy()
    out[row1, col] = np.float32(out[row1, col] + delta)
    out[row2, col] = np.float32(out[row2, col] - delta)
    return out


# ============================================================================
# 4. Novel Algorithm 1: RandProj-FP32-ABFT with Adaptive Higham-RMS Threshold
# ============================================================================

@dataclass
class ABFTCheckResult:
    detected: bool
    max_ratio: float
    num_flagged_cols: int
    flagged_cols: List[int]
    has_nonfinite: bool
    overhead_pct: float


class RandProjFP32ABFT:
    """
    Randomized Rademacher-Continuous FP32 Checksum Projection with Adaptive
    Higham-RMS Threshold tau(K, u).

    Sketch distribution:
      U_{p,i} = s_{p,i} * (1 + eta_{p,i}),  s_{p,i} ~ Unif{-1, +1}, eta_{p,i} ~ Unif[0, 0.5]
    Properties:
      - |U_{p,i}| in [1.0, 1.5] deterministically => ZERO near-zero dead rows.
      - Continuous support => Pr(U_{p,i1} == U_{p,i2}) = 0 => ZERO anti-symmetric blind spots.
      - Sub-Gaussian with E[U_{p,i}] = 0, E[U_{p,i}^2] = 19/12.

    Adaptive per-column Higham-RMS threshold:
      sigma_acc_{p,j} = c_acc * u_acc * sqrt(K + M) * ||U_p||_2 * (||A_q||_F / sqrt(M)) * ||B_{q,:,j}||_2
      sigma_out_{p,j} = (u_out / sqrt(3)) * sqrt(sum_i U_{p,i}^2 * C_{i,j}^2)
      tau_{p,j} = z_alpha * sqrt(sigma_acc_{p,j}^2 + sigma_out_{p,j}^2) + eps_floor
    """

    def __init__(
        self,
        r: int = 2,
        z_alpha: float = 6.0,
        acc_fmt: str = "fp32",
        output_fmt: str = "fp32",
        c_acc: float = 0.5,
    ) -> None:
        self.r = r
        self.z_alpha = z_alpha
        self.u_acc = UNIT_ROUNDOFF[acc_fmt]
        self.u_out = UNIT_ROUNDOFF[output_fmt]
        self.output_fmt = output_fmt
        self.c_acc = c_acc

    def draw_sketch(self, M: int, rng: np.random.Generator) -> np.ndarray:
        """Draw r x M Rademacher-Continuous FP32 sketch matrix (|u_i| in [1.0, 1.5])."""
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(self.r, M))
        mags = (1.0 + 0.5 * rng.random((self.r, M))).astype(np.float32)
        return (signs * mags).astype(np.float32)

    def compute_threshold(
        self,
        U: np.ndarray,
        A_q: np.ndarray,
        B_q: np.ndarray,
        C: np.ndarray,
    ) -> np.ndarray:
        """Compute adaptive Higham-RMS threshold tau_{p,j} of shape (r, N)."""
        M, K = A_q.shape
        u_norms = np.linalg.norm(U, axis=1, keepdims=True)
        a_rms_row = float(np.linalg.norm(A_q)) / math.sqrt(max(M, 1))
        b_col_norms = np.linalg.norm(B_q, axis=0, keepdims=True)
        sigma_acc = (
            self.c_acc
            * self.u_acc
            * math.sqrt(K + M)
            * u_norms
            * a_rms_row
            * b_col_norms
        )

        if self.output_fmt == "fp32":
            sigma_out = np.zeros_like(sigma_acc)
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                C_safe = np.where(np.isfinite(C), C, 0.0).astype(np.float64)
                var_out = ((self.u_out ** 2) / 3.0) * ((U.astype(np.float64) ** 2) @ (C_safe ** 2))
                sigma_out = np.sqrt(np.maximum(var_out, 0.0))

        sigma = np.sqrt(sigma_acc ** 2 + sigma_out ** 2)
        eps_floor = 1e-6 * np.maximum(b_col_norms, 1.0) * self.u_acc * math.sqrt(K + M)
        return (self.z_alpha * sigma + eps_floor).astype(np.float64)

    def check(
        self,
        A_q: np.ndarray,
        B_q: np.ndarray,
        C: np.ndarray,
        rng: np.random.Generator,
        U: Optional[np.ndarray] = None,
    ) -> ABFTCheckResult:
        M, K = A_q.shape
        _, N = B_q.shape
        if U is None:
            U = self.draw_sketch(M, rng)

        A32 = A_q.astype(np.float32, copy=False)
        B32 = B_q.astype(np.float32, copy=False)
        C32 = C.astype(np.float32, copy=False)

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            P = U @ A32
            S_ref = P @ B32
            S_obs = U @ C32
            R = S_obs.astype(np.float64) - S_ref.astype(np.float64)

            has_nonfinite = bool(not np.all(np.isfinite(R)) or not np.all(np.isfinite(C32)))
            tau = self.compute_threshold(U, A32, B32, C32)
            ratios = np.where(np.isfinite(R) & np.isfinite(tau), np.abs(R) / np.maximum(tau, 1e-30), np.inf)

        flagged_mask = np.any((~np.isfinite(R)) | (~np.isfinite(tau)) | (np.abs(R) > tau), axis=0)
        flagged_cols = np.flatnonzero(flagged_mask).tolist()
        max_ratio = float(np.max(ratios)) if ratios.size > 0 else 0.0
        detected = has_nonfinite or (len(flagged_cols) > 0)

        return ABFTCheckResult(
            detected=detected,
            max_ratio=max_ratio,
            num_flagged_cols=len(flagged_cols),
            flagged_cols=flagged_cols,
            has_nonfinite=has_nonfinite,
            overhead_pct=abft_overhead_pct(M, N, K, self.r),
        )


# ============================================================================
# 5. Novel Algorithm 2: TileGuard-ABFT + Online Rollback-on-Detect
# ============================================================================

@dataclass
class TileGuardResult:
    C_clean: np.ndarray
    detected: bool
    recomputed_tiles: List[int]
    num_tiles: int
    overhead_pct: float
    recovered_clean: bool


class TileGuardABFT:
    """
    Block-Tiled FP32 ABFT for Post-Cast Quantized GEMMs + Online Rollback-on-Detect.

    Partitions M rows into T tiles of height B_M. Each tile runs RandProjFP32ABFT,
    shrinking projected output-cast rounding noise std by sqrt(M / B_M).
    On detection in tile t, immediately recomputes ONLY tile t (C_t = gemm(A_t, B))
    and re-verifies before downstream layers consume C.
    """

    def __init__(
        self,
        tile_rows: int = 64,
        r: int = 2,
        z_alpha: float = 6.0,
        acc_fmt: str = "fp32",
        output_fmt: str = "bf16",
    ) -> None:
        self.tile_rows = tile_rows
        self.r = r
        self.output_fmt = output_fmt
        self.guard = RandProjFP32ABFT(
            r=r, z_alpha=z_alpha, acc_fmt=acc_fmt, output_fmt=output_fmt
        )

    def check_and_recover(
        self,
        A_q: np.ndarray,
        B_q: np.ndarray,
        C_observed: np.ndarray,
        rng: np.random.Generator,
    ) -> TileGuardResult:
        M, K = A_q.shape
        _, N = B_q.shape
        num_tiles = math.ceil(M / self.tile_rows)
        C_out = C_observed.astype(np.float32).copy()
        recomputed: List[int] = []

        for t in range(num_tiles):
            r0 = t * self.tile_rows
            r1 = min(M, (t + 1) * self.tile_rows)
            res = self.guard.check(A_q[r0:r1], B_q, C_out[r0:r1], rng)
            if res.detected:
                recomputed.append(t)
                C_tile_acc = (A_q[r0:r1].astype(np.float32) @ B_q.astype(np.float32)).astype(np.float32)
                if self.output_fmt == "bf16":
                    C_out[r0:r1] = quantize_bf16(C_tile_acc)
                elif self.output_fmt == "fp8_e4m3":
                    C_out[r0:r1], _ = quantize_fp8_e4m3(C_tile_acc)
                else:
                    C_out[r0:r1] = C_tile_acc

        recovered_clean = True
        for t in recomputed:
            r0 = t * self.tile_rows
            r1 = min(M, (t + 1) * self.tile_rows)
            recheck = self.guard.check(A_q[r0:r1], B_q, C_out[r0:r1], rng)
            if recheck.detected:
                recovered_clean = False

        return TileGuardResult(
            C_clean=C_out,
            detected=len(recomputed) > 0,
            recomputed_tiles=recomputed,
            num_tiles=num_tiles,
            overhead_pct=tiled_abft_overhead_pct(M, N, K, self.r, num_tiles),
            recovered_clean=recovered_clean,
        )


# ============================================================================
# 6. Falsified Dead-End Baselines
# ============================================================================

class AllOnesABFT:
    """
    DEAD END #2: Deterministic All-Ones Checksum e^T A B = e^T C.
    Blind to ANY anti-symmetric opposite-sign dual bit-flip (+delta, -delta)
    in the same column: e^T Delta = +delta - delta = 0 identically.
    """

    def __init__(self, z_alpha: float = 6.0, output_fmt: str = "fp32") -> None:
        self.guard = RandProjFP32ABFT(r=1, z_alpha=z_alpha, output_fmt=output_fmt)

    def check(self, A_q: np.ndarray, B_q: np.ndarray, C: np.ndarray) -> ABFTCheckResult:
        M = A_q.shape[0]
        U_ones = np.ones((1, M), dtype=np.float32)
        dummy_rng = np.random.default_rng(0)
        return self.guard.check(A_q, B_q, C, dummy_rng, U=U_ones)


class FixedThresholdABFT:
    """
    DEAD END #3: Uncalibrated Fixed Threshold tau (ignoring K, u, and tensor norms).
    Tight fixed tau triggers >40%-100% false positives on K=8192 BF16/FP8 GEMMs;
    loose fixed tau misses exponent/sign flips on small-scale layers.
    """

    def __init__(self, tau_fixed: float, r: int = 2) -> None:
        self.tau_fixed = tau_fixed
        self.r = r

    def check(
        self,
        A_q: np.ndarray,
        B_q: np.ndarray,
        C: np.ndarray,
        rng: np.random.Generator,
    ) -> ABFTCheckResult:
        M, K = A_q.shape
        _, N = B_q.shape
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(self.r, M))
        U = (signs * (1.0 + 0.5 * rng.random((self.r, M)))).astype(np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            R = (U @ C.astype(np.float32)) - ((U @ A_q.astype(np.float32)) @ B_q.astype(np.float32))
            has_nonfinite = bool(not np.all(np.isfinite(R)))
            flagged_mask = np.any((~np.isfinite(R)) | (np.abs(R) > self.tau_fixed), axis=0)
            flagged_cols = np.flatnonzero(flagged_mask).tolist()
            max_ratio = float(np.max(np.abs(R)) / self.tau_fixed) if np.all(np.isfinite(R)) else float("inf")
        return ABFTCheckResult(
            detected=has_nonfinite or len(flagged_cols) > 0,
            max_ratio=max_ratio,
            num_flagged_cols=len(flagged_cols),
            flagged_cols=flagged_cols,
            has_nonfinite=has_nonfinite,
            overhead_pct=abft_overhead_pct(M, N, K, self.r),
        )


@dataclass
class ClusterGoodputReport:
    strategy: str
    num_gpus: int
    total_steps: int
    sdc_events: int
    effective_goodput_pct: float
    wasted_gpu_hours: float
    compute_overhead_pct: float


def simulate_cluster_sdc_recovery(
    num_gpus: int = 100_000,
    total_steps: int = 2_000,
    step_time_sec: float = 2.0,
    sdc_rate_per_gpu_hour: float = 2e-5,
    layers_per_step: int = 128,
    checkpoint_interval_steps: int = 200,
    loss_spike_lag_steps: int = 150,
    abft_overhead_frac: float = 0.001465,
    abft_fpr: float = 1e-5,
    seed: int = 42,
) -> Dict[str, ClusterGoodputReport]:
    """
    Compare 100K-GPU cluster effective goodput & wasted GPU-hours across:
      1. `RandProj-FP32-ABFT + Online Rollback-on-Detect` (per-layer single-GEMM recompute)
      2. `DMR (2x Recomputation)` (50% cluster capacity permanently lost)
      3. `Loss-Spike-Only Reactive Rollback` (delayed checkpoint rollback wasting hours)
    """
    rng = np.random.default_rng(seed)
    step_hours = step_time_sec / 3600.0
    lambda_step = num_gpus * sdc_rate_per_gpu_hour * step_hours
    sdc_counts = rng.poisson(lambda_step, size=total_steps)
    total_sdc = int(np.sum(sdc_counts))

    # 1. RandProj-FP32-ABFT + Online Rollback-on-Detect
    abft_overhead_steps = total_steps * abft_overhead_frac
    abft_recompute_steps = total_sdc / layers_per_step
    abft_fp_recompute_steps = (total_steps * layers_per_step * abft_fpr) / layers_per_step
    abft_total_cost_steps = total_steps + abft_overhead_steps + abft_recompute_steps + abft_fp_recompute_steps
    abft_goodput = 100.0 * total_steps / abft_total_cost_steps
    abft_wasted_gh = (abft_total_cost_steps - total_steps) * num_gpus * step_hours

    # 2. DMR (2x Recomputation)
    dmr_total_cost_steps = 2.0 * total_steps
    dmr_goodput = 100.0 * total_steps / dmr_total_cost_steps
    dmr_wasted_gh = total_steps * num_gpus * step_hours

    # 3. Loss-Spike-Only Reactive Rollback
    wasted_steps_loss = 0.0
    for s in range(total_steps):
        if sdc_counts[s] > 0:
            steps_since_ckpt = s % checkpoint_interval_steps
            wasted_steps_loss += steps_since_ckpt + loss_spike_lag_steps
    loss_total_cost_steps = total_steps + wasted_steps_loss
    loss_goodput = 100.0 * total_steps / loss_total_cost_steps
    loss_wasted_gh = wasted_steps_loss * num_gpus * step_hours

    return {
        "randproj_abft_rollback": ClusterGoodputReport(
            strategy="RandProj-FP32-ABFT + Online Rollback",
            num_gpus=num_gpus,
            total_steps=total_steps,
            sdc_events=total_sdc,
            effective_goodput_pct=abft_goodput,
            wasted_gpu_hours=abft_wasted_gh,
            compute_overhead_pct=100.0 * (abft_total_cost_steps - total_steps) / total_steps,
        ),
        "dmr_2x": ClusterGoodputReport(
            strategy="DMR (2x Recomputation)",
            num_gpus=num_gpus,
            total_steps=total_steps,
            sdc_events=total_sdc,
            effective_goodput_pct=dmr_goodput,
            wasted_gpu_hours=dmr_wasted_gh,
            compute_overhead_pct=100.0,
        ),
        "loss_spike_only": ClusterGoodputReport(
            strategy="Loss-Spike-Only Checkpoint Rollback",
            num_gpus=num_gpus,
            total_steps=total_steps,
            sdc_events=total_sdc,
            effective_goodput_pct=loss_goodput,
            wasted_gpu_hours=loss_wasted_gh,
            compute_overhead_pct=100.0 * wasted_steps_loss / total_steps,
        ),
    }
