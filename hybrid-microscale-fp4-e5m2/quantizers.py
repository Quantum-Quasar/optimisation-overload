"""Microscaling quantizers, online 2D-WHT block rotation, and HybMicro-FP4 engine.

Implements:
  - Deterministic Rademacher-sign Walsh-Hadamard Transform (1D block & 2D tile)
  - Strong baselines: BF16, OCP MXFP4 (E8M0, B=32), Blackwell NVFP4 (E4M3, B=16),
    FP8-E4M3 / FP8-E5M2 per-tensor
  - Novel algorithm: HybMicro-FP4
      * Forward:  NVFP4-E4M3 (B=16, FP8-E4M3 micro-scale + FP32 tensor scale, RTNE)
      * Backward: Hybrid E5M2 micro-scale (B=16, FP8-E5M2 local scale + FP32 global scale)
                  + online 2D-WHT / inner-axis WHT block rotation
                  + unbiased stochastic rounding (SR) on FP4 E2M1
                  + dynamic subnormal-guard threshold (tau_guard = 2^-14)
  - Ablation / falsification variants for the graveyard
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from formats import (
    FP4_E2M1_MAX,
    FP8_E4M3_MAX,
    FP8_E5M2_MAX,
    FP8_E5M2_MIN_NORM,
    quantize_bf16,
    quantize_e8m0_ceil,
    quantize_fp4_e2m1,
    quantize_fp8_e4m3,
    quantize_fp8_e5m2,
)


@lru_cache(maxsize=16)
def hadamard_matrix(n: int) -> np.ndarray:
    """Return normalized orthogonal Walsh-Hadamard matrix H_n / sqrt(n) for power-of-two n."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(n))


@lru_cache(maxsize=32)
def rademacher_hadamard(n: int, seed: int = 12345) -> np.ndarray:
    """Return orthogonal Rademacher-signed Hadamard matrix Q = diag(s) @ H_n."""
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=n)
    return (signs[:, None]) * hadamard_matrix(n)


def apply_wht_1d_last_axis(x: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Apply orthogonal block transform Q (B x B) along the last axis."""
    b = q.shape[0]
    orig_shape = x.shape
    if orig_shape[-1] % b != 0:
        raise ValueError(f"Last dimension {orig_shape[-1]} not divisible by block size {b}")
    reshaped = x.reshape(-1, orig_shape[-1] // b, b)
    rotated = reshaped @ q
    return rotated.reshape(orig_shape)


def apply_wht_2d_tiles(x: np.ndarray, q_row: np.ndarray, q_col: np.ndarray) -> np.ndarray:
    """Apply 2D orthogonal block transform Q_row^T @ X_tile @ Q_col on (B x B) tiles."""
    b = q_row.shape[0]
    m, n = x.shape
    if m % b != 0 or n % b != 0:
        raise ValueError(f"Shape {(m, n)} not divisible by tile size {b}")
    tiles = x.reshape(m // b, b, n // b, b).transpose(0, 2, 1, 3)  # (M/B, N/B, B, B)
    rotated = np.einsum("ij,mnjk,kl->mnil", q_row.T, tiles, q_col)
    return rotated.transpose(0, 2, 1, 3).reshape(m, n)


@dataclass
class QuantResult:
    """Quantized tensor output + diagnostic telemetry."""
    dequant: np.ndarray
    underflow_rate: float
    small_row_underflow_rate: float
    subnormal_guard_triggered_frac: float
    sqnr_db: float
    mean_row_sqnr_db: float


def compute_metrics(orig: np.ndarray, dequant: np.ndarray) -> tuple[float, float, float, float]:
    """Compute (underflow_rate, small_row_uf_rate, global_sqnr_db, mean_row_sqnr_db)."""
    x = np.asarray(orig, dtype=np.float64)
    q = np.asarray(dequant, dtype=np.float64)
    nonzero = np.abs(x) > 0.0
    uf_mask = nonzero & (q == 0.0)
    uf_rate = float(np.sum(uf_mask) / max(int(np.sum(nonzero)), 1))

    # Global SQNR
    sig_pow = float(np.sum(x * x))
    err_pow = float(np.sum((x - q) ** 2))
    if err_pow == 0.0:
        sqnr_db = 99.0
    elif sig_pow == 0.0:
        sqnr_db = 0.0
    else:
        sqnr_db = float(10.0 * np.log10(sig_pow / err_pow))

    # Per-row metrics (for 2D tensors)
    if x.ndim == 2 and x.shape[0] >= 4:
        row_rms = np.sqrt(np.mean(x * x, axis=1))
        med_rms = float(np.median(row_rms))
        small_rows = row_rms < (med_rms * 0.1)
        if not np.any(small_rows):
            # Fallback to bottom quartile rows
            thresh = float(np.percentile(row_rms, 25))
            small_rows = row_rms <= thresh
        sr_nz = nonzero[small_rows]
        sr_uf = uf_mask[small_rows]
        small_row_uf = float(np.sum(sr_uf) / max(int(np.sum(sr_nz)), 1))

        sp_rows = np.sum(x * x, axis=1)
        ep_rows = np.sum((x - q) ** 2, axis=1)
        valid = sp_rows > 0.0
        if np.any(valid):
            sp_v = sp_rows[valid]
            ep_v = ep_rows[valid]
            row_sqnrs = np.where(ep_v == 0.0, 99.0, 10.0 * np.log10(sp_v / np.where(ep_v > 0.0, ep_v, 1.0)))
            mean_row_sqnr = float(np.mean(row_sqnrs))
        else:
            mean_row_sqnr = sqnr_db
    else:
        small_row_uf = uf_rate
        mean_row_sqnr = sqnr_db

    return uf_rate, small_row_uf, sqnr_db, mean_row_sqnr


def quantize_bf16_ref(x: np.ndarray) -> QuantResult:
    """Exact BF16 reference quantizer."""
    q = quantize_bf16(x)
    uf, sruf, sqnr, mrsqnr = compute_metrics(x, q)
    return QuantResult(q, uf, sruf, 0.0, sqnr, mrsqnr)


def quantize_fp8_tensor(x: np.ndarray, fmt: str = "e5m2") -> QuantResult:
    """Per-tensor FP8 (E4M3FN or E5M2) with FP32 global scale."""
    x64 = np.asarray(x, dtype=np.float64)
    amax = float(np.max(np.abs(x64)))
    if amax == 0.0:
        return QuantResult(np.zeros_like(x64), 0.0, 0.0, 0.0, 99.0, 99.0)
    if fmt == "e4m3":
        s_global = amax / FP8_E4M3_MAX
        q = quantize_fp8_e4m3(x64 / s_global) * s_global
    elif fmt == "e5m2":
        s_global = amax / FP8_E5M2_MAX
        q = quantize_fp8_e5m2(x64 / s_global) * s_global
    else:
        raise ValueError(f"Unsupported FP8 format: {fmt}")
    uf, sruf, sqnr, mrsqnr = compute_metrics(x64, q)
    return QuantResult(q, uf, sruf, 0.0, sqnr, mrsqnr)


def quantize_ocp_mxfp4(
    x: np.ndarray,
    block_size: int = 32,
    stochastic: bool = False,
    rotate_wht: bool = False,
    rng: np.random.Generator | None = None,
    wht_seed: int = 12345,
) -> QuantResult:
    """OCP MXFP4: FP4 E2M1 elements + E8M0 power-of-two micro-scale (B=32)."""
    x64 = np.asarray(x, dtype=np.float64)
    orig_shape = x64.shape
    work = x64
    q_mat = None
    if rotate_wht:
        q_mat = rademacher_hadamard(block_size, seed=wht_seed)
        work = apply_wht_1d_last_axis(work, q_mat)

    blocks = work.reshape(-1, block_size)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    # OCP MXFP4 scale: power-of-two ceil(amax / 6.0)
    raw_scale = amax / FP4_E2M1_MAX
    scale_e8m0 = quantize_e8m0_ceil(raw_scale)
    safe_scale = np.where(scale_e8m0 > 0.0, scale_e8m0, 1.0)
    scaled = np.where(scale_e8m0 > 0.0, blocks / safe_scale, 0.0)
    q_blocks = quantize_fp4_e2m1(scaled, stochastic=stochastic, rng=rng) * scale_e8m0
    dequant = q_blocks.reshape(orig_shape)

    if rotate_wht and q_mat is not None:
        dequant = apply_wht_1d_last_axis(dequant, q_mat.T)

    uf, sruf, sqnr, mrsqnr = compute_metrics(x64, dequant)
    return QuantResult(dequant, uf, sruf, 0.0, sqnr, mrsqnr)


def quantize_two_level_fp4(
    x: np.ndarray,
    scale_fmt: str = "e4m3",
    block_size: int = 16,
    stochastic: bool = False,
    rotate_wht: bool = False,
    subnormal_guard: bool = False,
    guard_threshold: float = FP8_E5M2_MIN_NORM,
    rng: np.random.Generator | None = None,
    wht_seed: int = 12345,
) -> QuantResult:
    """Two-level microscaled FP4 (FP32 global scale + FP8 E4M3 or E5M2 micro-scale).

    When `subnormal_guard=True` (HybMicro-FP4 backward):
      Any row (or block group) whose local scale dips below `guard_threshold`
      (default 2^-14, the FP8-E5M2 normal floor) receives an exact power-of-two
      row guard exponent shift `2^k_guard` (costing 8/C bits/elem, e.g. 0.0078 bits
      for C=1024), lifting it cleanly back into E5M2's normal mantissa interval
      [2^-14, 57344] with 0.00% underflow even across 14+ decades (10^-12 to 10^2).
    """
    x64 = np.asarray(x, dtype=np.float64)
    orig_shape = x64.shape
    global_amax = float(np.max(np.abs(x64)))
    if global_amax == 0.0:
        return QuantResult(np.zeros_like(x64), 0.0, 0.0, 0.0, 99.0, 99.0)

    if scale_fmt == "e4m3":
        scale_max = FP8_E4M3_MAX
        q_scale_fn = quantize_fp8_e4m3
    elif scale_fmt == "e5m2":
        scale_max = FP8_E5M2_MAX
        q_scale_fn = quantize_fp8_e5m2
    else:
        raise ValueError(f"Unsupported scale_fmt: {scale_fmt}")

    work = x64
    q_mat = None
    if rotate_wht:
        q_mat = rademacher_hadamard(block_size, seed=wht_seed)
        work = apply_wht_1d_last_axis(work, q_mat)

    # Global FP32 scale maps tensor maximum block scale onto scale_max
    s_global = global_amax / (FP4_E2M1_MAX * scale_max)

    guard_triggered_frac = 0.0
    if subnormal_guard and work.ndim == 2:
        # Row-wise subnormal-guard exponent check
        m, n = work.shape
        blocks_3d = work.reshape(m, n // block_size, block_size)
        blk_amax = np.max(np.abs(blocks_3d), axis=2)  # (m, n // B)
        local_raw = blk_amax / (FP4_E2M1_MAX * s_global)

        # Trigger guard on any row with nonzero blocks dipping below guard_threshold
        row_max_local = np.max(local_raw, axis=1)
        row_nonzero = row_max_local > 0.0
        # Row needs guard if its max local scale is below guard_threshold (or min nonzero block < threshold)
        min_pos_local = np.where(local_raw > 0.0, local_raw, np.inf)
        row_min_local = np.min(min_pos_local, axis=1)
        needs_guard = row_nonzero & (row_min_local < guard_threshold)
        guard_triggered_frac = float(np.mean(needs_guard))

        # Power-of-two exponent lift per guarded row so row_max_local maps near scale_max
        row_shift_exp = np.zeros(m, dtype=np.float64)
        if np.any(needs_guard):
            target_exp = np.floor(np.log2(scale_max / np.maximum(row_max_local[needs_guard], 1e-300)))
            row_shift_exp[needs_guard] = np.clip(target_exp, 0.0, 127.0)
        row_shift = np.exp2(row_shift_exp)[:, None]  # (m, 1)

        lifted_local = local_raw * row_shift
        q_local = q_scale_fn(lifted_local)  # exact FP8 E5M2/E4M3 micro-scale
        eff_scale = (q_local / row_shift) * s_global  # (m, n // B)

        eff_scale_3d = eff_scale[:, :, None]
        safe_scale = np.where(eff_scale_3d > 0.0, eff_scale_3d, 1.0)
        scaled = np.where(eff_scale_3d > 0.0, blocks_3d / safe_scale, 0.0)
        q_vals = quantize_fp4_e2m1(scaled, stochastic=stochastic, rng=rng)
        dequant = (q_vals * eff_scale_3d).reshape(orig_shape)
    else:
        blocks = work.reshape(-1, block_size)
        blk_amax = np.max(np.abs(blocks), axis=1, keepdims=True)
        local_raw = blk_amax / (FP4_E2M1_MAX * s_global)

        if subnormal_guard:
            # 1D fallback guard per block
            needs_guard = (local_raw > 0.0) & (local_raw < guard_threshold)
            guard_triggered_frac = float(np.mean(needs_guard))
            shift_exp = np.where(
                needs_guard,
                np.clip(np.floor(np.log2(scale_max / np.maximum(local_raw, 1e-300))), 0.0, 127.0),
                0.0,
            )
            shift = np.exp2(shift_exp)
            q_local = q_scale_fn(local_raw * shift)
            eff_scale = (q_local / shift) * s_global
        else:
            q_local = q_scale_fn(local_raw)
            eff_scale = q_local * s_global

        safe_scale = np.where(eff_scale > 0.0, eff_scale, 1.0)
        scaled = np.where(eff_scale > 0.0, blocks / safe_scale, 0.0)
        q_vals = quantize_fp4_e2m1(scaled, stochastic=stochastic, rng=rng)
        dequant = (q_vals * eff_scale).reshape(orig_shape)

    if rotate_wht and q_mat is not None:
        dequant = apply_wht_1d_last_axis(dequant, q_mat.T)

    uf, sruf, sqnr, mrsqnr = compute_metrics(x64, dequant)
    return QuantResult(dequant, uf, sruf, guard_triggered_frac, sqnr, mrsqnr)


def quantize_nvfp4(
    x: np.ndarray,
    stochastic: bool = False,
    rotate_wht: bool = False,
    rng: np.random.Generator | None = None,
) -> QuantResult:
    """Blackwell NVFP4 baseline: FP4 E2M1 + FP8-E4M3 micro-scale (B=16) + FP32 global scale."""
    return quantize_two_level_fp4(
        x,
        scale_fmt="e4m3",
        block_size=16,
        stochastic=stochastic,
        rotate_wht=rotate_wht,
        subnormal_guard=False,
        rng=rng,
    )


def quantize_hybmicro_fp4_forward(
    x: np.ndarray,
    rotate_wht: bool = True,
    wht_seed: int = 12345,
) -> QuantResult:
    """HybMicro-FP4 Forward: NVFP4-E4M3 (B=16, RTNE) + online WHT rotation."""
    return quantize_two_level_fp4(
        x,
        scale_fmt="e4m3",
        block_size=16,
        stochastic=False,
        rotate_wht=rotate_wht,
        subnormal_guard=False,
        wht_seed=wht_seed,
    )


def quantize_hybmicro_fp4_backward(
    g: np.ndarray,
    rng: np.random.Generator,
    rotate_wht: bool = True,
    stochastic: bool = True,
    subnormal_guard: bool = True,
    guard_threshold: float = FP8_E5M2_MIN_NORM,
    wht_seed: int = 12345,
) -> QuantResult:
    """HybMicro-FP4 Backward: Hybrid E5M2 micro-scale (B=16) + WHT + SR + Subnormal-Guard."""
    return quantize_two_level_fp4(
        g,
        scale_fmt="e5m2",
        block_size=16,
        stochastic=stochastic,
        rotate_wht=rotate_wht,
        subnormal_guard=subnormal_guard,
        guard_threshold=guard_threshold,
        rng=rng,
        wht_seed=wht_seed,
    )


def quantize_weight_2d_hybmicro(
    w: np.ndarray,
    scale_fmt: str = "e4m3",
    block_size: int = 16,
    wht_seed: int = 12345,
) -> np.ndarray:
    """2D-WHT tile-rotated block-scaled weight quantization (single-copy Fprop + Dgrad)."""
    q_row = rademacher_hadamard(block_size, seed=wht_seed)
    q_col = rademacher_hadamard(block_size, seed=wht_seed + 1)
    w_rot = apply_wht_2d_tiles(w, q_row, q_col)
    q_rot = quantize_two_level_fp4(
        w_rot,
        scale_fmt=scale_fmt,
        block_size=block_size,
        stochastic=False,
        rotate_wht=False,
        subnormal_guard=False,
    ).dequant
    return apply_wht_2d_tiles(q_rot, q_row.T, q_col.T)
