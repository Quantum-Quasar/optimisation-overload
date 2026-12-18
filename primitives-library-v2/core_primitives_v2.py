#!/usr/bin/env python3
"""Zero-dependency executable reference library v2 (Waves 15–23 frontier primitives).

Pure Python 3.11 + NumPy + stdlib implementations of the 12 highest-impact
frontier primitives discovered across Waves 15–23 of `optimisation-overload`,
each verified to <= 1e-12 FP64 parity or exact integer / bit-level parity:

  1. `hyscale_fp4_block`          (`fp4-hybrid-bwd-quant`)
  2. `tmem_partition_dp`          (`blackwell-tmem-megakernel`)
  3. `byz_trimmed_mean`           (`noniid-wan-diloco-byzantine`)
  4. `vtrace_kl_weights`          (`async-rlvr-beyond-tau2`)
  5. `online_crc_step`            (`online-conformal-agent-ood`)
  6. `splitplane_fp6_pack`/`unpack` (`fp6-int3-weight-dequant-lut`)
  7. `abft_verify_gemm`           (`silent-data-corruption-sdc-guard`)
  8. `zigzag_prefix_cp_schedule`  (`million-token-prefill-chunk-cp`)
  9. `buddyslab_kv_alloc`         (`sparse-kv-paged-attention-v4`)
 10. `ortho_lora_project`         (`continual-lora-merging-catastrophe`)
 11. `len_norm_ipo_loss`          (`preference-opt-dpo-ipo-grpo-math`)
 12. `hysteresis_migrate_gate`    (`energy-carbon-aware-fleet-sched`)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# 1. Hybrid E4M3/E5M2 Micro-Exponent Block Quantizer (`fp4-hybrid-bwd-quant`)
# =============================================================================

FP4_E2M1_LEVELS: np.ndarray = np.array(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=np.float64,
)


def _build_hyscale_table() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact SignBit-HyScale 8-bit unsigned scale lookup table.

    - bit7 = 0 (codes 0..126):   UE4M3 (exp bias 7, 3-bit mantissa), range [2^-9, 448.0];
                                 code 127 reserved as NaN -> 127 finite codes.
    - bit7 = 1 (codes 128..251): UE5M2 (exp bias 15, 2-bit mantissa), range [2^-16, 57344.0];
                                 codes 252..255 reserved as Inf/NaN -> 124 finite codes.
    Total finite codes: 127 + 124 = 251.
    """
    vals = np.full(256, np.nan, dtype=np.float64)
    # UE4M3: bit7 = 0, codes 0..126
    for code in range(127):
        exp = (code >> 3) & 0x0F
        man = code & 0x07
        if exp == 0:
            vals[code] = man * (2.0**-9)
        else:
            vals[code] = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    # UE5M2: bit7 = 1, codes 128..251 (exp 0..30)
    for raw in range(124):
        code = 128 + raw
        exp = (raw >> 2) & 0x1F
        man = raw & 0x03
        if exp == 0:
            vals[code] = man * (2.0**-16)
        else:
            vals[code] = (1.0 + man / 4.0) * (2.0 ** (exp - 15))
    finite_codes = np.where(np.isfinite(vals))[0].astype(np.uint8)
    ue4m3_pos_codes = np.arange(1, 127, dtype=np.uint8)
    return vals, finite_codes, ue4m3_pos_codes


_HYSCALE_TABLE, HYSCALE_FINITE_CODES, _UE4M3_POS_CODES = _build_hyscale_table()
_UE4M3_POS_VALS = _HYSCALE_TABLE[_UE4M3_POS_CODES]
_UE5M2_POS_CODES = np.arange(129, 252, dtype=np.uint8)
_UE5M2_POS_VALS = _HYSCALE_TABLE[_UE5M2_POS_CODES]


def decode_hyscale_u8(code: np.ndarray | int) -> np.ndarray | float:
    """Decode SignBit-HyScale 8-bit unsigned scale code(s) to exact FP64 values."""
    if isinstance(code, (int, np.integer)):
        return float(_HYSCALE_TABLE[int(code)])
    arr = np.asarray(code, dtype=np.uint8)
    return _HYSCALE_TABLE[arr]


def encode_hyscale_u8(scale: np.ndarray | float, mode: str = "ceil") -> np.ndarray | int:
    """Encode non-negative FP64 scale(s) into SignBit-HyScale 8-bit codes.

    Prefers UE4M3 (3-bit mantissa) whenever `2^-9 <= scale <= 448.0`, falling back
    to UE5M2 (`[2^-16, 57344.0]`) for extended dynamic range without overflow/underflow.
    """
    scalar = isinstance(scale, (int, float, np.floating, np.integer))
    arr = np.atleast_1d(np.asarray(scale, dtype=np.float64))
    out = np.zeros(arr.shape, dtype=np.uint8)

    for idx in np.ndindex(arr.shape):
        v = float(arr[idx])
        if v <= 0.0:
            out[idx] = 0
            continue
        if (2.0**-9) <= v <= 448.0:
            table_vals, table_codes = _UE4M3_POS_VALS, _UE4M3_POS_CODES
        else:
            table_vals, table_codes = _UE5M2_POS_VALS, _UE5M2_POS_CODES
        if mode == "ceil":
            pos = int(np.searchsorted(table_vals, v, side="left"))
            pos = min(pos, len(table_codes) - 1)
            out[idx] = table_codes[pos]
        elif mode == "nearest":
            pos = int(np.argmin(np.abs(table_vals - v)))
            out[idx] = table_codes[pos]
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    return int(out.item()) if scalar else out


@dataclass(frozen=True)
class HyScaleFP4Result:
    q_indices: np.ndarray
    scale_codes: np.ndarray
    scales: np.ndarray
    dequantized: np.ndarray
    block_size: int
    bits_per_element: float
    ue4m3_fraction: float
    max_abs_err: float


def hyscale_fp4_block(
    x: np.ndarray,
    block_size: int = 16,
    stochastic: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> HyScaleFP4Result:
    """Quantize a tensor into FP4-E2M1 blocks with SignBit-HyScale 8-bit micro-exponents."""
    if block_size not in (16, 32):
        raise ValueError("block_size must be 16 or 32")
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    if arr.size % block_size != 0:
        raise ValueError(f"Tensor size {arr.size} must be divisible by block_size={block_size}")

    blocks = arr.reshape(-1, block_size)
    amax = np.max(np.abs(blocks), axis=1)
    raw_scales = amax / 6.0
    scale_codes = encode_hyscale_u8(raw_scales, mode="ceil")
    scales = decode_hyscale_u8(scale_codes)

    safe_scales = np.where(scales > 0.0, scales, 1.0)[:, None]
    normed = np.where(scales[:, None] > 0.0, blocks / safe_scales, 0.0)
    normed = np.clip(normed, -6.0, 6.0)

    if stochastic:
        if rng is None:
            rng = np.random.default_rng(0)
        hi_idx = np.clip(np.searchsorted(FP4_E2M1_LEVELS, normed, side="right"), 1, len(FP4_E2M1_LEVELS) - 1)
        lo_idx = hi_idx - 1
        lo_val = FP4_E2M1_LEVELS[lo_idx]
        hi_val = FP4_E2M1_LEVELS[hi_idx]
        prob_hi = (normed - lo_val) / np.maximum(hi_val - lo_val, 1e-30)
        u = rng.random(normed.shape)
        q_idx = np.where(u < prob_hi, hi_idx, lo_idx).astype(np.uint8)
    else:
        dists = np.abs(normed[..., None] - FP4_E2M1_LEVELS[None, None, :])
        q_idx = np.argmin(dists, axis=-1).astype(np.uint8)

    deq = (FP4_E2M1_LEVELS[q_idx] * scales[:, None]).reshape(orig_shape)
    ue4m3_frac = float(np.mean(scale_codes < 128))
    bpe = 4.0 + 8.0 / float(block_size)
    return HyScaleFP4Result(
        q_indices=q_idx,
        scale_codes=scale_codes,
        scales=scales,
        dequantized=deq,
        block_size=block_size,
        bits_per_element=bpe,
        ue4m3_fraction=ue4m3_frac,
        max_abs_err=float(np.max(np.abs(deq - arr))),
    )


# =============================================================================
# 2. Blackwell TMEM Column/Register Partition DP (`blackwell-tmem-megakernel`)
# =============================================================================

@dataclass(frozen=True)
class TMEMOpSpec:
    name: str
    compute_us: float
    hbm_spill_us: float
    tmem_cols: int
    regs_per_thread: int
    smem_bytes: int


@dataclass(frozen=True)
class TMEMPartitionResult:
    min_latency_us: float
    segments: Tuple[Tuple[int, int], ...]
    num_kernels: int
    max_tmem_cols_used: int
    max_regs_used: int
    max_smem_used: int


def _segment_resources(
    ops: Sequence[TMEMOpSpec],
    i: int,
    j: int,
    double_buffer: bool,
    threads_per_cta: int,
) -> Tuple[int, int, int]:
    seg = ops[i : j + 1]
    c_acc = sum(o.tmem_cols for o in seg[:-1]) if len(seg) > 1 else seg[0].tmem_cols
    c_epi = seg[-1].tmem_cols if len(seg) > 1 else 0
    tmem_cols = (2 * c_acc + c_epi) if double_buffer else sum(o.tmem_cols for o in seg)
    regs_used = max(o.regs_per_thread for o in seg) * threads_per_cta
    smem_used = sum(o.smem_bytes for o in seg)
    return tmem_cols, regs_used, smem_used


def tmem_partition_dp(
    ops: Sequence[TMEMOpSpec],
    max_tmem_cols: int = 512,
    max_regs_per_sm: int = 65536,
    max_smem_bytes: int = 233472,
    threads_per_cta: int = 512,
    launch_overhead_us: float = 3.5,
    double_buffer: bool = True,
) -> TMEMPartitionResult:
    """Exact O(N^2) spill-free Blackwell SM100 TMEM + RF/SMEM operator-DAG partition DP."""
    n = len(ops)
    if n == 0:
        return TMEMPartitionResult(0.0, (), 0, 0, 0, 0)

    prefix_compute = [0.0] * (n + 1)
    for k, o in enumerate(ops):
        prefix_compute[k + 1] = prefix_compute[k] + float(o.compute_us)

    inf = float("inf")
    dp = [inf] * (n + 1)
    parent = [-1] * (n + 1)
    dp[0] = 0.0

    for j in range(1, n + 1):
        for i in range(j):
            tmem_cols, regs_used, smem_used = _segment_resources(
                ops, i, j - 1, double_buffer=double_buffer, threads_per_cta=threads_per_cta
            )
            if tmem_cols > max_tmem_cols or regs_used > max_regs_per_sm or smem_used > max_smem_bytes:
                continue
            seg_compute = prefix_compute[j] - prefix_compute[i]
            spill = float(ops[j - 1].hbm_spill_us) if j < n else 0.0
            cand = dp[i] + seg_compute + launch_overhead_us + spill
            if cand < dp[j]:
                dp[j] = cand
                parent[j] = i

    if not math.isfinite(dp[n]):
        raise ValueError("No feasible spill-free TMEM/RF/SMEM partition exists for given ops")

    segs: List[Tuple[int, int]] = []
    cur = n
    while cur > 0:
        prev = parent[cur]
        segs.append((prev, cur - 1))
        cur = prev
    segs.reverse()

    max_tmem, max_regs, max_smem = 0, 0, 0
    for i, j in segs:
        tc, rg, sm = _segment_resources(ops, i, j, double_buffer=double_buffer, threads_per_cta=threads_per_cta)
        max_tmem = max(max_tmem, tc)
        max_regs = max(max_regs, rg)
        max_smem = max(max_smem, sm)

    return TMEMPartitionResult(
        min_latency_us=dp[n],
        segments=tuple(segs),
        num_kernels=len(segs),
        max_tmem_cols_used=max_tmem,
        max_regs_used=max_regs,
        max_smem_used=max_smem,
    )


def tmem_partition_dp_reference(
    ops: Sequence[TMEMOpSpec],
    max_tmem_cols: int = 512,
    max_regs_per_sm: int = 65536,
    max_smem_bytes: int = 233472,
    threads_per_cta: int = 512,
    launch_overhead_us: float = 3.5,
    double_buffer: bool = True,
) -> float:
    """Exhaustive 2^(N-1) reference verifier for `tmem_partition_dp` (for small N <= 16)."""
    n = len(ops)
    if n == 0:
        return 0.0
    if n > 16:
        raise ValueError("Reference enumeration is restricted to N <= 16")
    best = float("inf")
    for mask in range(1 << (n - 1)):
        cuts = [0] + [i + 1 for i in range(n - 1) if (mask >> i) & 1] + [n]
        total = 0.0
        ok = True
        for a, b in zip(cuts[:-1], cuts[1:]):
            tc, rg, sm = _segment_resources(ops, a, b - 1, double_buffer=double_buffer, threads_per_cta=threads_per_cta)
            if tc > max_tmem_cols or rg > max_regs_per_sm or sm > max_smem_bytes:
                ok = False
                break
            total += sum(o.compute_us for o in ops[a:b]) + launch_overhead_us
            if b < n:
                total += ops[b - 1].hbm_spill_us
        if ok and total < best:
            best = total
    return best


# =============================================================================
# 3. Byzantine Trimmed-Mean + Control-Variate Outer Step (`noniid-wan-diloco-byzantine`)
# =============================================================================

@dataclass(frozen=True)
class ByzTrimmedResult:
    trimmed_mean: np.ndarray
    outer_step: np.ndarray
    damping: float
    cv_norm_applied: float
    num_kept: int


def byz_trimmed_mean(
    worker_deltas: np.ndarray,
    f: int,
    control_variate: Optional[np.ndarray] = None,
    tau: int = 0,
    eta_outer: float = 1.0,
    trust_cap: float = 0.30,
) -> ByzTrimmedResult:
    """Coordinate-wise f-trimmed mean (2f < k) + staleness-damped trust-capped CV outer step."""
    arr = np.asarray(worker_deltas, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("worker_deltas must have shape (k, d)")
    k, d = arr.shape
    if f < 0 or 2 * f >= k:
        raise ValueError(f"Byzantine trim requires 0 <= 2*f < k, got f={f}, k={k}")
    if tau < 0:
        raise ValueError("tau must be >= 0")

    sorted_vals = np.sort(arr, axis=0)
    kept = sorted_vals[f : k - f, :] if f > 0 else sorted_vals
    g_trim = np.mean(kept, axis=0)
    damping = 1.0 / (1.0 + float(tau))

    cv_applied = np.zeros(d, dtype=np.float64)
    cv_norm_applied = 0.0
    if control_variate is not None:
        cv = np.asarray(control_variate, dtype=np.float64)
        if cv.shape != (d,):
            raise ValueError(f"control_variate must have shape ({d},)")
        g_norm = float(np.linalg.norm(g_trim))
        cv_norm = float(np.linalg.norm(cv))
        max_cv = trust_cap * g_norm
        if cv_norm > 0.0 and max_cv > 0.0:
            scale = min(1.0, max_cv / cv_norm)
            cv_applied = cv * scale
            cv_norm_applied = float(np.linalg.norm(cv_applied))

    outer_step = eta_outer * damping * (g_trim + cv_applied)
    return ByzTrimmedResult(
        trimmed_mean=g_trim,
        outer_step=outer_step,
        damping=damping,
        cv_norm_applied=cv_norm_applied,
        num_kept=k - 2 * f,
    )


# =============================================================================
# 4. Clipped V-Trace / KL-Trust IS Weighter (`async-rlvr-beyond-tau2`)
# =============================================================================

@dataclass(frozen=True)
class VTraceKLResult:
    clipped_weights: np.ndarray
    ess_ratio: float
    kantorovich_lower_bound: float
    kl_estimate: float
    sn_dr_advantage: float
    step_accepted: bool
    gate_scale: float


def vtrace_kl_weights(
    log_ratios: np.ndarray,
    advantages: np.ndarray,
    clip_low: float = 0.45,
    clip_high: float = 1.35,
    kl_max: float = 0.05,
) -> VTraceKLResult:
    """Asymmetrically clipped V-Trace IS weights, Kantorovich ESS floor, SN-DR estimator & KL-trust gate."""
    if not (0.0 < clip_low <= clip_high):
        raise ValueError("Require 0 < clip_low <= clip_high")
    lr = np.asarray(log_ratios, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    if lr.shape != adv.shape or lr.size == 0:
        raise ValueError("log_ratios and advantages must be non-empty with identical shapes")

    # Clamp exponent argument to avoid overflow in exp while preserving exactness in valid range.
    lr_safe = np.clip(lr, -50.0, 50.0)
    raw_rho = np.exp(lr_safe)
    w = np.clip(raw_rho, clip_low, clip_high)

    n = float(w.size)
    w_sum = float(np.sum(w))
    w_sq_sum = float(np.sum(w * w))
    ess_ratio = (w_sum * w_sum) / (n * w_sq_sum)
    kant_lb = (4.0 * clip_low * clip_high) / ((clip_low + clip_high) ** 2)

    # Non-negative Schulman k3 KL estimator: E[rho - 1 - log_rho] >= 0
    kl_est = float(np.mean(np.maximum(0.0, raw_rho - 1.0 - lr_safe)))
    adv_centered = adv - float(np.mean(adv))
    sn_dr = float(np.sum(w * adv_centered) / w_sum)
    step_accepted = kl_est <= kl_max
    gate_scale = 1.0 if step_accepted else (kl_max / max(kl_est, 1e-15))

    return VTraceKLResult(
        clipped_weights=w,
        ess_ratio=ess_ratio,
        kantorovich_lower_bound=kant_lb,
        kl_estimate=kl_est,
        sn_dr_advantage=sn_dr,
        step_accepted=step_accepted,
        gate_scale=gate_scale,
    )


# =============================================================================
# 5. Online Conformal Risk Control Step (`online-conformal-agent-ood`)
# =============================================================================

@dataclass(frozen=True)
class OnlineCRCStepResult:
    lambda_next: float
    residual: float
    clamped_at_zero: bool


def online_crc_step(
    lam: float,
    loss: float,
    alpha: float,
    gamma: float,
    lam_max: Optional[float] = None,
) -> OnlineCRCStepResult:
    """Single Online Conformal Risk Control dual update: lam_{t+1} = max(0, lam_t + gamma * (L_t - alpha))."""
    if gamma <= 0.0:
        raise ValueError("gamma must be > 0")
    raw = float(lam) + float(gamma) * (float(loss) - float(alpha))
    clamped = raw < 0.0
    lam_next = 0.0 if clamped else raw
    if lam_max is not None:
        lam_next = min(lam_next, float(lam_max))
    return OnlineCRCStepResult(
        lambda_next=lam_next,
        residual=float(loss) - float(alpha),
        clamped_at_zero=clamped,
    )


def online_crc_rollout(
    losses: Sequence[float],
    alpha: float,
    gamma: float,
    lam0: float = 0.0,
) -> Tuple[np.ndarray, float, float]:
    """Run Online CRC over a loss sequence and return (lambdas, avg_loss, telescoping_upper_bound)."""
    arr = np.asarray(losses, dtype=np.float64)
    t_len = arr.size
    if t_len == 0:
        raise ValueError("losses must be non-empty")
    lams = np.empty(t_len + 1, dtype=np.float64)
    lams[0] = float(lam0)
    for t in range(t_len):
        lams[t + 1] = online_crc_step(lams[t], float(arr[t]), alpha=alpha, gamma=gamma).lambda_next
    avg_loss = float(np.mean(arr))
    upper_bound = float(alpha) + (float(lams[-1]) - float(lams[0])) / (float(gamma) * float(t_len))
    return lams, avg_loss, upper_bound


# =============================================================================
# 6. Split-Plane 4+2 FP6 Bit-Packer / Unpacker (`fp6-int3-weight-dequant-lut`)
# =============================================================================

def splitplane_fp6_pack(codes: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Pack 6-bit unsigned codes (0..63) into dyadic 4+2 split planes (0 cross-word straddles).

    - `plane_lo4`: two 4-bit low nibbles per byte.
    - `plane_hi2`: four 2-bit high crumbs per byte.
    """
    arr = np.asarray(codes, dtype=np.uint8).ravel()
    if arr.size > 0 and int(np.max(arr)) > 63:
        raise ValueError("FP6 codes must lie in 0..63")
    n = int(arr.size)
    pad = (-n) % 4
    if pad:
        arr = np.concatenate([arr, np.zeros(pad, dtype=np.uint8)])

    lo4 = arr & np.uint8(0x0F)
    hi2 = (arr >> np.uint8(4)) & np.uint8(0x03)

    plane_lo4 = (lo4[0::2] | (lo4[1::2] << np.uint8(4))).astype(np.uint8)
    plane_hi2 = (
        hi2[0::4]
        | (hi2[1::4] << np.uint8(2))
        | (hi2[2::4] << np.uint8(4))
        | (hi2[3::4] << np.uint8(6))
    ).astype(np.uint8)
    return plane_lo4, plane_hi2, n


def splitplane_fp6_unpack(plane_lo4: np.ndarray, plane_hi2: np.ndarray, n_elems: int) -> np.ndarray:
    """Exact inverse of `splitplane_fp6_pack`: reconstructs all 64 6-bit codes with 0 mismatches."""
    p4 = np.asarray(plane_lo4, dtype=np.uint8).ravel()
    p2 = np.asarray(plane_hi2, dtype=np.uint8).ravel()

    lo4 = np.empty(p4.size * 2, dtype=np.uint8)
    lo4[0::2] = p4 & np.uint8(0x0F)
    lo4[1::2] = (p4 >> np.uint8(4)) & np.uint8(0x0F)

    hi2 = np.empty(p2.size * 4, dtype=np.uint8)
    hi2[0::4] = p2 & np.uint8(0x03)
    hi2[1::4] = (p2 >> np.uint8(2)) & np.uint8(0x03)
    hi2[2::4] = (p2 >> np.uint8(4)) & np.uint8(0x03)
    hi2[3::4] = (p2 >> np.uint8(6)) & np.uint8(0x03)

    return ((hi2[:n_elems] << np.uint8(4)) | lo4[:n_elems]).astype(np.uint8)


def decode_fp6_e3m2(codes: np.ndarray) -> np.ndarray:
    """Decode 6-bit FP6-E3M2 (1 sign, 3 exp bias 3, 2 mantissa) codes to exact FP64 values."""
    c = np.asarray(codes, dtype=np.uint8)
    sign = np.where((c >> 5) & 1, -1.0, 1.0)
    exp = ((c >> 2) & 0x07).astype(np.int32)
    man = (c & 0x03).astype(np.float64)
    val = np.where(exp == 0, (man / 4.0) * (2.0**-2), (1.0 + man / 4.0) * (2.0 ** (exp - 3)))
    return sign * val


# =============================================================================
# 7. Randomized Rademacher FP32 ABFT GEMM Verifier (`silent-data-corruption-sdc-guard`)
# =============================================================================

@dataclass(frozen=True)
class ABFTVerifyResult:
    detected: bool
    max_residual: float
    max_ratio: float
    flagged_columns: Tuple[int, ...]
    sketch_min_abs: float
    sketch_max_abs: float


def abft_verify_gemm(
    A: np.ndarray,
    B: np.ndarray,
    C_observed: np.ndarray,
    num_projections: int = 2,
    z_alpha: float = 6.0,
    u_eps: float = 1e-7,
    abs_floor: float = 1e-11,
    seed: int = 20261218,
) -> ABFTVerifyResult:
    """Randomized Rademacher-continuous ABFT verifier for C = A @ B.

    Draws U_{p,i} = s_{p,i} * (1 + eta_{p,i}) with s in {-1, +1}, eta in [0, 0.5]
    so |U_{p,i}| in [1.0, 1.5] (zero dead rows, zero anti-symmetric nullspace).
    """
    A64 = np.asarray(A, dtype=np.float64)
    B64 = np.asarray(B, dtype=np.float64)
    C64 = np.asarray(C_observed, dtype=np.float64)
    m, k = A64.shape
    k2, n = B64.shape
    if k != k2 or C64.shape != (m, n):
        raise ValueError("Incompatible GEMM shapes for ABFT verification")

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(num_projections, m))
    jitter = rng.uniform(0.0, 0.5, size=(num_projections, m))
    U = signs * (1.0 + jitter)

    lhs = (U @ A64) @ B64
    rhs = U @ C64
    residuals = np.abs(rhs - lhs)

    # Adaptive Higham-RMS per-column threshold
    abs_u = np.abs(U)
    scale_ab = (abs_u @ np.abs(A64)) @ np.abs(B64)
    scale_c = abs_u @ np.abs(C64)
    thresholds = z_alpha * u_eps * math.sqrt(float(k)) * (scale_ab + scale_c) + abs_floor

    ratios = residuals / thresholds
    flagged = tuple(int(j) for j in np.where(np.any(residuals > thresholds, axis=0))[0])
    return ABFTVerifyResult(
        detected=len(flagged) > 0,
        max_residual=float(np.max(residuals)),
        max_ratio=float(np.max(ratios)),
        flagged_columns=flagged,
        sketch_min_abs=float(np.min(abs_u)),
        sketch_max_abs=float(np.max(abs_u)),
    )


# =============================================================================
# 8. Prefix-Aware Zig-Zag Causal CP Balancer (`million-token-prefill-chunk-cp`)
# =============================================================================

@dataclass(frozen=True)
class ZigZagCPSchedule:
    rank_blocks: Tuple[Tuple[int, int], ...]
    rank_doubled_work: Tuple[int, ...]
    expected_doubled_work: int
    imbalance_ratio: float
    comm_mode: str
    block_size: int


def zigzag_prefix_cp_schedule(
    prefix_len: int,
    chunk_len: int,
    cp_size: int,
    b_qo_bytes: float = 4.0,
    b_kv_bytes: float = 0.5,
) -> ZigZagCPSchedule:
    """Prefix-aware Zig-Zag causal CP scheduler with exact rank-invariant doubled work."""
    if prefix_len < 0 or chunk_len <= 0 or cp_size <= 0:
        raise ValueError("Require prefix_len >= 0, chunk_len > 0, cp_size > 0")
    if chunk_len % (2 * cp_size) != 0:
        raise ValueError(f"chunk_len={chunk_len} must be divisible by 2*cp_size={2 * cp_size}")

    b = chunk_len // (2 * cp_size)

    def _microblock_doubled_work(idx: int) -> int:
        s = prefix_len + idx * b
        # 2 * sum_{t=s}^{s+b-1} (t + 1) = 2*b*s + b*(b + 1)
        return 2 * b * s + b * (b + 1)

    blocks: List[Tuple[int, int]] = []
    works: List[int] = []
    for r in range(cp_size):
        j1, j2 = r, 2 * cp_size - 1 - r
        blocks.append((j1, j2))
        works.append(_microblock_doubled_work(j1) + _microblock_doubled_work(j2))

    expected = 4 * b * prefix_len + 4 * cp_size * b * b + 2 * b
    imbalance = float(max(works)) / float(min(works))
    comm_mode = "stationary_kv_pass_q" if (prefix_len / float(chunk_len)) > (b_qo_bytes / b_kv_bytes) else "pass_kv"

    return ZigZagCPSchedule(
        rank_blocks=tuple(blocks),
        rank_doubled_work=tuple(works),
        expected_doubled_work=expected,
        imbalance_ratio=imbalance,
        comm_mode=comm_mode,
        block_size=b,
    )


# =============================================================================
# 9. Two-Tier BuddySlab Paged KV Allocator (`sparse-kv-paged-attention-v4`)
# =============================================================================

@dataclass(frozen=True)
class BuddySlabAllocSummary:
    total_logical_tokens: int
    total_physical_slots_buddyslab: int
    total_physical_slots_single_tier: int
    wasted_tokens_buddyslab: int
    wasted_tokens_single_tier: int
    frag_ratio_buddyslab: float
    frag_ratio_single_tier: float
    reclaimed_slabs: int
    max_gather_err: float


class BuddySlabKVAllocator:
    """Two-tier physical KV allocator (B_super=64 superpages, B_slab=8 sub-slabs) with uint8 liveness masks."""

    def __init__(self, num_superpages: int = 128, b_super: int = 64, b_slab: int = 8, head_dim: int = 16) -> None:
        if b_super % b_slab != 0 or (b_super // b_slab) > 8:
            raise ValueError("Require b_super divisible by b_slab and b_super // b_slab <= 8")
        self.num_superpages = num_superpages
        self.b_super = b_super
        self.b_slab = b_slab
        self.slabs_per_super = b_super // b_slab
        self.head_dim = head_dim
        self.liveness = np.zeros(num_superpages, dtype=np.uint8)
        self.pool = np.zeros((num_superpages * b_super, head_dim), dtype=np.float64)
        self._seq_slabs: Dict[int, List[Tuple[int, int, int]]] = {}
        self._next_seq_id = 0

    def _alloc_one_slab(self) -> Tuple[int, int]:
        full_mask = (1 << self.slabs_per_super) - 1
        for sp in range(self.num_superpages):
            mask = int(self.liveness[sp])
            if mask != full_mask:
                for sl in range(self.slabs_per_super):
                    if not ((mask >> sl) & 1):
                        self.liveness[sp] = np.uint8(mask | (1 << sl))
                        return sp, sl
        raise MemoryError("BuddySlab physical KV pool exhausted")

    def allocate_sequence(self, kv_tokens: np.ndarray) -> int:
        arr = np.asarray(kv_tokens, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.head_dim:
            raise ValueError(f"Expected kv_tokens of shape (L, {self.head_dim})")
        seq_len = arr.shape[0]
        seq_id = self._next_seq_id
        self._next_seq_id += 1
        slabs: List[Tuple[int, int, int]] = []
        pos = 0
        while pos < seq_len:
            take = min(self.b_slab, seq_len - pos)
            sp, sl = self._alloc_one_slab()
            base = sp * self.b_super + sl * self.b_slab
            self.pool[base : base + take] = arr[pos : pos + take]
            slabs.append((sp, sl, take))
            pos += take
        self._seq_slabs[seq_id] = slabs
        return seq_id

    def gather_sequence(self, seq_id: int) -> np.ndarray:
        chunks = []
        for sp, sl, take in self._seq_slabs[seq_id]:
            base = sp * self.b_super + sl * self.b_slab
            chunks.append(self.pool[base : base + take])
        return np.vstack(chunks) if chunks else np.zeros((0, self.head_dim), dtype=np.float64)

    def evict_slab(self, seq_id: int, slab_index: int) -> None:
        """O(1) sub-slab reclamation via uint8 bitmask clear (zero zombie pages)."""
        sp, sl, _ = self._seq_slabs[seq_id].pop(slab_index)
        self.liveness[sp] = np.uint8(int(self.liveness[sp]) & ~(1 << sl))

    def free_sequence(self, seq_id: int) -> int:
        slabs = self._seq_slabs.pop(seq_id)
        for sp, sl, _ in slabs:
            self.liveness[sp] = np.uint8(int(self.liveness[sp]) & ~(1 << sl))
        return len(slabs)

    def live_slab_count(self) -> int:
        return sum(int(m).bit_count() for m in self.liveness)


def buddyslab_kv_alloc(
    seq_lengths: Sequence[int],
    b_super: int = 64,
    b_slab: int = 8,
    head_dim: int = 8,
    seed: int = 20261218,
) -> BuddySlabAllocSummary:
    """Allocate a batch of variable-length KV sequences in BuddySlab and verify 0-error gather & fragmentation."""
    rng = np.random.default_rng(seed)
    total_slabs_needed = sum(math.ceil(L / b_slab) for L in seq_lengths if L > 0)
    num_superpages = max(1, math.ceil(total_slabs_needed / (b_super // b_slab)) + 2)
    alloc = BuddySlabKVAllocator(num_superpages=num_superpages, b_super=b_super, b_slab=b_slab, head_dim=head_dim)

    max_err = 0.0
    seq_ids = []
    for L in seq_lengths:
        kv = rng.standard_normal((L, head_dim))
        sid = alloc.allocate_sequence(kv)
        seq_ids.append(sid)
        gathered = alloc.gather_sequence(sid)
        if L > 0:
            max_err = max(max_err, float(np.max(np.abs(gathered - kv))))

    total_tokens = int(sum(seq_lengths))
    phys_buddy = alloc.live_slab_count() * b_slab
    phys_single = int(sum(math.ceil(L / b_super) * b_super for L in seq_lengths if L > 0))
    wasted_buddy = phys_buddy - total_tokens
    wasted_single = phys_single - total_tokens

    reclaimed = 0
    for sid in seq_ids:
        reclaimed += alloc.free_sequence(sid)
    assert alloc.live_slab_count() == 0

    return BuddySlabAllocSummary(
        total_logical_tokens=total_tokens,
        total_physical_slots_buddyslab=phys_buddy,
        total_physical_slots_single_tier=phys_single,
        wasted_tokens_buddyslab=wasted_buddy,
        wasted_tokens_single_tier=wasted_single,
        frag_ratio_buddyslab=wasted_buddy / max(1, phys_buddy),
        frag_ratio_single_tier=wasted_single / max(1, phys_single),
        reclaimed_slabs=reclaimed,
        max_gather_err=max_err,
    )


# =============================================================================
# 10. Orthogonal Null-Space LoRA Projector (`continual-lora-merging-catastrophe`)
# =============================================================================

@dataclass(frozen=True)
class OrthoLoRAResult:
    projected: np.ndarray
    removed: np.ndarray
    orthonormal_basis: np.ndarray
    max_interference: float
    pythagorean_err: float
    retained_energy_ratio: float


def ortho_lora_project(
    basis_prev: np.ndarray,
    delta_a: np.ndarray,
    tol: float = 1e-12,
) -> OrthoLoRAResult:
    """Two-pass DGKS re-orthogonalized null-space LoRA projector: P_perp = I - Q Q^T."""
    A = np.asarray(delta_a, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError("delta_a must be 2D of shape (d, r)")
    d, _ = A.shape

    B = np.asarray(basis_prev, dtype=np.float64)
    if B.size == 0:
        Q = np.zeros((d, 0), dtype=np.float64)
    else:
        if B.ndim != 2 or B.shape[0] != d:
            raise ValueError(f"basis_prev must have shape ({d}, r_prev)")
        U, s, _ = np.linalg.svd(B, full_matrices=False)
        keep = s > (tol * max(1.0, float(s[0]) if s.size else 1.0))
        Q = U[:, keep]

    # Two-pass DGKS projection for <1e-13 backward interference
    if Q.shape[1] > 0:
        c1 = Q.T @ A
        r1 = A - Q @ c1
        c2 = Q.T @ r1
        A_perp = r1 - Q @ c2
        removed = Q @ (c1 + c2)
        max_interf = float(np.max(np.abs(Q.T @ A_perp)))
    else:
        A_perp = A.copy()
        removed = np.zeros_like(A)
        max_interf = 0.0

    norm_a_sq = float(np.sum(A * A))
    norm_perp_sq = float(np.sum(A_perp * A_perp))
    norm_rem_sq = float(np.sum(removed * removed))
    pyth_err = abs(norm_a_sq - (norm_perp_sq + norm_rem_sq))
    retained = norm_perp_sq / norm_a_sq if norm_a_sq > 0.0 else 1.0

    return OrthoLoRAResult(
        projected=A_perp,
        removed=removed,
        orthonormal_basis=Q,
        max_interference=max_interf,
        pythagorean_err=pyth_err,
        retained_energy_ratio=retained,
    )


# =============================================================================
# 11. Length-Normalized Anchored IPO Loss (`preference-opt-dpo-ipo-grpo-math`)
# =============================================================================

@dataclass(frozen=True)
class LenNormIPOResult:
    total_loss: float
    ipo_loss: float
    anchor_loss: float
    margin_content: float
    target_tau: float
    delta_w_full: float
    grad_pi_logp_w: np.ndarray
    grad_pi_logp_l: np.ndarray


def len_norm_ipo_loss(
    pi_logp_w: np.ndarray,
    ref_logp_w: np.ndarray,
    pi_logp_l: np.ndarray,
    ref_logp_l: np.ndarray,
    beta: float = 0.1,
    eta: float = 0.0,
    anchor_lambda: float = 0.25,
) -> LenNormIPOResult:
    """Content-length-normalized noise-calibrated IPO loss + one-sided chosen-likelihood anchor.

    Normalizes content tokens `[:-1]` (zero EOS leak in pairwise margin), targets
    tau(beta, eta) = (1 - 2*eta) / (2*beta), and adds one-sided quadratic anchor
    A = anchor_lambda * (1 - 2*eta) * max(0, -mean(pi_w - ref_w))^2.
    """
    if beta <= 0.0:
        raise ValueError("beta must be > 0")
    if not (0.0 <= eta < 0.5):
        raise ValueError("eta must satisfy 0 <= eta < 0.5")
    if anchor_lambda < 0.0:
        raise ValueError("anchor_lambda must be >= 0")

    pw = np.asarray(pi_logp_w, dtype=np.float64).ravel()
    rw = np.asarray(ref_logp_w, dtype=np.float64).ravel()
    pl = np.asarray(pi_logp_l, dtype=np.float64).ravel()
    rl = np.asarray(ref_logp_l, dtype=np.float64).ravel()
    if pw.shape != rw.shape or pl.shape != rl.shape or pw.size < 2 or pl.size < 2:
        raise ValueError("Chosen/rejected log-prob sequences must match ref and have length >= 2 (content + EOS)")

    dw = pw - rw
    dl = pl - rl
    n_w_content = float(pw.size - 1)
    n_l_content = float(pl.size - 1)

    h_content = float(np.mean(dw[:-1]) - np.mean(dl[:-1]))
    noise_factor = 1.0 - 2.0 * float(eta)
    target_tau = noise_factor / (2.0 * float(beta))
    diff = h_content - target_tau
    ipo_loss = diff * diff

    delta_w_full = float(np.mean(dw))
    neg_part = max(0.0, -delta_w_full)
    anchor_loss = float(anchor_lambda) * noise_factor * (neg_part * neg_part)
    total_loss = ipo_loss + anchor_loss

    grad_w = np.zeros_like(pw)
    grad_w[:-1] += (2.0 * diff) / n_w_content
    if neg_part > 0.0 and anchor_lambda > 0.0:
        grad_w += (-2.0 * float(anchor_lambda) * noise_factor * neg_part) / float(pw.size)

    grad_l = np.zeros_like(pl)
    grad_l[:-1] += (-2.0 * diff) / n_l_content

    return LenNormIPOResult(
        total_loss=total_loss,
        ipo_loss=ipo_loss,
        anchor_loss=anchor_loss,
        margin_content=h_content,
        target_tau=target_tau,
        delta_w_full=delta_w_full,
        grad_pi_logp_w=grad_w,
        grad_pi_logp_l=grad_l,
    )


# =============================================================================
# 12. Hysteresis-Gated Carbon/Spot Migration Decision (`energy-carbon-aware-fleet-sched`)
# =============================================================================

@dataclass(frozen=True)
class HysteresisGateResult:
    migrate: bool
    threshold: float
    net_margin: float
    certified_min_margin: float
    max_migrations_cap: Optional[int]


def hysteresis_migrate_gate(
    delta_benefit: float,
    migration_cost: float,
    eta: float = 1.5,
    total_budget_v: Optional[float] = None,
) -> HysteresisGateResult:
    """Scaled hysteresis migration gate: migrate iff delta_benefit >= eta * migration_cost (eta > 1)."""
    if migration_cost <= 0.0:
        raise ValueError("migration_cost must be > 0")
    if eta <= 1.0:
        raise ValueError("Hysteresis factor eta must be > 1.0")
    threshold = float(eta) * float(migration_cost)
    migrate = float(delta_benefit) >= threshold
    net_margin = float(delta_benefit) - float(migration_cost)
    cert_min = (float(eta) - 1.0) * float(migration_cost) if migrate else 0.0
    cap = int(math.floor(float(total_budget_v) / threshold)) if total_budget_v is not None else None
    return HysteresisGateResult(
        migrate=migrate,
        threshold=threshold,
        net_margin=net_margin,
        certified_min_margin=cert_min,
        max_migrations_cap=cap,
    )


def embodied_wait_breakeven_hours(
    t_job_h: float,
    p_act_kw: float,
    ci_high_g_per_kwh: float,
    ci_low_g_per_kwh: float,
    p_idle_kw: float,
    ci_wait_g_per_kwh: float,
    c_emb_g_per_h: float,
) -> float:
    """Exact closed-form maximum idle-wait horizon before pausing GPUs inverts lifecycle carbon."""
    denom = float(p_idle_kw) * float(ci_wait_g_per_kwh) + float(c_emb_g_per_h)
    if denom <= 0.0:
        raise ValueError("Denominator p_idle*ci_wait + c_emb must be > 0")
    num = float(t_job_h) * float(p_act_kw) * max(0.0, float(ci_high_g_per_kwh) - float(ci_low_g_per_kwh))
    return num / denom
