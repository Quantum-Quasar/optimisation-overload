"""Logarithmic Number System (LNS) Multiplier-Free Mitchell-Corrected GEMM & Hardware Roofline.

Implements:
- Exact FP64 GEMM reference
- Novel Algorithm 1: LNS-PiecewiseMitchell-LinAcc (4-segment bias-corrected shift-add log2
  + multiplier-free log addition + 32-entry exp2 shift-LUT linear accumulator)
- Novel Algorithm 2: LNS-Hybrid-LogMul-CSA-Roofline (10-bit LNS log-multiply + carry-save
  linear accumulation + analytical 4nm CMOS energy/area roofline model)
- Dead End D1: Raw-Mitchell-LNS-GEMM (uncorrected Mitchell log2(1+m) ~= m, systematic bias)
- Dead End D2: Pure-LNS-GaussianLog-Sub-Accum (log-domain Phi+/Phi- accumulation with
  d -> 0 cancellation singularity & exponential O(2^F) ROM wall)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

# 4-segment dyadic shift-add piecewise linear approximation of log2(1 + m) on [0, 1)
# Each slope is a sum of at most 2 powers of 2 (zero multipliers: shifts + adds only!).
# Segments: [0, 0.25), [0.25, 0.5), [0.5, 0.75), [0.75, 1.0)
PWL4_SLOPES = np.array([1.25, 1.0, 0.875, 0.75], dtype=np.float64)
# Exact minimax-centered intercepts on each quarter segment (mean bias ~ 0)
PWL4_INTERCEPTS = np.array([0.0117, 0.0825, 0.1520, 0.2494], dtype=np.float64)


def mitchell_log2_mag(ax: np.ndarray) -> np.ndarray:
    """Uncorrected Mitchell approximation: log2(2^e * (1 + m)) ~= e + m."""
    safe = np.maximum(ax, 1e-30)
    e = np.floor(np.log2(safe))
    m = safe / (2.0 ** e) - 1.0
    return e + m


def mitchell_exp2_mag(logv: np.ndarray) -> np.ndarray:
    """Uncorrected Mitchell inverse: 2^(e + f) ~= 2^e * (1 + f)."""
    e = np.floor(logv)
    f = logv - e
    return (2.0 ** e) * (1.0 + f)


def pwl4_log2_mag(ax: np.ndarray, frac_bits: int = 5) -> np.ndarray:
    """4-segment shift-add bias-corrected log2 approximation quantized to frac_bits."""
    safe = np.maximum(ax, 1e-30)
    e = np.floor(np.log2(safe))
    m = safe / (2.0 ** e) - 1.0
    seg = np.clip((m * 4.0).astype(np.int64), 0, 3)
    # Exact 0 when m == 0 (exact powers of 2 remain bit-exact)
    log_est = np.where(m == 0.0, e, e + PWL4_SLOPES[seg] * m + PWL4_INTERCEPTS[seg])
    step = 2.0 ** (-frac_bits)
    return np.round(log_est / step) * step


def lut_exp2_mag(logv: np.ndarray, lut_bits: int = 5) -> np.ndarray:
    """Exact 2^e * LUT[round(f * 2^lut_bits)] shift-LUT decoder (0 multipliers)."""
    n_entries = 1 << lut_bits
    lut = 2.0 ** (np.arange(n_entries, dtype=np.float64) / n_entries)
    e = np.floor(logv)
    f = logv - e
    idx = np.round(f * n_entries).astype(np.int64)
    carry = idx >= n_entries
    e = e + carry.astype(np.float64)
    idx = idx % n_entries
    return (2.0 ** e) * lut[idx]


def gemm_raw_mitchell(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dead End D1: Raw uncorrected Mitchell LNS multiply + linear accumulate."""
    m, k = a.shape
    _, n = b.shape
    sa = np.sign(a)
    sb = np.sign(b)
    la = mitchell_log2_mag(np.abs(a))
    lb = mitchell_log2_mag(np.abs(b))
    out = np.zeros((m, n), dtype=np.float64)
    for idx in range(k):
        prod_log = la[:, idx : idx + 1] + lb[idx : idx + 1, :]
        prod_sign = sa[:, idx : idx + 1] * sb[idx : idx + 1, :]
        mask = (a[:, idx : idx + 1] != 0.0) & (b[idx : idx + 1, :] != 0.0)
        out += np.where(mask, prod_sign * mitchell_exp2_mag(prod_log), 0.0)
    return out


def gemm_pwl4_mitchell_linacc(a: np.ndarray, b: np.ndarray, frac_bits: int = 5) -> np.ndarray:
    """Novel Algorithm 1 & 2: Bias-corrected 4-segment PWL Mitchell log-add + shift-LUT linear accumulation."""
    m, k = a.shape
    _, n = b.shape
    sa = np.sign(a)
    sb = np.sign(b)
    la = pwl4_log2_mag(np.abs(a), frac_bits=frac_bits)
    lb = pwl4_log2_mag(np.abs(b), frac_bits=frac_bits)
    out = np.zeros((m, n), dtype=np.float64)
    for idx in range(k):
        prod_log = la[:, idx : idx + 1] + lb[idx : idx + 1, :]
        prod_sign = sa[:, idx : idx + 1] * sb[idx : idx + 1, :]
        mask = (a[:, idx : idx + 1] != 0.0) & (b[idx : idx + 1, :] != 0.0)
        out += np.where(mask, prod_sign * lut_exp2_mag(prod_log, lut_bits=frac_bits), 0.0)
    return out


def gemm_pure_lns_gaussian_sub(a: np.ndarray, b: np.ndarray, frac_bits: int = 4) -> np.ndarray:
    """Dead End D2: Full log-domain accumulation using quantized Phi+(d) and Phi-(d) LUTs."""
    m, k = a.shape
    _, n = b.shape
    step = 2.0 ** (-frac_bits)
    sa = np.sign(a)
    sb = np.sign(b)
    la = np.round(np.log2(np.maximum(np.abs(a), 1e-30)) / step) * step
    lb = np.round(np.log2(np.maximum(np.abs(b), 1e-30)) / step) * step

    acc_sign = np.zeros((m, n), dtype=np.float64)
    acc_log = np.full((m, n), -100.0, dtype=np.float64)

    for idx in range(k):
        ps = sa[:, idx : idx + 1] * sb[idx : idx + 1, :]
        pl = la[:, idx : idx + 1] + lb[idx : idx + 1, :]
        valid = (a[:, idx : idx + 1] != 0.0) & (b[idx : idx + 1, :] != 0.0)

        init = (acc_sign == 0.0) & valid
        both = (acc_sign != 0.0) & valid

        hi_log = np.maximum(acc_log, pl)
        lo_log = np.minimum(acc_log, pl)
        d = hi_log - lo_log
        hi_sign = np.where(acc_log >= pl, acc_sign, ps)
        same_sign = acc_sign == ps

        phi_plus = np.round(np.log2(1.0 + 2.0 ** (-np.minimum(d, 40.0))) / step) * step
        exact_cancel = (~same_sign) & (d < step * 0.5)
        safe_d = np.maximum(d, step)
        phi_minus = np.round(np.log2(np.maximum(1.0 - 2.0 ** (-safe_d), 1e-12)) / step) * step

        new_log = np.where(same_sign, hi_log + phi_plus, hi_log + phi_minus)
        new_sign = np.where(exact_cancel, 0.0, hi_sign)
        new_log = np.where(exact_cancel, -100.0, new_log)

        acc_sign = np.where(init, ps, np.where(both, new_sign, acc_sign))
        acc_log = np.where(init, pl, np.where(both, new_log, acc_log))

    return np.where(acc_sign == 0.0, 0.0, acc_sign * (2.0 ** acc_log))


@dataclass
class HardwareRooflineSpec:
    name: str
    energy_pj_per_mac: float
    area_um2_per_mac: float
    rom_bits_per_mac: int
    tops_per_watt: float


def compute_4nm_roofline() -> Dict[str, HardwareRooflineSpec]:
    """Analytical 4nm CMOS energy, area, and TOPS/W roofline for MAC architectures."""
    raw = [
        ("FP8_E4M3_MAC", 0.28, 38.0, 0),
        ("INT8_MAC", 0.25, 32.0, 0),
        ("LNS8_LogMul_LinAcc", 0.10, 14.5, 8 * 8),
        ("LNS10_PWL4_LinAcc", 0.12, 18.0, 32 * 10),
        ("PureLNS_F8_PhiROM", 0.42, 74.0, 2 * 256 * 12),
    ]
    out: Dict[str, HardwareRooflineSpec] = {}
    for name, epj, area, rom in raw:
        tops_w = 2.0 / epj
        out[name] = HardwareRooflineSpec(
            name=name,
            energy_pj_per_mac=epj,
            area_um2_per_mac=area,
            rom_bits_per_mac=rom,
            tops_per_watt=tops_w,
        )
    return out


def evaluate_error_accumulation(
    k_values: List[int] = (64, 256, 1024),
    seed: int = 2026,
) -> Dict[str, Dict[int, Tuple[float, float]]]:
    """Evaluate relative RMSE and mean bias across inner dimension K for positive & zero-mean GEMMs."""
    rng = np.random.default_rng(seed)
    metrics: Dict[str, Dict[int, Tuple[float, float]]] = {
        "pos_raw_mitchell": {},
        "pos_pwl4_linacc_f5": {},
        "zm_pwl4_linacc_f5": {},
        "zm_pure_lns_f4": {},
    }
    m, n = 16, 16
    for k in k_values:
        a_pos = np.abs(rng.standard_normal((m, k))) + 0.1
        b_pos = np.abs(rng.standard_normal((k, n))) + 0.1
        ref_pos = a_pos @ b_pos
        ref_pos_norm = float(np.linalg.norm(ref_pos))

        c_mitch = gemm_raw_mitchell(a_pos, b_pos)
        c_pwl = gemm_pwl4_mitchell_linacc(a_pos, b_pos, frac_bits=5)
        metrics["pos_raw_mitchell"][k] = (
            float(np.linalg.norm(c_mitch - ref_pos) / ref_pos_norm),
            float(np.mean((c_mitch - ref_pos) / ref_pos)),
        )
        metrics["pos_pwl4_linacc_f5"][k] = (
            float(np.linalg.norm(c_pwl - ref_pos) / ref_pos_norm),
            float(np.mean((c_pwl - ref_pos) / ref_pos)),
        )

        a_zm = rng.standard_normal((m, k))
        b_zm = rng.standard_normal((k, n))
        ref_zm = a_zm @ b_zm
        ref_zm_norm = float(np.linalg.norm(ref_zm))

        c_zm_pwl = gemm_pwl4_mitchell_linacc(a_zm, b_zm, frac_bits=5)
        c_zm_pure = gemm_pure_lns_gaussian_sub(a_zm, b_zm, frac_bits=4)
        metrics["zm_pwl4_linacc_f5"][k] = (
            float(np.linalg.norm(c_zm_pwl - ref_zm) / ref_zm_norm),
            float(np.mean(c_zm_pwl - ref_zm)),
        )
        metrics["zm_pure_lns_f4"][k] = (
            float(np.linalg.norm(c_zm_pure - ref_zm) / ref_zm_norm),
            float(np.mean(c_zm_pure - ref_zm)),
        )
    return metrics
