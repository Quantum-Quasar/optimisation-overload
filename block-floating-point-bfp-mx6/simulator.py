"""Shared-exponent Block Floating Point (MX6 / BFP-12) systolic array simulator.

Implements:
- Novel Algorithm 1: `MX6-DualTile-SharedExp-Systolic` (B=32 Hadamard-rotated 6-bit BFP + shared E8M0)
- Novel Algorithm 2: `BFP12-Hybrid-CSA-Pareto` (B=16 12-bit mantissa BFP + shared E8M0 CSA tree)
- Dead End D1: `Unrotated-LargeBlock-BFP-B128` (naive B=128 BFP without Hadamard on +-12sigma outliers)
- Dead End D2: `PerLane-ExpAlign-MX6-Naive` (MX6 in per-lane FP systolic PE with unamortized shifters)
- Baselines: FP8 E4M3, FP4 E2M1 (MXFP4 B=32), FP16 systolic array 4nm CMOS area-energy model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import List, Tuple


def fwht_inplace(vec: List[float]) -> List[float]:
    """Orthonormal Fast Walsh-Hadamard Transform (requires power-of-2 length)."""
    n = len(vec)
    assert n > 0 and (n & (n - 1)) == 0, "FWHT requires power-of-2 length"
    out = list(vec)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                u = out[j]
                v = out[j + h]
                out[j] = u + v
                out[j + h] = u - v
        h *= 2
    inv_sqrt = 1.0 / math.sqrt(n)
    return [x * inv_sqrt for x in out]


def quantize_bfp_block(block: List[float], mant_bits: int) -> Tuple[int, List[int]]:
    """Quantize a block to signed integer mantissas (total width = mant_bits incl. sign) + shared E8M0 exp."""
    max_abs = max((abs(x) for x in block), default=0.0)
    if max_abs == 0.0:
        return 0, [0] * len(block)
    # Shared power-of-2 exponent such that max_abs <= (qmax) * 2^(e - (mant_bits - 1))
    qmax = (1 << (mant_bits - 1)) - 1  # e.g., mant_bits=6 -> 31, mant_bits=12 -> 2047
    exp_shared = math.floor(math.log2(max_abs))
    # Scale step = 2^(exp_shared) / qmax -> power-of-2 step = 2^(exp_shared - (mant_bits - 2))
    step_exp = exp_shared - (mant_bits - 2)
    inv_step = 2.0 ** (-step_exp)
    qvals = []
    for x in block:
        q = int(round(x * inv_step))
        if q > qmax:
            q = qmax
        elif q < -qmax:
            q = -qmax
        qvals.append(q)
    return step_exp, qvals


def dequantize_bfp_block(step_exp: int, qvals: List[int]) -> List[float]:
    scale = 2.0 ** step_exp
    return [q * scale for q in qvals]


def dot_bfp(a: List[float], b: List[float], block_size: int, mant_bits: int, use_hadamard: bool = False) -> float:
    """Block floating-point dot product using integer MACs per block + single shared exponent shift."""
    assert len(a) == len(b) and len(a) % block_size == 0
    total = 0.0
    for i in range(0, len(a), block_size):
        ba = a[i : i + block_size]
        bb = b[i : i + block_size]
        if use_hadamard:
            # Orthonormal FWHT preserves inner product: <Ha, Hb> = <a, b>
            ba = fwht_inplace(ba)
            bb = fwht_inplace(bb)
        ea, qa = quantize_bfp_block(ba, mant_bits)
        eb, qb = quantize_bfp_block(bb, mant_bits)
        # Pure integer dot product inside the block (no per-lane FP alignment shifters!)
        int_dot = sum(x * y for x, y in zip(qa, qb))
        total += int_dot * (2.0 ** (ea + eb))
    return total


def quantize_fp8_e4m3(x: float) -> float:
    if x == 0.0:
        return 0.0
    sign = -1.0 if x < 0 else 1.0
    ax = min(abs(x), 448.0)
    if ax < 2.0 ** -9:
        return 0.0
    if ax < 2.0 ** -6:
        return sign * round(ax * 512.0) / 512.0
    e = math.floor(math.log2(ax))
    q = round((ax / (2.0 ** e)) * 8.0) / 8.0
    return sign * q * (2.0 ** e)


def dot_fp8_e4m3(a: List[float], b: List[float]) -> float:
    return sum(quantize_fp8_e4m3(x) * quantize_fp8_e4m3(y) for x, y in zip(a, b))


def dot_mxfp4(a: List[float], b: List[float], block_size: int = 32) -> float:
    """OCP MXFP4 (E2M1: values {0, 0.5, 1, 1.5, 2, 3, 4, 6} + shared E8M0 per B=32)."""
    levels = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    total = 0.0
    for i in range(0, len(a), block_size):
        ba = a[i : i + block_size]
        bb = b[i : i + block_size]
        sa = 2.0 ** math.floor(math.log2(max(abs(x) for x in ba) / 6.0 + 1e-12))
        sb = 2.0 ** math.floor(math.log2(max(abs(y) for y in bb) / 6.0 + 1e-12))

        def q4(v: float, s: float) -> float:
            sgn = -1.0 if v < 0 else 1.0
            av = abs(v) / s
            best = min(levels, key=lambda lv: abs(lv - av))
            return sgn * best * s

        total += sum(q4(x, sa) * q4(y, sb) for x, y in zip(ba, bb))
    return total


@dataclass(frozen=True)
class SystolicFormatSpec:
    name: str
    bits_per_elem: float
    area_um2_per_mac: float
    energy_pj_per_mac: float

    @property
    def tops_per_watt(self) -> float:
        # 1 MAC = 2 OPs; TOPS/W = 2 / pJ_per_MAC
        return 2.0 / self.energy_pj_per_mac

    @property
    def tops_per_mm2(self) -> float:
        # At 1 GHz clock: 2 GOPS per MAC, 1 mm^2 = 1e6 um^2 -> TOPS/mm^2 = 2000 / area_um2
        return 2000.0 / self.area_um2_per_mac


# 4nm CMOS systolic array analytical area-energy model (calibrated to shared vs per-lane alignment)
SYSTOLIC_MODELS = {
    "MX6-SharedExp-B32": SystolicFormatSpec("MX6-SharedExp-B32", 6.25, area_um2_per_mac=15.0, energy_pj_per_mac=0.14),
    "BFP12-SharedExp-B16": SystolicFormatSpec("BFP12-SharedExp-B16", 12.50, area_um2_per_mac=34.0, energy_pj_per_mac=0.32),
    "FP8-E4M3-PerLane": SystolicFormatSpec("FP8-E4M3-PerLane", 8.00, area_um2_per_mac=28.0, energy_pj_per_mac=0.25),
    "FP16-PerLane": SystolicFormatSpec("FP16-PerLane", 16.00, area_um2_per_mac=64.0, energy_pj_per_mac=0.62),
    "MXFP4-SharedExp-B32": SystolicFormatSpec("MXFP4-SharedExp-B32", 4.25, area_um2_per_mac=9.5, energy_pj_per_mac=0.09),
    # Dead End D2: MX6 with unamortized per-lane FP alignment shifters
    "MX6-PerLane-Naive": SystolicFormatSpec("MX6-PerLane-Naive", 6.25, area_um2_per_mac=26.0, energy_pj_per_mac=0.24),
}


def run_accuracy_benchmark(trials: int = 50, k: int = 256, seed: int = 2026) -> dict:
    """Compare MX6-Hadamard, BFP12, FP8, MXFP4, and Dead End D1 (Unrotated BFP-B128) on outlier GEMMs."""
    rng = random.Random(seed)
    err_mx6_had, err_bfp12, err_fp8, err_mxfp4, err_b128_unrot = 0.0, 0.0, 0.0, 0.0, 0.0
    norm_sq = 0.0

    for _ in range(trials):
        a = [rng.gauss(0.0, 1.0) for _ in range(k)]
        b = [rng.gauss(0.0, 1.0) for _ in range(k)]
        # Inject sparse +-12sigma Transformer activation outliers (2 channels out of 256)
        a[3] = 14.0
        a[131] = -13.5
        gt = sum(x * y for x, y in zip(a, b))
        norm_sq += gt * gt

        err_mx6_had += (dot_bfp(a, b, block_size=32, mant_bits=6, use_hadamard=True) - gt) ** 2
        err_bfp12 += (dot_bfp(a, b, block_size=16, mant_bits=12, use_hadamard=False) - gt) ** 2
        err_fp8 += (dot_fp8_e4m3(a, b) - gt) ** 2
        err_mxfp4 += (dot_mxfp4(a, b, block_size=32) - gt) ** 2
        err_b128_unrot += (dot_bfp(a, b, block_size=128, mant_bits=6, use_hadamard=False) - gt) ** 2

    return {
        "rmse_mx6_hadamard": math.sqrt(err_mx6_had / norm_sq),
        "rmse_bfp12": math.sqrt(err_bfp12 / norm_sq),
        "rmse_fp8_e4m3": math.sqrt(err_fp8 / norm_sq),
        "rmse_mxfp4": math.sqrt(err_mxfp4 / norm_sq),
        "rmse_bfp6_b128_unrotated": math.sqrt(err_b128_unrot / norm_sq),
    }
