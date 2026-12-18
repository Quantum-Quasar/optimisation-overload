#!/usr/bin/env python3
"""
Analytical + Empirically-Calibrated Roofline & Batch-Size Crossover Model
for T-MAC Bit-Serial LUT GEMV vs. Dequant-FMA / VNNI / AMX / Tensor-Core GEMM.
"""

import json
import math
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class HardwareSpec:
    name: str
    mem_bw_gbs: float              # Effective sustained memory bandwidth (GB/s)
    l1d_bytes: int                 # Per-core L1d cache size (bytes)
    lut_1bit_gops: float           # Effective 1-bit T-MAC LUT throughput (G-MACs/s)
    gemm_peak_gops: float          # Effective 2D GEMM throughput (G-MACs/s, e.g. VNNI/AMX/TC)
    lut_build_us_per_k4096: float  # LUT build cost per token at K=4096 (us)
    unpack_overhead_factor: float  # Dequant unpack multiplier on weight bandwidth


def lut_bytes_per_token(K: int, split_i16: bool = True) -> int:
    """16 entries per group of g=4 weights; 1 byte (i8) or 2 bytes (split i16)."""
    return (K // 4) * (32 if split_i16 else 16)


def l1d_max_resident_batch(K: int, l1d_bytes: int, split_i16: bool = True) -> int:
    """Maximum batch size B whose full-K LUT fits inside L1d."""
    per_tok = lut_bytes_per_token(K, split_i16=split_i16)
    return max(0, l1d_bytes // per_tok)


def predict_tmac_us(B: int, M: int, K: int, bit_planes: int, hw: HardwareSpec) -> float:
    """Predict T-MAC bit-serial LUT GEMV runtime (us) for batch B."""
    build_us = B * hw.lut_build_us_per_k4096 * (K / 4096.0)
    macs = B * M * K
    compute_us = (macs * bit_planes) / (hw.lut_1bit_gops * 1e3)
    weight_bytes = (M * K * bit_planes) / 8.0
    # Model L1d spill penalty when B * lut_bytes > l1d_bytes
    spill_mult = 1.0 + 0.12 * max(0.0, math.log2(max(1.0, (B * lut_bytes_per_token(K, True)) / hw.l1d_bytes)))
    bw_us = (weight_bytes / (hw.mem_bw_gbs * 1e3)) * min(B, 1.0 + 0.25 * (B - 1))
    return build_us + max(compute_us * spill_mult, bw_us)


def predict_dequant_gemm_us(B: int, M: int, K: int, bits_per_weight: float, hw: HardwareSpec) -> float:
    """Predict 2D-tiled Dequant-then-GEMM runtime (us) for batch B."""
    weight_bytes = M * K * (bits_per_weight / 8.0)
    act_bytes = B * K * 1.0  # INT8 activations
    bw_us = ((weight_bytes * hw.unpack_overhead_factor) + act_bytes) / (hw.mem_bw_gbs * 1e3)
    compute_us = (M * K * B) / (hw.gemm_peak_gops * 1e3)
    return max(bw_us, compute_us)


def find_crossover_batch(M: int, K: int, bit_planes: int, bits_per_weight: float, hw: HardwareSpec) -> int:
    """Find smallest integer B >= 1 where 2D Dequant-GEMM beats T-MAC LUT-GEMV."""
    for B in range(1, 513):
        if predict_dequant_gemm_us(B, M, K, bits_per_weight, hw) <= predict_tmac_us(B, M, K, bit_planes, hw):
            return B
    return 513


def lut_table_explosion_table(K: int = 4096) -> List[Dict]:
    """Quantify LUT table size: bit-serial T-MAC (constant 16 entries) vs direct multi-bit LUT explosion."""
    rows = []
    # (config, bits_per_weight, group_size_g, bit_serial_passes, is_bit_serial)
    configs = [
        ("1-bit T-MAC bit-serial (g=4)", 1, 4, 1, True),
        ("1.58-bit Ternary T-MAC bit-serial (2 planes, g=4)", 2, 4, 2, True),
        ("INT2 T-MAC bit-serial (2 planes, g=4)", 2, 4, 2, True),
        ("INT4 T-MAC bit-serial (4 planes, g=4)", 4, 4, 4, True),
        ("1.58-bit Base-3 direct LUT (5 trits/byte, g=5)", 1.585, 5, 1, False),
        ("INT4 direct non-bit-serial LUT (g=4)", 4, 4, 1, False),
        ("INT8 / FP8 direct LUT (g=1)", 8, 1, 1, False),
        ("INT8 / FP8 direct LUT (g=2)", 8, 2, 1, False),
    ]
    for name, b, g, passes, is_bit_serial in configs:
        if is_bit_serial:
            entries = 1 << g  # Always 16 entries per g=4 group, reused across all bitplanes
        elif "Base-3" in name:
            entries = int(round(3 ** g))
        else:
            entries = 1 << int(b * g)
        groups = K // g
        # 2 bytes per entry for exact split-byte INT16 LUT (or 4 bytes FP32 for >16 entries)
        bytes_per_entry = 2 if entries <= 16 else 4
        total_kib = (groups * entries * bytes_per_entry) / 1024.0
        rows.append({
            "config": name,
            "bits_per_weight": b,
            "group_size_g": g,
            "lut_entries_per_group": entries,
            "vpshufb_registers_needed": math.ceil(entries / 16.0),
            "fits_single_vpshufb": entries <= 16,
            "bit_serial_passes": passes,
            "lut_footprint_kib_K4096": round(total_kib, 2),
            "fits_48kib_l1d": total_kib <= 48.0,
        })
    return rows


def run_roofline_analysis() -> Dict:
    M, K = 4096, 4096
    hardware_profiles = [
        # Calibrated to Intel Xeon Platinum 8481C (1 core, AVX-512BW vpshufb vs AVX-512 VNNI)
        HardwareSpec(
            name="Xeon_8481C_1core_AVX512_VNNI_VecUnpack",
            mem_bw_gbs=38.0,
            l1d_bytes=48 * 1024,
            lut_1bit_gops=185.0,
            gemm_peak_gops=112.0,
            lut_build_us_per_k4096=10.6,
            unpack_overhead_factor=3.5,
        ),
        # Intel Sapphire Rapids AMX-INT8 (1 core: 2048 INT8 MACs/cycle @ ~2.5 GHz -> ~1800 eff G-MAC/s)
        HardwareSpec(
            name="Xeon_8481C_1core_AMX_INT8",
            mem_bw_gbs=45.0,
            l1d_bytes=48 * 1024,
            lut_1bit_gops=185.0,
            gemm_peak_gops=1800.0,
            lut_build_us_per_k4096=10.6,
            unpack_overhead_factor=2.5,
        ),
        # NVIDIA H100 SXM5 (3350 GB/s HBM3, ~800 TOPS eff INT8 TC vs ~120 TOPS SIMT/SMEM 1-bit LUT)
        HardwareSpec(
            name="NVIDIA_H100_SXM5_TC_INT8",
            mem_bw_gbs=3350.0,
            l1d_bytes=128 * 1024,
            lut_1bit_gops=120_000.0,
            gemm_peak_gops=800_000.0,
            lut_build_us_per_k4096=0.35,
            unpack_overhead_factor=1.6,
        ),
    ]

    formats = [
        ("1bit", 1, 1.0),
        ("ternary_1.58b", 2, 2.0),
        ("int2", 2, 2.0),
        ("int4", 4, 4.0),
    ]

    crossovers = []
    for hw in hardware_profiles:
        hw_res = {
            "hardware": hw.name,
            "l1d_kib": hw.l1d_bytes // 1024,
            "max_l1d_batch_i8_K4096": l1d_max_resident_batch(K, hw.l1d_bytes, split_i16=False),
            "max_l1d_batch_i16_K4096": l1d_max_resident_batch(K, hw.l1d_bytes, split_i16=True),
            "formats": {},
        }
        for fname, planes, bpw in formats:
            b_star = find_crossover_batch(M, K, planes, bpw, hw)
            sweep = {}
            for B in [1, 2, 4, 8, 16, 32, 64]:
                t_lut = predict_tmac_us(B, M, K, planes, hw)
                t_gemm = predict_dequant_gemm_us(B, M, K, bpw, hw)
                sweep[str(B)] = {
                    "tmac_us": round(t_lut, 2),
                    "deq_gemm_us": round(t_gemm, 2),
                    "tmac_speedup": round(t_gemm / t_lut, 2),
                }
            hw_res["formats"][fname] = {
                "crossover_B_star": b_star,
                "batch_sweep": sweep,
            }
        crossovers.append(hw_res)

    return {
        "matrix_shape": [M, K],
        "lut_bytes_per_token_K4096": {
            "fast_i8_lut_bytes": lut_bytes_per_token(K, split_i16=False),
            "exact_split_i16_lut_bytes": lut_bytes_per_token(K, split_i16=True),
        },
        "hardware_crossovers": crossovers,
        "lut_table_explosion": lut_table_explosion_table(K),
    }


if __name__ == "__main__":
    report = run_roofline_analysis()
    print(json.dumps(report, indent=2))
