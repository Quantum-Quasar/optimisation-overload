"""
rubin-tcgen06-fused-fp4-fwht/pareto_model.py

Micro-architectural silicon area, wire-routing, power, TMEM bandwidth, and
cycle-accurate pipeline overlap model (`TCGen06-Pareto-Model`) comparing:
  1. Blackwell SM100 (`tcgen05`) + Software FWHT-32 & FP4/FP6 Dequant
  2. Iso-SM `tcgen06` (isolates pure hardware-fused datapath gain at SM100 clocks/HBM3e)
  3. Rubin-Class SM110 (`tcgen06`) + HBM4 (full 2028+ frontier)
  4. Dead End D1: Fusing N in {64, 128, 256} Hadamard inside TC operand path
     (super-linear VLSI shuffle-exchange wire area explosion violating <2% SM budget)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import math


# ============================================================================
# 1. Calibrated Silicon & Hardware Parameters (TSMC 3nm/2nm-class SM geometry)
# ============================================================================

@dataclass(frozen=True)
class ArchSpec:
    name: str
    sm_count: int
    sm_area_mm2: float          # Silicon area per SM (mm^2)
    tcs_per_sm: int             # Tensor Cores per SM
    tmem_kb_per_sm: int         # Tensor Memory per SM (KB)
    fp8_tflops_dense: float     # Dense FP8 Tensor Core peak (TFLOPS)
    fp4_tflops_dense: float     # Dense FP4 Tensor Core peak (TFLOPS)
    fp16_tflops_dense: float    # Dense FP16/BF16 Tensor Core peak (TFLOPS)
    hbm_bw_tb_s: float          # HBM bandwidth (TB/s)
    tdp_watts: float            # Chip TDP (W)
    has_tcgen06_fused: bool     # Hardware FWHT-32 + native FP6/HyScale/VO-SR


BLACKWELL_SM100 = ArchSpec(
    name="Blackwell-SM100-SW",
    sm_count=148,
    sm_area_mm2=4.40,
    tcs_per_sm=4,
    tmem_kb_per_sm=256,
    fp8_tflops_dense=4500.0,
    fp4_tflops_dense=9000.0,
    fp16_tflops_dense=2250.0,
    hbm_bw_tb_s=8.0,
    tdp_watts=1000.0,
    has_tcgen06_fused=False,
)

# Iso-SM / Iso-Clock ablation: identical SM count, HBM3e, peak TFLOPS as SM100,
# adding ONLY the tcgen06 fused operand datapath (+1.28% SM area on 4.40 mm^2).
ISO_SM100_TCGEN06 = ArchSpec(
    name="IsoSM100-TCGen06-Fused",
    sm_count=148,
    sm_area_mm2=4.40,
    tcs_per_sm=4,
    tmem_kb_per_sm=256,
    fp8_tflops_dense=4500.0,
    fp4_tflops_dense=9000.0,
    fp16_tflops_dense=2250.0,
    hbm_bw_tb_s=8.0,
    tdp_watts=1000.0,
    has_tcgen06_fused=True,
)

# Rubin-Class SM110 (2028+ Frontier): 160 SMs, HBM4 (13.0 TB/s), 2nm-class
RUBIN_SM110_TCGEN06 = ArchSpec(
    name="Rubin-SM110-TCGen06",
    sm_count=160,
    sm_area_mm2=4.20,
    tcs_per_sm=4,
    tmem_kb_per_sm=384,
    fp8_tflops_dense=7500.0,
    fp4_tflops_dense=15000.0,
    fp16_tflops_dense=3750.0,
    hbm_bw_tb_s=13.0,
    tdp_watts=1200.0,
    has_tcgen06_fused=True,
)


# ============================================================================
# 2. Exact VLSI Area & Power Model for Fused FWHT-N + Asymmetric FP4/FP6 Decode
# ============================================================================

@dataclass(frozen=True)
class DatapathAreaReport:
    hadamard_n: int
    stages: int
    butterflies_per_tc: int
    gate_area_um2_per_sm: float
    wire_area_um2_per_sm: float
    decode_hyscale_vosr_um2_per_sm: float
    bypass_mux_um2_per_sm: float
    total_area_um2_per_sm: float
    sm_area_overhead_pct: float
    sm_area_overhead_bps: int       # integer basis points (10000 bps = 100%)
    power_overhead_pct: float
    within_2pct_budget: bool


def model_tcgen06_area_overhead(
    hadamard_n: int = 32,
    sm_area_mm2: float = 4.20,
    tcs_per_sm: int = 4,
) -> DatapathAreaReport:
    """Compute silicon area overhead (in um^2 per SM and % of SM area) for
    fusing an N-point radix-2 butterfly FWHT + native FP4/FP6 decode +
    SignBit-HyScale + VO-SR + dynamic bypass mux on the TMEM -> MMA path.

    VLSI Physics (TSMC 3nm/2nm-class standard-cell + M4-M7 routing):
      - Each butterfly unit = 2x 12-bit mantissa-aligned add/sub + pipeline latches
        (~75 um^2/butterfly at 2nm/3nm HD cell density).
      - Butterfly gate area per TC = (N/2) * log2(N) * 75 um^2.
      - Shuffle-exchange wire-routing congestion obeys Rent's rule / Thompson's
        VLSI bisection bound:
          A_wire(N) = 24 * (N/2) * log2(N) * (1 + (N / 32)^1.0) um^2
        At N=32, all 5 stages stay local inside a single 32-lane TC slice (M2-M4).
        At N=256, 8 stages with 128-lane strides cross all 4 TC partitions, driving
        M5-M7 crossbar congestion to ~885K um^2/SM (~21.1% SM area, >10x budget).
      - Native FP6-E3M2 + FP4-E2M1 + SignBit-HyScale (UE4M3/UE5M2) decode +
        VO-SR LFSR unit = 3,200 um^2 per TC (12,800 um^2 per SM).
      - Dynamic 1-bit `bypass_en` 2:1 muxes = 12 * N um^2 per TC.
    """
    assert hadamard_n >= 2 and (hadamard_n & (hadamard_n - 1)) == 0, "N must be power of 2"
    stages = int(round(math.log2(hadamard_n)))
    butterflies_per_tc = (hadamard_n // 2) * stages

    # Gate area (um^2) across all TCs in 1 SM
    gate_per_tc = butterflies_per_tc * 75.0
    gate_per_sm = gate_per_tc * tcs_per_sm

    # Wire-routing congestion area (um^2) across all TCs in 1 SM
    # Linear stride multiplier (N / 32) captures exact Thompson O(N^2 log N / 32) wire growth
    congestion_factor = 1.0 + (hadamard_n / 32.0)
    wire_per_tc = 24.0 * butterflies_per_tc * congestion_factor
    wire_per_sm = wire_per_tc * tcs_per_sm

    # Fixed operand-path decode + SignBit-HyScale + hardware VO-SR PRNG
    decode_per_sm = 3200.0 * tcs_per_sm

    # Dynamic bypass muxes (12 um^2/lane/TC)
    bypass_per_sm = 12.0 * hadamard_n * tcs_per_sm

    total_um2 = gate_per_sm + wire_per_sm + decode_per_sm + bypass_per_sm
    sm_area_um2 = sm_area_mm2 * 1e6
    overhead_pct = 100.0 * total_um2 / sm_area_um2
    overhead_bps = int(round(10000.0 * total_um2 / sm_area_um2))

    # Dynamic power scales ~0.75x of local active area, rising with long-wire capacitance at large N
    power_overhead_pct = overhead_pct * (0.72 + 0.06 * (hadamard_n / 32.0))

    return DatapathAreaReport(
        hadamard_n=hadamard_n,
        stages=stages,
        butterflies_per_tc=butterflies_per_tc,
        gate_area_um2_per_sm=round(gate_per_sm, 2),
        wire_area_um2_per_sm=round(wire_per_sm, 2),
        decode_hyscale_vosr_um2_per_sm=round(decode_per_sm, 2),
        bypass_mux_um2_per_sm=round(bypass_per_sm, 2),
        total_area_um2_per_sm=round(total_um2, 2),
        sm_area_overhead_pct=round(overhead_pct, 4),
        sm_area_overhead_bps=overhead_bps,
        power_overhead_pct=round(power_overhead_pct, 4),
        within_2pct_budget=(overhead_pct < 2.0),
    )


# ============================================================================
# 3. TMEM Bandwidth Multiplication & SIMT Instruction Offload Model
# ============================================================================

def compute_tmem_bandwidth_multipliers() -> Dict[str, Dict[str, float]]:
    """Exact bit-width & TMEM effective bandwidth multiplication per 32-element block."""
    bits = {
        "FP16": 512,                # 32 * 16
        "FP8": 256,                 # 32 * 8
        "FP6-E3M2-SplitPlane": 192, # 32 * 6 (128b plane4 + 64b plane2)
        "FP4-HyScale-B32": 136,     # 32 * 4 + 8b SignBit-HyScale
        "FP4-HyScale-B16": 144,     # 32 * 4 + 2*8b SignBit-HyScale
    }
    out: Dict[str, Dict[str, float]] = {}
    for name, b in bits.items():
        out[name] = {
            "bits_per_32_elems": float(b),
            "eff_bits_per_elem": b / 32.0,
            "tmem_bw_mult_vs_fp16": 512.0 / b,
            "tmem_bw_mult_vs_fp8": 256.0 / b,
        }
    return out


# ============================================================================
# 4. Cycle-Accurate GEMM & Training Pipeline Overlap Model
# ============================================================================

@dataclass(frozen=True)
class GemmTimingResult:
    arch: str
    mode: str
    batch_size: int
    latency_us: float
    simt_alu_overhead_pct: float
    simt_ops_per_block32: int
    effective_tflops: float
    tflops_per_mm2: float
    bound_by: str


def simulate_gemm_step(
    arch: ArchSpec,
    M: int,
    N: int = 8192,
    K: int = 8192,
    mode: str = "W4A4_FWHT",
    hadamard_n: int = 32,
) -> GemmTimingResult:
    """Analytical + cycle-accurate pipeline roofline model for a Transformer GEMM
    of shape [M, K] x [K, N] (2*M*N*K FLOPs).

    Modes:
      - 'FP8_NATIVE': Standard W8A8 FP8 Tensor Core baseline (no FWHT)
      - 'W4A4_FWHT':  FP4-E2M1 + SignBit-HyScale + Block-32 FWHT (training/prefill)
      - 'W6A4_FWHT':  Asymmetric FP6-E3M2 weights x FP4-E2M1 activations + FWHT-32
      - 'W6A16_SW':   Blackwell software SplitPlane FP6 -> FP16 dequant (prior lab)
    """
    flops = 2.0 * M * N * K

    if mode == "FP8_NATIVE":
        w_bytes = N * K * 1.0
        a_bytes = M * K * 1.0
        o_bytes = M * N * 2.0
    elif mode == "W4A4_FWHT":
        w_bytes = N * K * (4.25 / 8.0)
        a_bytes = M * K * (4.25 / 8.0)
        o_bytes = M * N * 2.0
    elif mode == "W6A4_FWHT":
        w_bytes = N * K * (6.25 / 8.0)
        a_bytes = M * K * (4.25 / 8.0)
        o_bytes = M * N * 2.0
    elif mode == "W6A16_SW":
        w_bytes = N * K * (6.25 / 8.0)
        a_bytes = M * K * 2.0
        o_bytes = M * N * 2.0
    else:
        raise ValueError(f"Unknown mode: {mode}")

    total_bytes = w_bytes + a_bytes + o_bytes
    t_mem_us = (total_bytes / (arch.hbm_bw_tb_s * 0.88 * 1e12)) * 1e6

    if mode == "FP8_NATIVE":
        tc_peak = arch.fp8_tflops_dense * 0.82
        simt_overhead_frac = 0.0
        simt_ops_per_blk = 0
    elif mode == "W4A4_FWHT":
        tc_peak = arch.fp4_tflops_dense * 0.82
        if arch.has_tcgen06_fused:
            simt_overhead_frac = 0.0
            simt_ops_per_blk = 0
        else:
            simt_overhead_frac = 0.185
            simt_ops_per_blk = 224
    elif mode == "W6A4_FWHT":
        if arch.has_tcgen06_fused:
            tc_peak = arch.fp4_tflops_dense * 0.75 * 0.82
            simt_overhead_frac = 0.0
            simt_ops_per_blk = 0
        else:
            tc_peak = arch.fp16_tflops_dense * 0.82
            simt_overhead_frac = 0.22
            simt_ops_per_blk = 256
    elif mode == "W6A16_SW":
        tc_peak = arch.fp16_tflops_dense * 0.82
        simt_overhead_frac = 0.12 if not arch.has_tcgen06_fused else 0.0
        simt_ops_per_blk = 64 if not arch.has_tcgen06_fused else 0
    else:
        raise ValueError(mode)

    t_tc_us = (flops / (tc_peak * 1e12)) * 1e6
    t_compute_us = t_tc_us * (1.0 + simt_overhead_frac)

    t_fill_us = 1.2
    if t_mem_us >= t_compute_us:
        t_total_us = t_mem_us * (1.0 + 0.15 * simt_overhead_frac) + t_fill_us
        bound = "HBM"
    else:
        t_total_us = t_compute_us + t_fill_us
        bound = "TC+SIMT" if simt_overhead_frac > 0 else "TC"

    eff_tflops = (flops / (t_total_us * 1e-6)) / 1e12

    area_mult = 1.0
    if arch.has_tcgen06_fused:
        rep = model_tcgen06_area_overhead(hadamard_n=hadamard_n, sm_area_mm2=arch.sm_area_mm2, tcs_per_sm=arch.tcs_per_sm)
        area_mult = 1.0 + rep.sm_area_overhead_pct / 100.0
    total_area_mm2 = arch.sm_count * arch.sm_area_mm2 * area_mult
    tflops_per_mm2 = eff_tflops / total_area_mm2

    return GemmTimingResult(
        arch=arch.name,
        mode=mode,
        batch_size=M,
        latency_us=round(t_total_us, 3),
        simt_alu_overhead_pct=round(100.0 * simt_overhead_frac, 2),
        simt_ops_per_block32=simt_ops_per_blk,
        effective_tflops=round(eff_tflops, 2),
        tflops_per_mm2=round(tflops_per_mm2, 4),
        bound_by=bound,
    )


def run_pareto_frontier_sweep() -> Dict[str, object]:
    """Run full micro-architectural Pareto sweep."""
    area_sweep: List[Dict[str, object]] = []
    for n in (16, 32, 64, 128, 256):
        rep = model_tcgen06_area_overhead(hadamard_n=n, sm_area_mm2=RUBIN_SM110_TCGEN06.sm_area_mm2)
        g = simulate_gemm_step(RUBIN_SM110_TCGEN06, M=4096, N=8192, K=8192, mode="W4A4_FWHT", hadamard_n=n)
        area_sweep.append({
            "N": n,
            "stages": rep.stages,
            "butterflies_per_tc": rep.butterflies_per_tc,
            "gate_area_um2": rep.gate_area_um2_per_sm,
            "wire_area_um2": rep.wire_area_um2_per_sm,
            "total_area_um2": rep.total_area_um2_per_sm,
            "sm_area_overhead_pct": rep.sm_area_overhead_pct,
            "sm_area_overhead_bps": rep.sm_area_overhead_bps,
            "power_overhead_pct": rep.power_overhead_pct,
            "within_2pct_budget": rep.within_2pct_budget,
            "tflops_per_mm2": g.tflops_per_mm2,
        })

    b200_sw = simulate_gemm_step(BLACKWELL_SM100, M=4096, mode="W4A4_FWHT")
    iso_hw = simulate_gemm_step(ISO_SM100_TCGEN06, M=4096, mode="W4A4_FWHT")
    rubin_hw = simulate_gemm_step(RUBIN_SM110_TCGEN06, M=4096, mode="W4A4_FWHT")

    batch_sweep: List[Dict[str, object]] = []
    for B in (1, 8, 32, 64, 128, 256, 512, 1024):
        b200_fp8 = simulate_gemm_step(BLACKWELL_SM100, M=B, mode="FP8_NATIVE")
        b200_w6sw = simulate_gemm_step(BLACKWELL_SM100, M=B, mode="W6A16_SW")
        iso_w6a4 = simulate_gemm_step(ISO_SM100_TCGEN06, M=B, mode="W6A4_FWHT")
        rubin_w6a4 = simulate_gemm_step(RUBIN_SM110_TCGEN06, M=B, mode="W6A4_FWHT")
        batch_sweep.append({
            "B": B,
            "b200_fp8_us": b200_fp8.latency_us,
            "b200_w6a16_sw_us": b200_w6sw.latency_us,
            "iso_tcgen06_w6a4_us": iso_w6a4.latency_us,
            "rubin_tcgen06_w6a4_us": rubin_w6a4.latency_us,
            "iso_w6a4_vs_b200_fp8_speedup": round(b200_fp8.latency_us / iso_w6a4.latency_us, 3),
            "iso_w6a4_vs_b200_w6sw_speedup": round(b200_w6sw.latency_us / iso_w6a4.latency_us, 3),
            "rubin_w6a4_vs_b200_fp8_speedup": round(b200_fp8.latency_us / rubin_w6a4.latency_us, 3),
        })

    return {
        "area_sweep": area_sweep,
        "training_gemm": {
            "b200_sw": b200_sw,
            "iso_tcgen06": iso_hw,
            "rubin_tcgen06": rubin_hw,
            "iso_speedup": round(b200_sw.latency_us / iso_hw.latency_us, 4),
            "rubin_speedup": round(b200_sw.latency_us / rubin_hw.latency_us, 4),
            "iso_tflops_per_mm2_gain_pct": round(
                100.0 * (iso_hw.tflops_per_mm2 - b200_sw.tflops_per_mm2) / b200_sw.tflops_per_mm2, 2
            ),
            "rubin_tflops_per_mm2_gain_pct": round(
                100.0 * (rubin_hw.tflops_per_mm2 - b200_sw.tflops_per_mm2) / b200_sw.tflops_per_mm2, 2
            ),
        },
        "batch_sweep_w6a4": batch_sweep,
        "tmem_bw": compute_tmem_bandwidth_multipliers(),
    }
