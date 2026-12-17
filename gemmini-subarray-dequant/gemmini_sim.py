#!/usr/bin/env python3
"""
Cycle-Level, Roofline, Energy, Area, and Critical-Path Sensitivity Simulator
for Reconfigurable Sub-Array & On-the-Fly INT4 Dequantization in Gemmini.

Compares:
  - Strong Baselines: Unmodified Weight-Stationary 16x16 and 32x32 Gemmini
    running FP16 and INT8 GEMM/GEMV.
  - Proposed Architecture: Dynamically partitioned sub-arrays (4x(8x8),
    16x(4x4), 16x(8x8), 64x(4x4)) during batch-1 decode (T=1), dynamically
    reverting to monolithic DxD during compute-bound prefill (T=512), paired
    with SRAM-to-array boundary INT4-to-FP16/BF16 on-the-fly dequantization.

Workloads:
  - Llama-3-8B (32 layers, d_model=4096, GQA 32/8, SwiGLU d_ff=14336)
  - Gemma-2-2B (26 layers, d_model=2304, GQA 8/4, d_head=256, GeGLU d_ff=9216)
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# 1. Model Linear Layer Definitions (Real Transformer Shapes)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LinearLayer:
    name: str
    K: int  # input features
    N: int  # output features


@dataclass(frozen=True)
class ModelSpec:
    name: str
    num_layers: int
    layers: Tuple[LinearLayer, ...]


LLAMA3_8B = ModelSpec(
    name="Llama-3-8B",
    num_layers=32,
    layers=(
        LinearLayer("q_proj", 4096, 4096),
        LinearLayer("k_proj", 4096, 1024),
        LinearLayer("v_proj", 4096, 1024),
        LinearLayer("o_proj", 4096, 4096),
        LinearLayer("gate_proj", 4096, 14336),
        LinearLayer("up_proj", 4096, 14336),
        LinearLayer("down_proj", 14336, 4096),
    ),
)

GEMMA2_2B = ModelSpec(
    name="Gemma-2-2B",
    num_layers=26,
    layers=(
        LinearLayer("q_proj", 2304, 2048),
        LinearLayer("k_proj", 2304, 1024),
        LinearLayer("v_proj", 2304, 1024),
        LinearLayer("o_proj", 2048, 2304),
        LinearLayer("gate_proj", 2304, 9216),
        LinearLayer("up_proj", 2304, 9216),
        LinearLayer("down_proj", 9216, 2304),
    ),
)

MODELS = {
    "llama3_8b": LLAMA3_8B,
    "gemma2_2b": GEMMA2_2B,
}


# ---------------------------------------------------------------------------
# 2. Hardware & Technology Parameters (22nm/28nm Gemmini Reference)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TechParams:
    """Energy (pJ) and area (um^2) constants grounded in 22nm/28nm Gemmini & Horowitz/Accelergy."""
    # Dynamic energy
    e_mac_fp16_pj: float = 1.10        # FP16/BF16 mul + FP32 acc MAC
    e_mac_int8_pj: float = 0.25        # INT8 mul + INT32 acc MAC
    e_dequant_int4_pj: float = 0.18    # 4-bit unpack + FP16 scale mul at boundary
    e_subarray_mux_pj: float = 0.06    # boundary mux + reduction tree overhead/MAC
    e_sram_byte_pj: float = 0.45       # banked on-chip scratchpad/acc SRAM (256-512 KB)
    e_dram_byte_pj: float = 8.00       # LPDDR5 off-chip DRAM (64 pJ / 8B)

    # Leakage power density (mW / mm^2 at 22nm typical)
    leakage_mw_per_mm2: float = 12.0

    # Area estimates (um^2 at 22nm)
    area_pe_fp16_um2: float = 1450.0   # FP16/BF16 MAC + FP32 acc reg + 2x weight regs
    area_pe_int8_um2: float = 420.0    # INT8 MAC + INT32 acc reg + 2x weight regs
    area_sram_per_kb_um2: float = 1900.0  # ~0.486 mm^2 for 256 KB SRAM
    area_dequant_lane_um2: float = 225.0  # INT4->FP16 unpack+scale (180) + 1-stage pipe reg (45)
    area_boundary_mux_um2: float = 38.0   # 2:1 16-bit act + 32-bit psum + weight preload mux
    area_fp32_adder_um2: float = 320.0    # cross-subarray reduction tree FP32 adder
    area_ctrl_overhead_um2: float = 4500.0  # FSM / mode decode / RoCC config CSRs


TECH = TechParams()


@dataclass(frozen=True)
class ArchConfig:
    name: str
    D: int                     # Physical systolic array dimension (16 or 32)
    d_decode: int              # Sub-array dimension during decode (D for monolithic, 8 or 4 for partitioned)
    d_prefill: int             # Sub-array dimension during prefill (typically D = monolithic)
    weight_format: str         # "FP16", "INT8", "INT4_G64", "INT4_G128"
    act_format: str            # "FP16" or "INT8"
    sram_kb: int               # Scratchpad + accumulator SRAM capacity (KB)
    sram_w_bw_b_per_cyc: float # Weight SRAM read bandwidth (bytes/cycle)
    sram_a_bw_b_per_cyc: float # Activation SRAM read bandwidth (bytes/cycle)
    dequant_pipe_stages: int   # 0 (combinational) or 1 (pipelined boundary)
    clock_ghz: float = 1.0     # Nominal clock frequency (GHz)
    dram_bw_gbs: float = 64.0  # Off-chip DRAM bandwidth (GB/s)

    @property
    def weight_bytes_per_elem(self) -> float:
        if self.weight_format == "FP16":
            return 2.0
        if self.weight_format == "INT8":
            return 1.0
        if self.weight_format == "INT4_G64":
            # 4 bits/weight + 16-bit FP16 scale per 64 weights
            return 0.5 + 2.0 / 64.0
        if self.weight_format == "INT4_G128":
            return 0.5 + 2.0 / 128.0
        raise ValueError(f"Unknown weight format: {self.weight_format}")

    @property
    def act_bytes_per_elem(self) -> float:
        return 2.0 if self.act_format == "FP16" else 1.0

    @property
    def has_dequant(self) -> bool:
        return self.weight_format.startswith("INT4")

    @property
    def is_partitioned(self) -> bool:
        return self.d_decode < self.D


# ---------------------------------------------------------------------------
# 3. Area Model
# ---------------------------------------------------------------------------

@dataclass
class AreaBreakdown:
    pe_array_mm2: float
    sram_mm2: float
    dequant_mm2: float
    mux_and_tree_mm2: float
    ctrl_mm2: float
    total_mm2: float
    baseline_array_mm2: float
    baseline_total_mm2: float
    array_overhead_pct: float
    total_tile_overhead_pct: float


def estimate_area(cfg: ArchConfig, baseline_cfg: ArchConfig) -> AreaBreakdown:
    pe_unit = TECH.area_pe_int8_um2 if cfg.act_format == "INT8" else TECH.area_pe_fp16_um2
    pe_area = (cfg.D * cfg.D) * pe_unit
    sram_area = cfg.sram_kb * TECH.area_sram_per_kb_um2

    # Added hardware for reconfigurable sub-arrays & boundary dequantization
    P_K = cfg.D // cfg.d_decode
    P_N = cfg.D // cfg.d_decode
    P = P_K * P_N

    dequant_area = 0.0
    if cfg.has_dequant:
        # Need P * d_decode = D^2 / d_decode parallel boundary dequant lanes
        # to sustain weight preload across all active sub-arrays simultaneously.
        num_dequant_lanes = P * cfg.d_decode
        dequant_area = num_dequant_lanes * TECH.area_dequant_lane_um2

    mux_and_tree_area = 0.0
    ctrl_area = 0.0
    if cfg.is_partitioned:
        # Internal sub-array boundary muxes along (P_K - 1) row cuts and (P_N - 1) col cuts
        num_boundary_links = ((P_K - 1) + (P_N - 1)) * cfg.D
        mux_area = num_boundary_links * TECH.area_boundary_mux_um2
        # Cross-sub-array K-reduction adder tree at bottom boundary: (P_K - 1) * D FP32 adders
        tree_area = (P_K - 1) * cfg.D * TECH.area_fp32_adder_um2
        mux_and_tree_area = mux_area + tree_area
        ctrl_area = TECH.area_ctrl_overhead_um2

    total_um2 = pe_area + sram_area + dequant_area + mux_and_tree_area + ctrl_area

    # Baseline comparison (same D, FP16 PE array + SRAM)
    base_pe_unit = TECH.area_pe_int8_um2 if baseline_cfg.act_format == "INT8" else TECH.area_pe_fp16_um2
    base_array_um2 = (baseline_cfg.D * baseline_cfg.D) * base_pe_unit
    base_total_um2 = base_array_um2 + baseline_cfg.sram_kb * TECH.area_sram_per_kb_um2

    added_logic_um2 = dequant_area + mux_and_tree_area + ctrl_area
    array_overhead_pct = 100.0 * (added_logic_um2 / base_array_um2)
    total_overhead_pct = 100.0 * ((total_um2 - base_total_um2) / base_total_um2)

    return AreaBreakdown(
        pe_array_mm2=pe_area / 1e6,
        sram_mm2=sram_area / 1e6,
        dequant_mm2=dequant_area / 1e6,
        mux_and_tree_mm2=mux_and_tree_area / 1e6,
        ctrl_mm2=ctrl_area / 1e6,
        total_mm2=total_um2 / 1e6,
        baseline_array_mm2=base_array_um2 / 1e6,
        baseline_total_mm2=base_total_um2 / 1e6,
        array_overhead_pct=array_overhead_pct,
        total_tile_overhead_pct=total_overhead_pct,
    )


# ---------------------------------------------------------------------------
# 4. Cycle-Level & Roofline Simulator
# ---------------------------------------------------------------------------

@dataclass
class LayerSimResult:
    layer_name: str
    M: int
    K: int
    N: int
    macs: int
    compute_preload_cycles: int
    sram_cycles: int
    dram_cycles: int
    total_cycles: int
    bottleneck: str
    mac_utilization_pct: float
    sram_bytes: float
    dram_bytes: float
    energy_uj: float


@dataclass
class ModelSimResult:
    model_name: str
    arch_name: str
    regime: str
    T: int
    clock_ghz: float
    dram_bw_gbs: float
    total_macs: int
    total_cycles: int
    cycles_per_token: float
    latency_ms: float
    ms_per_token: float
    mac_utilization_pct: float
    sram_mb: float
    dram_mb: float
    energy_mj: float
    mj_per_token: float
    dominant_bottleneck: str


def simulate_layer(
    layer: LinearLayer,
    T: int,
    cfg: ArchConfig,
    area_mm2: float,
    freq_scale: float = 1.0,
) -> LayerSimResult:
    """
    Cycle-level analytical model of a double-buffered WS Gemmini systolic array
    running a linear projection Y[T, N] = X[T, K] @ W[K, N].
    """
    M, K, N = T, layer.K, layer.N
    D = cfg.D
    d = cfg.d_decode if T == 1 else cfg.d_prefill
    P_K = D // d
    P_N = D // d
    P = P_K * P_N

    # Determine M_tile that fits in half of scratchpad (double-buffered activations + weights)
    # Activation tile: M_tile * D * b_a, Weight tile: D * D * b_w, Output acc tile: M_tile * D * 4
    sram_budget_bytes = (cfg.sram_kb * 1024) * 0.40  # 40% per buffer in double-buffered scheme
    bytes_per_m_row = D * (cfg.act_bytes_per_elem + 4.0)  # input act + FP32 accumulator
    max_m_tile = max(1, int((sram_budget_bytes - D * D * cfg.weight_bytes_per_elem) // bytes_per_m_row))
    # Cap M_tile to a clean power-of-2-friendly tile up to 128 for Gemmini WS tiling
    M_tile = min(M, max(1, min(128, (max_m_tile // 16) * 16 if max_m_tile >= 16 else max_m_tile)))

    n_M = math.ceil(M / M_tile)
    n_K = math.ceil(K / D)
    n_N = math.ceil(N / D)
    num_waves = n_M * n_K * n_N

    # 1. Compute / Preload cycles (double-buffered WS):
    # Each wave preloads a dxd weight tile into each of P sub-arrays in d cycles,
    # overlapped with streaming M_tile activations.
    steady_cycles_per_wave = max(d, M_tile)
    reduction_depth = int(math.ceil(math.log2(P_K))) if P_K > 1 else 0
    # Per (m, n) output strip: initial preload (d) + (n_K waves) + fill/drain (2d - 1 + pipe + tree)
    strip_overhead = d + (2 * d - 1) + cfg.dequant_pipe_stages + reduction_depth
    compute_preload_cycles = n_M * n_N * (n_K * steady_cycles_per_wave + strip_overhead)

    # 2. SRAM Bandwidth cycles:
    # Each wave reads D*D weights and M_tile*D activations from Scratchpad SRAM
    weight_bytes_per_wave = (D * D) * cfg.weight_bytes_per_elem
    act_bytes_per_wave = (M_tile * D) * cfg.act_bytes_per_elem
    out_bytes_per_strip = (M_tile * D) * cfg.act_bytes_per_elem

    sram_w_cyc_wave = weight_bytes_per_wave / cfg.sram_w_bw_b_per_cyc
    sram_a_cyc_wave = act_bytes_per_wave / cfg.sram_a_bw_b_per_cyc
    sram_cycles = int(math.ceil(num_waves * max(sram_w_cyc_wave, sram_a_cyc_wave)))

    total_sram_bytes = (
        num_waves * (weight_bytes_per_wave + act_bytes_per_wave)
        + (n_M * n_N) * out_bytes_per_strip
    )

    # 3. Off-chip DRAM Bandwidth cycles:
    # Weights are read once per M-tile pass (if K*N exceeds SRAM, which is true for LLM layers).
    # In decode (T=1, n_M=1), weights are read exactly once.
    # In prefill (T=512, M_tile=128 -> n_M=4), weights are read n_M times unless weight-outer tiled.
    # With weight-outer tiling (stream all M=512 tokens through a resident D*D weight tile in 4x128 chunks),
    # weights are read only ONCE from DRAM while partial sums fit in accumulator SRAM!
    # Let's check if M*D*4 fits in half SRAM (e.g., 512*16*4 = 32 KB < 128 KB; 512*32*4 = 64 KB < 256 KB).
    # Yes! So weights are read ONCE from DRAM in both prefill and decode!
    dram_weight_bytes = K * N * cfg.weight_bytes_per_elem
    dram_act_in_bytes = M * K * cfg.act_bytes_per_elem
    dram_act_out_bytes = M * N * cfg.act_bytes_per_elem
    total_dram_bytes = dram_weight_bytes + dram_act_in_bytes + dram_act_out_bytes

    eff_clock_ghz = cfg.clock_ghz * freq_scale
    dram_bytes_per_cycle = cfg.dram_bw_gbs / eff_clock_ghz  # GB/s / GHz = B/cycle
    # Include 85% effective DRAM bus efficiency (row-buffer misses / refresh)
    dram_cycles = int(math.ceil(total_dram_bytes / (dram_bytes_per_cycle * 0.85)))

    # Overall cycles with DMA double-buffering overlapping DRAM with compute/SRAM
    core_cycles = max(compute_preload_cycles, sram_cycles)
    total_cycles = max(core_cycles, dram_cycles)

    if dram_cycles > core_cycles:
        bottleneck = "DRAM-BW"
    elif sram_cycles > compute_preload_cycles:
        bottleneck = "SRAM-BW"
    else:
        bottleneck = "Compute/Preload"

    macs = M * K * N
    peak_macs_in_time = total_cycles * (D * D)
    mac_util_pct = 100.0 * (macs / peak_macs_in_time)

    # 4. Energy model (pJ -> uJ)
    e_mac = TECH.e_mac_int8_pj if cfg.act_format == "INT8" else TECH.e_mac_fp16_pj
    e_compute_pj = macs * e_mac
    if cfg.has_dequant:
        # Dequantize each weight tile as it enters the array
        e_compute_pj += (num_waves * D * D) * TECH.e_dequant_int4_pj
    if d < D:
        e_compute_pj += macs * TECH.e_subarray_mux_pj

    e_sram_pj = total_sram_bytes * TECH.e_sram_byte_pj
    e_dram_pj = total_dram_bytes * TECH.e_dram_byte_pj

    exec_time_s = total_cycles / (eff_clock_ghz * 1e9)
    e_leak_uj = (TECH.leakage_mw_per_mm2 * area_mm2) * exec_time_s * 1e3  # mW * s * 1e3 = uJ

    total_energy_uj = (e_compute_pj + e_sram_pj + e_dram_pj) / 1e6 + e_leak_uj

    return LayerSimResult(
        layer_name=layer.name,
        M=M,
        K=K,
        N=N,
        macs=macs,
        compute_preload_cycles=compute_preload_cycles,
        sram_cycles=sram_cycles,
        dram_cycles=dram_cycles,
        total_cycles=total_cycles,
        bottleneck=bottleneck,
        mac_utilization_pct=mac_util_pct,
        sram_bytes=total_sram_bytes,
        dram_bytes=total_dram_bytes,
        energy_uj=total_energy_uj,
    )


def simulate_model(
    model: ModelSpec,
    T: int,
    cfg: ArchConfig,
    baseline_cfg: ArchConfig,
    freq_scale: float = 1.0,
) -> ModelSimResult:
    area = estimate_area(cfg, baseline_cfg)
    layer_results = [simulate_layer(l, T, cfg, area.total_mm2, freq_scale=freq_scale) for l in model.layers]

    total_macs = sum(r.macs for r in layer_results) * model.num_layers
    total_cycles = sum(r.total_cycles for r in layer_results) * model.num_layers
    total_sram_bytes = sum(r.sram_bytes for r in layer_results) * model.num_layers
    total_dram_bytes = sum(r.dram_bytes for r in layer_results) * model.num_layers
    total_energy_uj = sum(r.energy_uj for r in layer_results) * model.num_layers

    eff_clock_ghz = cfg.clock_ghz * freq_scale
    latency_ms = total_cycles / (eff_clock_ghz * 1e6)
    mac_util_pct = 100.0 * (total_macs / (total_cycles * cfg.D * cfg.D))

    # Dominant bottleneck by cycle share
    bn_counts: Dict[str, int] = {}
    for r in layer_results:
        bn_counts[r.bottleneck] = bn_counts.get(r.bottleneck, 0) + r.total_cycles
    dominant_bn = max(bn_counts.items(), key=lambda kv: kv[1])[0]

    return ModelSimResult(
        model_name=model.name,
        arch_name=cfg.name,
        regime=f"Prefill (T={T})" if T > 1 else "Decode (T=1)",
        T=T,
        clock_ghz=eff_clock_ghz,
        dram_bw_gbs=cfg.dram_bw_gbs,
        total_macs=total_macs,
        total_cycles=total_cycles,
        cycles_per_token=total_cycles / T,
        latency_ms=latency_ms,
        ms_per_token=latency_ms / T,
        mac_utilization_pct=mac_util_pct,
        sram_mb=total_sram_bytes / 1e6,
        dram_mb=total_dram_bytes / 1e6,
        energy_mj=total_energy_uj / 1e3,
        mj_per_token=(total_energy_uj / 1e3) / T,
        dominant_bottleneck=dominant_bn,
    )


# ---------------------------------------------------------------------------
# 5. Architecture Matrix Builder
# ---------------------------------------------------------------------------

def build_architectures(dram_bw_gbs: float = 64.0) -> Tuple[List[ArchConfig], Dict[int, ArchConfig]]:
    # Standard Gemmini SRAM weight read width: 2*D bytes/cycle (matches D FP16 weights/cycle)
    base_16_fp16 = ArchConfig(
        name="Base-16x16-FP16",
        D=16, d_decode=16, d_prefill=16,
        weight_format="FP16", act_format="FP16",
        sram_kb=256, sram_w_bw_b_per_cyc=32.0, sram_a_bw_b_per_cyc=32.0,
        dequant_pipe_stages=0, dram_bw_gbs=dram_bw_gbs,
    )
    base_16_int8 = ArchConfig(
        name="Base-16x16-INT8",
        D=16, d_decode=16, d_prefill=16,
        weight_format="INT8", act_format="INT8",
        sram_kb=256, sram_w_bw_b_per_cyc=32.0, sram_a_bw_b_per_cyc=32.0,
        dequant_pipe_stages=0, dram_bw_gbs=dram_bw_gbs,
    )
    prop_16_8x8 = ArchConfig(
        name="Prop-16x16-4x(8x8)-INT4",
        D=16, d_decode=8, d_prefill=16,
        weight_format="INT4_G64", act_format="FP16",
        sram_kb=256, sram_w_bw_b_per_cyc=32.0, sram_a_bw_b_per_cyc=32.0,
        dequant_pipe_stages=1, dram_bw_gbs=dram_bw_gbs,
    )
    prop_16_4x4 = ArchConfig(
        name="Prop-16x16-16x(4x4)-INT4",
        D=16, d_decode=4, d_prefill=16,
        weight_format="INT4_G64", act_format="FP16",
        sram_kb=256, sram_w_bw_b_per_cyc=34.0, sram_a_bw_b_per_cyc=32.0,
        dequant_pipe_stages=1, dram_bw_gbs=dram_bw_gbs,
    )

    base_32_fp16 = ArchConfig(
        name="Base-32x32-FP16",
        D=32, d_decode=32, d_prefill=32,
        weight_format="FP16", act_format="FP16",
        sram_kb=512, sram_w_bw_b_per_cyc=64.0, sram_a_bw_b_per_cyc=64.0,
        dequant_pipe_stages=0, dram_bw_gbs=dram_bw_gbs,
    )
    base_32_int8 = ArchConfig(
        name="Base-32x32-INT8",
        D=32, d_decode=32, d_prefill=32,
        weight_format="INT8", act_format="INT8",
        sram_kb=512, sram_w_bw_b_per_cyc=64.0, sram_a_bw_b_per_cyc=64.0,
        dequant_pipe_stages=0, dram_bw_gbs=dram_bw_gbs,
    )
    prop_32_8x8 = ArchConfig(
        name="Prop-32x32-16x(8x8)-INT4",
        D=32, d_decode=8, d_prefill=32,
        weight_format="INT4_G64", act_format="FP16",
        sram_kb=512, sram_w_bw_b_per_cyc=68.0, sram_a_bw_b_per_cyc=64.0,
        dequant_pipe_stages=1, dram_bw_gbs=dram_bw_gbs,
    )
    prop_32_4x4 = ArchConfig(
        name="Prop-32x32-64x(4x4)-INT4",
        D=32, d_decode=4, d_prefill=32,
        weight_format="INT4_G64", act_format="FP16",
        sram_kb=512, sram_w_bw_b_per_cyc=136.0, sram_a_bw_b_per_cyc=64.0,
        dequant_pipe_stages=1, dram_bw_gbs=dram_bw_gbs,
    )

    archs = [
        base_16_fp16, base_16_int8, prop_16_8x8, prop_16_4x4,
        base_32_fp16, base_32_int8, prop_32_8x8, prop_32_4x4,
    ]
    baselines = {16: base_16_fp16, 32: base_32_fp16}
    return archs, baselines


# ---------------------------------------------------------------------------
# 6. Critical-Path Frequency Sensitivity Analysis
# ---------------------------------------------------------------------------

def find_clock_inversion_threshold(
    model: ModelSpec,
    prop_cfg: ArchConfig,
    base_cfg: ArchConfig,
    prefill_T: int = 512,
    decode_tokens: int = 128,
) -> Dict[str, float]:
    """
    Binary-search the exact clock-drop percentage delta_f where proposed
    wall-clock latency equals baseline FP16 wall-clock latency for:
      1. Decode-only (T=1)
      2. End-to-end serving (T=512 prefill + decode_tokens decode)
      3. Prefill-only (T=512)
    """
    base_dec = simulate_model(model, 1, base_cfg, base_cfg, freq_scale=1.0).latency_ms
    base_pre = simulate_model(model, prefill_T, base_cfg, base_cfg, freq_scale=1.0).latency_ms
    base_e2e = base_pre + decode_tokens * base_dec

    def solve_delta(eval_prop_ms, target_ms: float) -> float:
        # Check at 0% drop
        if eval_prop_ms(1.0) >= target_ms:
            return 0.0
        lo, hi = 0.0, 0.95
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if eval_prop_ms(1.0 - mid) < target_ms:
                lo = mid
            else:
                hi = mid
        return 100.0 * 0.5 * (lo + hi)

    delta_dec = solve_delta(
        lambda fs: simulate_model(model, 1, prop_cfg, base_cfg, freq_scale=fs).latency_ms,
        base_dec,
    )
    delta_pre = solve_delta(
        lambda fs: simulate_model(model, prefill_T, prop_cfg, base_cfg, freq_scale=fs).latency_ms,
        base_pre,
    )
    delta_e2e = solve_delta(
        lambda fs: (
            simulate_model(model, prefill_T, prop_cfg, base_cfg, freq_scale=fs).latency_ms
            + decode_tokens * simulate_model(model, 1, prop_cfg, base_cfg, freq_scale=fs).latency_ms
        ),
        base_e2e,
    )

    # Also evaluate exact wall-clock speedup at 0%, 5%, 10%, 20% clock drop
    speedup_at = {}
    for drop in (0, 5, 10, 20):
        fs = 1.0 - drop / 100.0
        p_dec = simulate_model(model, 1, prop_cfg, base_cfg, freq_scale=fs).latency_ms
        p_pre = simulate_model(model, prefill_T, prop_cfg, base_cfg, freq_scale=fs).latency_ms
        speedup_at[f"decode_speedup_{drop}pct_drop"] = base_dec / p_dec
        speedup_at[f"e2e_speedup_{drop}pct_drop"] = base_e2e / (p_pre + decode_tokens * p_dec)

    return {
        "decode_inversion_drop_pct": round(delta_dec, 2),
        "prefill_inversion_drop_pct": round(delta_pre, 2),
        "e2e_512p_128d_inversion_drop_pct": round(delta_e2e, 2),
        **{k: round(v, 3) for k, v in speedup_at.items()},
    }


# ---------------------------------------------------------------------------
# 7. CLI & Reporting
# ---------------------------------------------------------------------------

def format_markdown_report(dram_bw_gbs: float = 64.0) -> Tuple[str, Dict]:
    archs, baselines = build_architectures(dram_bw_gbs=dram_bw_gbs)
    lines: List[str] = []
    json_out: Dict = {"dram_bw_gbs": dram_bw_gbs, "results": [], "area": [], "freq_sensitivity": []}

    lines.append(f"# Gemmini Reconfigurable Sub-Array + INT4 Dequantization Simulation (DRAM={dram_bw_gbs:.0f} GB/s, f0=1.0 GHz)\n")

    for model_key, model in MODELS.items():
        for T in (1, 512):
            regime_label = "Batch-1 Decode (T=1)" if T == 1 else "Prefill (T=512)"
            lines.append(f"## {model.name} — {regime_label}\n")
            lines.append(
                "| Architecture | Cycles/Token | Latency (ms/tok) | MAC Util % | Speedup vs FP16 | SRAM (MB) | DRAM (MB) | Energy (mJ/tok) | Bottleneck |"
            )
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")

            base_res_by_D: Dict[int, ModelSimResult] = {}
            for cfg in archs:
                if cfg.name.endswith("-FP16"):
                    base_res_by_D[cfg.D] = simulate_model(model, T, cfg, baselines[cfg.D])

            for cfg in archs:
                res = simulate_model(model, T, cfg, baselines[cfg.D])
                speedup = base_res_by_D[cfg.D].latency_ms / res.latency_ms
                lines.append(
                    f"| {cfg.name} | {res.cycles_per_token:,.0f} | {res.ms_per_token:.3f} | "
                    f"{res.mac_utilization_pct:.2f}% | {speedup:.2f}x | "
                    f"{res.sram_mb:.1f} | {res.dram_mb:.1f} | {res.mj_per_token:.2f} | {res.dominant_bottleneck} |"
                )
                json_out["results"].append({**asdict(res), "speedup_vs_fp16": round(speedup, 3)})
            lines.append("")

    # Area overhead table
    lines.append("## Estimated 22nm Synthesis Area Overhead\n")
    lines.append(
        "| Architecture | PE Array (mm²) | SRAM (mm²) | Dequant (mm²) | Mux+Tree (mm²) | Total Tile (mm²) | Array-Only OH % | Total-Tile OH % |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cfg in archs:
        if cfg.name.startswith("Base-"):
            continue
        a = estimate_area(cfg, baselines[cfg.D])
        lines.append(
            f"| {cfg.name} | {a.pe_array_mm2:.3f} | {a.sram_mm2:.3f} | "
            f"{a.dequant_mm2:.4f} | {a.mux_and_tree_mm2:.4f} | {a.total_mm2:.3f} | "
            f"{a.array_overhead_pct:.2f}% | {a.total_tile_overhead_pct:.2f}% |"
        )
        json_out["area"].append({"arch_name": cfg.name, **asdict(a)})
    lines.append("")

    # Critical-path frequency sensitivity table
    lines.append("## Critical-Path Clock-Drop Inversion Thresholds (vs. Same-D FP16 Baseline)\n")
    lines.append(
        "| Model | Proposed Architecture | Decode Break-Even Δf | Prefill Break-Even Δf | E2E (512p+128d) Break-Even Δf | Decode Speedup @ 0% / 10% / 20% Δf | E2E Speedup @ 0% / 10% / 20% Δf |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | :---: | :---: |")
    for model in MODELS.values():
        for cfg in archs:
            if not cfg.name.startswith("Prop-"):
                continue
            fs = find_clock_inversion_threshold(model, cfg, baselines[cfg.D])
            lines.append(
                f"| {model.name} | {cfg.name} | {fs['decode_inversion_drop_pct']:.1f}% | "
                f"{fs['prefill_inversion_drop_pct']:.1f}% | {fs['e2e_512p_128d_inversion_drop_pct']:.1f}% | "
                f"{fs['decode_speedup_0pct_drop']:.2f}x / {fs['decode_speedup_10pct_drop']:.2f}x / {fs['decode_speedup_20pct_drop']:.2f}x | "
                f"{fs['e2e_speedup_0pct_drop']:.2f}x / {fs['e2e_speedup_10pct_drop']:.2f}x / {fs['e2e_speedup_20pct_drop']:.2f}x |"
            )
            json_out["freq_sensitivity"].append({"model": model.name, "arch_name": cfg.name, **fs})
    lines.append("")

    # DRAM Bandwidth Roofline Sweep for Llama-3-8B Decode
    lines.append("## DRAM Bandwidth Roofline Sweep (Llama-3-8B, Batch-1 Decode)\n")
    lines.append("| DRAM BW | Base-16x16-FP16 (ms/tok) | Prop-16x16-16x(4x4)-INT4 (ms/tok, Speedup) | Base-32x32-FP16 (ms/tok) | Prop-32x32-16x(8x8)-INT4 (ms/tok, Speedup) | Prop-32x32-64x(4x4)-INT4 (ms/tok, Speedup) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for bw in (32.0, 64.0, 128.0, 256.0):
        a_bw, b_bw = build_architectures(dram_bw_gbs=bw)
        by_name = {c.name: c for c in a_bw}
        r16b = simulate_model(LLAMA3_8B, 1, by_name["Base-16x16-FP16"], b_bw[16])
        r16p = simulate_model(LLAMA3_8B, 1, by_name["Prop-16x16-16x(4x4)-INT4"], b_bw[16])
        r32b = simulate_model(LLAMA3_8B, 1, by_name["Base-32x32-FP16"], b_bw[32])
        r32p8 = simulate_model(LLAMA3_8B, 1, by_name["Prop-32x32-16x(8x8)-INT4"], b_bw[32])
        r32p4 = simulate_model(LLAMA3_8B, 1, by_name["Prop-32x32-64x(4x4)-INT4"], b_bw[32])
        lines.append(
            f"| {bw:.0f} GB/s | {r16b.ms_per_token:.2f} ({r16b.dominant_bottleneck}) | "
            f"{r16p.ms_per_token:.2f} ({r16b.ms_per_token/r16p.ms_per_token:.2f}x, {r16p.dominant_bottleneck}) | "
            f"{r32b.ms_per_token:.2f} ({r32b.dominant_bottleneck}) | "
            f"{r32p8.ms_per_token:.2f} ({r32b.ms_per_token/r32p8.ms_per_token:.2f}x, {r32p8.dominant_bottleneck}) | "
            f"{r32p4.ms_per_token:.2f} ({r32b.ms_per_token/r32p4.ms_per_token:.2f}x, {r32p4.dominant_bottleneck}) |"
        )
    lines.append("")

    return "\n".join(lines), json_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemmini Reconfigurable Sub-Array + INT4 Dequant Simulator")
    parser.add_argument("--dram-bw", type=float, default=64.0, help="Off-chip DRAM bandwidth in GB/s (default: 64)")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to save raw JSON metrics")
    args = parser.parse_args()

    md_report, data = format_markdown_report(dram_bw_gbs=args.dram_bw)
    print(md_report)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


if __name__ == "__main__":
    main()
