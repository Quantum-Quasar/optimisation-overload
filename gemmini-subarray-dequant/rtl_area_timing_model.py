#!/usr/bin/env python3
"""
Pathway D: Analytical Gate-Level FO4 Critical-Path Timing & 22nm Area Model
for Reconfigurable Sub-Array Gemmini + Unified LUT/MXFP4 Boundary Dequantizer.

Proves quantitatively:
  1. Why an UNPIPELINED (0-stage) boundary dequantizer + cut mux causes a
     ~20% clock drop (hitting the Section 8.3 falsification cliff on prefill).
  2. How 1-stage pipelining at the SRAM-to-mesh boundary + registered cut muxes
     keeps every pipeline stage under the 1.0 GHz FO4 budget (Delta_f = 0.0%).
  3. Exact NAND2-equivalent gate count and 22nm area delta across:
       - Uniform INT4 boundary dequantizer
       - Unified 16-entry LUT (INT4 / NF4 / OCP MXFP4 E2M1+E8M0)
       - 2:4 Structured Sparse + INT4 extension
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Dict, List


# 22nm FDSOI / FinFET reference constants
FO4_PS = 8.5                # 1 FO4 inverter delay ~ 8.5 ps at 22nm typical corner
FF_OVERHEAD_FO4 = 12.0      # Flip-flop clk-to-Q + setup + clock skew/jitter (~102 ps)
TARGET_CLK_GHZ = 1.0
TARGET_PERIOD_PS = 1000.0 / TARGET_CLK_GHZ
COMB_BUDGET_FO4 = (TARGET_PERIOD_PS / FO4_PS) - FF_OVERHEAD_FO4  # ~105.65 FO4

# Standard cell area: 1 NAND2 equivalent ~ 0.16 um^2 at 22nm (including 70% placement util)
UM2_PER_NAND2 = 0.16


@dataclass(frozen=True)
class TimingPath:
    name: str
    components_fo4: Dict[str, float]

    @property
    def total_comb_fo4(self) -> float:
        return sum(self.components_fo4.values())

    @property
    def total_period_ps(self) -> float:
        return (self.total_comb_fo4 + FF_OVERHEAD_FO4) * FO4_PS

    @property
    def fmax_ghz(self) -> float:
        return 1000.0 / self.total_period_ps

    @property
    def slack_fo4(self) -> float:
        return COMB_BUDGET_FO4 - self.total_comb_fo4

    @property
    def clock_drop_pct_at_1ghz(self) -> float:
        if self.fmax_ghz >= TARGET_CLK_GHZ:
            return 0.0
        return 100.0 * (1.0 - self.fmax_ghz / TARGET_CLK_GHZ)


def build_timing_paths() -> List[TimingPath]:
    return [
        TimingPath(
            name="Baseline: FP16 MAC PE (Monolithic Gemmini)",
            components_fo4={
                "PE_weight_reg_mux": 4.0,
                "FP16_mul_Wallace_tree": 38.0,
                "FP32_align_and_add": 42.0,
                "FP32_norm_round": 10.0,
            },
        ),
        TimingPath(
            name="Unpipelined (0-stage): LUT+Scale -> CutMux -> PE MAC",
            components_fo4={
                "SRAM_XOR_bank_arbiter": 8.0,
                "LUT16_4b_to_FP16_mux": 7.0,
                "FP16_scale_mul": 34.0,
                "SubArray_cut_mux_wire": 7.0,
                "FP16_mul_Wallace_tree": 38.0,
                "FP32_align_and_add": 42.0,
                "FP32_norm_round": 10.0,
            },
        ),
        TimingPath(
            name="Pipelined Stage 1 (INT4/NF4): SRAM Arb -> LUT16 -> FP16 Scale",
            components_fo4={
                "SRAM_XOR_bank_arbiter": 8.0,
                "LUT16_4b_to_FP16_mux": 7.0,
                "FP16_scale_mul": 34.0,
                "FP16_scale_norm_round": 9.0,
                "Deq_output_mux_route": 6.0,
            },
        ),
        TimingPath(
            name="Pipelined Stage 1 (MXFP4 E2M1+E8M0): SRAM Arb -> LUT16 -> ExpAdd",
            components_fo4={
                "SRAM_XOR_bank_arbiter": 8.0,
                "LUT16_4b_to_FP16_mux": 7.0,
                "E8M0_8bit_exp_adder": 11.0,
                "Subnormal_clamp_mux": 6.0,
                "Deq_output_mux_route": 6.0,
            },
        ),
        TimingPath(
            name="Pipelined Stage 2: CutMux -> PE FP16 MAC (Partitioned)",
            components_fo4={
                "SubArray_cut_mux_wire": 5.5,
                "FP16_mul_Wallace_tree": 38.0,
                "FP32_align_and_add": 42.0,
                "FP32_norm_round": 10.0,
            },
        ),
        TimingPath(
            name="Pipelined Stage 3: 1-Level FP32 Reduction Tree Adder",
            components_fo4={
                "Reduction_bypass_mux": 3.5,
                "FP32_align_and_add": 42.0,
                "FP32_norm_round": 10.0,
                "Acc_write_route": 6.0,
            },
        ),
    ]


@dataclass(frozen=True)
class GateAreaConfig:
    name: str
    D: int
    d_min: int
    sram_kb: int
    unified_lut: bool
    sparse_2_4: bool


def estimate_gate_area(cfg: GateAreaConfig) -> Dict:
    P_K = cfg.D // cfg.d_min
    P_N = cfg.D // cfg.d_min
    P = P_K * P_N
    num_lanes = P * cfg.d_min  # D^2 / d_min boundary dequant lanes

    # Baseline components (22nm)
    pe_area_um2 = (cfg.D * cfg.D) * 1450.0
    sram_area_um2 = cfg.sram_kb * 1900.0
    base_tile_um2 = pe_area_um2 + sram_area_um2

    # Gate-level breakdown of added logic (in NAND2 equivalents)
    # 1. Boundary dequantization lanes:
    #    - Uniform INT4: 4b unpack + 31-entry small LUT (110) + FP16 scale mul (920) + pipe FF (280) = 1310 NAND2
    #    - Unified LUT (INT4/NF4/MXFP4): 16:1 FP16 mux (240) + E8M0 8b exp adder (95) + FP16 scale mul (920) + pipe FF (280) = 1535 NAND2
    #    - Shared programmable 16x16b codebook register file (1 per 8 lanes): 256 FFs * 6 NAND2 = 1536 NAND2 per 8 lanes
    if cfg.unified_lut:
        deq_gates_per_lane = 1535 + (1536 / 8.0)
    else:
        deq_gates_per_lane = 1310.0
    deq_gates = num_lanes * deq_gates_per_lane

    # 2. Internal sub-array cut muxes (along (P_K-1) + (P_N-1) cuts of width D)
    #    16b act mux + 32b psum reset mux + 16b weight inject mux ~ 240 NAND2/link
    cut_links = ((P_K - 1) + (P_N - 1)) * cfg.D
    cut_mux_gates = cut_links * 240.0

    # 3. Cross-sub-array K-reduction tree: (P_K - 1) * D FP32 adders (~2000 NAND2 each)
    tree_gates = (P_K - 1) * cfg.D * 2000.0

    # 4. XOR-swizzled SRAM bank-conflict arbiter + RoCC CSR control FSM
    arb_ctrl_gates = 18000.0 + num_lanes * 45.0

    # 5. Optional 2:4 structured sparsity support:
    #    4:2 activation selection mux per PE column/row (~580 NAND2/PE) + 2-bit index buffer
    sparse_gates = (cfg.D * cfg.D) * 580.0 if cfg.sparse_2_4 else 0.0

    total_added_gates = deq_gates + cut_mux_gates + tree_gates + arb_ctrl_gates + sparse_gates
    added_area_um2 = total_added_gates * UM2_PER_NAND2

    return {
        "name": cfg.name,
        "D": cfg.D,
        "d_min": cfg.d_min,
        "dequant_k_gates": round(deq_gates / 1e3, 1),
        "cut_mux_k_gates": round(cut_mux_gates / 1e3, 1),
        "tree_k_gates": round(tree_gates / 1e3, 1),
        "arb_ctrl_k_gates": round(arb_ctrl_gates / 1e3, 1),
        "sparse_k_gates": round(sparse_gates / 1e3, 1),
        "total_added_k_gates": round(total_added_gates / 1e3, 1),
        "added_area_mm2": round(added_area_um2 / 1e6, 4),
        "array_oh_pct": round(100.0 * added_area_um2 / pe_area_um2, 2),
        "tile_oh_pct": round(100.0 * added_area_um2 / base_tile_um2, 2),
    }


def main() -> None:
    paths = build_timing_paths()
    print(f"# Pathway D: Analytical FO4 Timing & Gate-Level Area Model (22nm, Target f0={TARGET_CLK_GHZ:.1f} GHz, Budget={COMB_BUDGET_FO4:.1f} FO4)\n")
    print("## 1. Critical-Path FO4 Delay Breakdown\n")
    print("| Pipeline Stage / Path | Comb Delay (FO4) | Total Period (ps) | F_max (GHz) | Slack @ 1 GHz (FO4) | Clock Drop Δf @ 1 GHz |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    timing_out = []
    for p in paths:
        print(
            f"| {p.name} | {p.total_comb_fo4:.1f} | {p.total_period_ps:.1f} | "
            f"{p.fmax_ghz:.2f} | {p.slack_fo4:+.1f} | {p.clock_drop_pct_at_1ghz:.1f}% |"
        )
        timing_out.append({
            "name": p.name,
            "comb_fo4": round(p.total_comb_fo4, 1),
            "period_ps": round(p.total_period_ps, 1),
            "fmax_ghz": round(p.fmax_ghz, 3),
            "slack_fo4": round(p.slack_fo4, 1),
            "clock_drop_pct": round(p.clock_drop_pct_at_1ghz, 2),
        })

    print("\n## 2. Gate-Level (NAND2-Equiv) & 22nm Area Comparison\n")
    print("| Configuration | Dequant (kG) | CutMux (kG) | RedTree (kG) | Arb+Ctrl (kG) | 2:4 Sparse (kG) | Added Area (mm²) | Array OH % | Tile OH % |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    configs = [
        GateAreaConfig("16x16 16x(4x4) Uniform INT4", 16, 4, 256, unified_lut=False, sparse_2_4=False),
        GateAreaConfig("16x16 16x(4x4) Unified LUT (INT4/NF4/MXFP4)", 16, 4, 256, unified_lut=True, sparse_2_4=False),
        GateAreaConfig("16x16 16x(4x4) Unified LUT + 2:4 Sparse", 16, 4, 256, unified_lut=True, sparse_2_4=True),
        GateAreaConfig("32x32 16x(8x8) Uniform INT4", 32, 8, 512, unified_lut=False, sparse_2_4=False),
        GateAreaConfig("32x32 16x(8x8) Unified LUT (INT4/NF4/MXFP4)", 32, 8, 512, unified_lut=True, sparse_2_4=False),
        GateAreaConfig("32x32 16x(8x8) Unified LUT + 2:4 Sparse", 32, 8, 512, unified_lut=True, sparse_2_4=True),
    ]
    area_out = []
    for c in configs:
        r = estimate_gate_area(c)
        area_out.append(r)
        print(
            f"| {r['name']} | {r['dequant_k_gates']:.1f} | {r['cut_mux_k_gates']:.1f} | "
            f"{r['tree_k_gates']:.1f} | {r['arb_ctrl_k_gates']:.1f} | {r['sparse_k_gates']:.1f} | "
            f"{r['added_area_mm2']:.4f} | {r['array_oh_pct']:.2f}% | {r['tile_oh_pct']:.2f}% |"
        )

    with open("rtl_timing_area.json", "w", encoding="utf-8") as f:
        json.dump({"timing": timing_out, "area": area_out}, f, indent=2)


if __name__ == "__main__":
    main()
