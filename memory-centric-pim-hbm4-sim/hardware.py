"""Hardware profiles and physical thermal/energy models for HBM4-PIM vs GPU Tensor Cores.

Models 2025-2027+ accelerators:
  - B200-SXM (HBM3e baseline, 8 stacks, 8.0 TB/s external pins)
  - Rubin-HBM4-GPU (8 stacks HBM4, 2048-bit/stack, 16.0 TB/s external pins)
  - Rubin-HBM4-PIM (custom logic base die under each HBM4 stack, 4x-8x bank-internal BW,
    strict 15-25 W/stack thermal budget due to stacked DRAM retention limits).

Unit consistency:
  - 1 pJ/byte * 1 TB/s = 1 W  (1e-12 J/B * 1e12 B/s = 1 W)
  - 1 pJ/FLOP * 1 TFLOP/s = 1 W (1e-12 J/FLOP * 1e12 FLOP/s = 1 W)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPUProfile:
    """Host GPU compute, external HBM pin bandwidth, and energy parameters."""

    name: str
    num_stacks: int
    hbm_capacity_gb: float
    pin_bw_tbps: float  # Aggregate external HBM pin bandwidth (TB/s)
    fp16_tflops: float  # Dense FP16/BF16 Tensor Core peak (TFLOP/s)
    fp8_tflops: float  # Dense FP8 Tensor Core peak (TFLOP/s)
    fp4_tflops: float  # Dense FP4 Tensor Core peak (TFLOP/s)
    tdp_watts: float  # Full GPU package TDP (W)
    static_watts: float  # Idle/leakage package power (W)
    hbm_pin_pj_per_byte: float  # DRAM + TSV + 2048b PHY + interposer + L2/NoC (pJ/B)
    mac_pj_per_flop_fp16: float  # Tensor Core MAC energy (pJ/FLOP)
    mac_pj_per_flop_int4: float  # Dequant + Tensor Core MAC energy (pJ/FLOP)
    kernel_launch_us: float = 4.0  # Fixed host kernel launch / sync latency (us)

    @property
    def pin_bw_per_stack_tbps(self) -> float:
        return self.pin_bw_tbps / self.num_stacks

    def peak_tflops(self, precision: str) -> float:
        if precision == "fp16":
            return self.fp16_tflops
        if precision == "fp8":
            return self.fp8_tflops
        if precision in ("int4", "fp4"):
            return self.fp16_tflops if precision == "int4" else self.fp4_tflops
        raise ValueError(f"Unsupported precision: {precision}")

    def mac_pj_per_flop(self, precision: str) -> float:
        if precision in ("int4", "fp4"):
            return self.mac_pj_per_flop_int4
        return self.mac_pj_per_flop_fp16

    def ridge_point(self, precision: str = "fp16") -> float:
        """GPU arithmetic intensity ridge point (FLOP/byte)."""
        return self.peak_tflops(precision) / self.pin_bw_tbps


@dataclass(frozen=True)
class HBM4PIMProfile:
    """HBM4 custom logic base-die PIM specification attached to a host GPU."""

    name: str
    num_stacks: int
    pseudo_channels_per_stack: int  # 64 pseudo-channels / stack (32 ch x 2 PC)
    banks_per_stack: int  # 256 banks / stack
    pin_bw_per_stack_tbps: float  # External 2048-bit interface (2.0 TB/s @ 8 Gbps/pin)
    internal_bw_multiplier: float  # Bank-level internal BW multiplier (4x-8x pins)
    pim_fp16_tflops_per_stack: float  # Area/power-limited base-die FP16 MACs (TFLOP/s)
    pim_int4_tflops_per_stack: float  # Base-die INT4-dequant+FP16 MACs (TFLOP/s)
    tdp_per_stack_watts: float  # Strict thermal cap (15-25 W/stack for Tj <= 85C)
    static_per_stack_watts: float  # Base-die leakage + DRAM background (W/stack)
    bank_pj_per_byte: float  # Near-bank row-buffer + short TSV read (pJ/B)
    mac_pj_per_flop_fp16: float  # Base-die FP16 MAC energy (pJ/FLOP)
    mac_pj_per_flop_int4: float  # Base-die LUT/shift-add INT4 dequant + MAC (pJ/FLOP)
    r_th_c_per_w: float = 1.6  # Stack thermal resistance junction-to-coldplate (C/W)
    t_ambient_c: float = 53.0  # Coldplate base temperature (C) -> 53 + 20*1.6 = 85C
    t_max_normal_c: float = 85.0  # DRAM normal-refresh junction limit (C)
    t_prochot_c: float = 95.0  # Hardware PROCHOT + 2x refresh thermal trip (C)
    dispatch_sync_us: float = 1.5  # Command dispatch + barrier over HBM4 command bus (us)

    @property
    def agg_pin_bw_tbps(self) -> float:
        return self.num_stacks * self.pin_bw_per_stack_tbps

    @property
    def agg_internal_bw_tbps(self) -> float:
        return self.agg_pin_bw_tbps * self.internal_bw_multiplier

    @property
    def dyn_budget_per_stack_watts(self) -> float:
        return max(0.0, self.tdp_per_stack_watts - self.static_per_stack_watts)

    @property
    def agg_tdp_watts(self) -> float:
        return self.num_stacks * self.tdp_per_stack_watts

    @property
    def agg_dyn_budget_watts(self) -> float:
        return self.num_stacks * self.dyn_budget_per_stack_watts

    def agg_peak_tflops(self, precision: str = "fp16") -> float:
        if precision == "int4":
            return self.num_stacks * self.pim_int4_tflops_per_stack
        return self.num_stacks * self.pim_fp16_tflops_per_stack

    def mac_pj_per_flop(self, precision: str = "fp16") -> float:
        if precision == "int4":
            return self.mac_pj_per_flop_int4
        return self.mac_pj_per_flop_fp16

    def thermal_feasible_bw_tbps(self, ai_flop_per_byte: float, precision: str = "fp16") -> float:
        """Exact maximum aggregate PIM bandwidth (TB/s) satisfying:
          1. Bank-internal BW ceiling: BW <= agg_internal_bw_tbps
          2. Base-die compute ceiling: BW * AI <= agg_peak_tflops
          3. Thermal TDP ceiling: BW * (e_bank + e_mac * AI) <= agg_dyn_budget_watts
        """
        e_mac = self.mac_pj_per_flop(precision)
        bw_bank = self.agg_internal_bw_tbps
        bw_compute = (
            self.agg_peak_tflops(precision) / ai_flop_per_byte
            if ai_flop_per_byte > 0.0
            else bw_bank
        )
        denom = self.bank_pj_per_byte + e_mac * ai_flop_per_byte
        bw_thermal = self.agg_dyn_budget_watts / denom if denom > 0.0 else bw_bank
        return min(bw_bank, bw_compute, bw_thermal)

    def raw_unthrottled_bw_tbps(self, ai_flop_per_byte: float, precision: str = "fp16") -> float:
        """Peak aggregate PIM bandwidth ignoring the thermal TDP limit."""
        bw_bank = self.agg_internal_bw_tbps
        bw_compute = (
            self.agg_peak_tflops(precision) / ai_flop_per_byte
            if ai_flop_per_byte > 0.0
            else bw_bank
        )
        return min(bw_bank, bw_compute)

    def stack_power_watts(
        self, agg_bw_tbps: float, ai_flop_per_byte: float, precision: str = "fp16"
    ) -> float:
        """Steady-state per-stack power (W) at given aggregate BW and AI."""
        bw_stack = agg_bw_tbps / self.num_stacks
        f_stack = bw_stack * ai_flop_per_byte
        e_mac = self.mac_pj_per_flop(precision)
        return self.static_per_stack_watts + self.bank_pj_per_byte * bw_stack + e_mac * f_stack

    def junction_temp_c(self, stack_power_w: float) -> float:
        return self.t_ambient_c + stack_power_w * self.r_th_c_per_w

    def thermal_throttle_factor(self, raw_stack_power_w: float) -> float:
        """Effective throughput multiplier (< 1.0) when ungated PIM exceeds TDP.

        Models DRAM thermal protection:
          - P <= TDP (Tj <= 85C): 1.0 (no throttling)
          - TDP < P <= P_prochot (85C < Tj <= 95C): 2x DRAM refresh (-12% BW) + DVFS droop
          - P > P_prochot (Tj > 95C): hardware PROCHOT duty-cycle clamp (50% duty + 2x refresh)
        """
        tj = self.junction_temp_c(raw_stack_power_w)
        if raw_stack_power_w <= self.tdp_per_stack_watts:
            return 1.0
        tdp_ratio = self.dyn_budget_per_stack_watts / max(
            1e-9, raw_stack_power_w - self.static_per_stack_watts
        )
        if tj <= self.t_prochot_c:
            return min(1.0, tdp_ratio * 0.88 * 0.85)
        return min(0.425, tdp_ratio * 0.50 * 0.85)


# --- Standard 2025-2027+ Hardware Presets ---

B200_SXM = GPUProfile(
    name="B200-SXM (HBM3e)",
    num_stacks=8,
    hbm_capacity_gb=192.0,
    pin_bw_tbps=8.0,
    fp16_tflops=2250.0,
    fp8_tflops=4500.0,
    fp4_tflops=9000.0,
    tdp_watts=1000.0,
    static_watts=140.0,
    hbm_pin_pj_per_byte=32.0,  # ~4.0 pJ/bit (HBM3e + CoWoS-L PHY + L2)
    mac_pj_per_flop_fp16=0.18,
    mac_pj_per_flop_int4=0.20,
)

RUBIN_HBM4_GPU = GPUProfile(
    name="Rubin-Class GPU (HBM4)",
    num_stacks=8,
    hbm_capacity_gb=288.0,
    pin_bw_tbps=16.0,  # 8 stacks x 2048-bit @ 8 Gbps/pin = 16 TB/s
    fp16_tflops=3600.0,
    fp8_tflops=7200.0,
    fp4_tflops=14400.0,
    tdp_watts=1200.0,
    static_watts=160.0,
    hbm_pin_pj_per_byte=28.0,  # ~3.5 pJ/bit (HBM4 2048b PHY + interposer + L2/NoC)
    mac_pj_per_flop_fp16=0.15,
    mac_pj_per_flop_int4=0.17,
)


def make_rubin_hbm4_pim(
    internal_bw_multiplier: float = 6.0,
    tdp_per_stack_watts: float = 20.0,
    pim_fp16_tflops_per_stack: float = 32.0,
) -> HBM4PIMProfile:
    """Construct a Rubin-class HBM4 logic base-die PIM profile (TSMC N4/N3 base die)."""
    return HBM4PIMProfile(
        name=(
            f"Rubin-HBM4-PIM ({internal_bw_multiplier:.0f}x-int, "
            f"{tdp_per_stack_watts:.0f}W/stack)"
        ),
        num_stacks=8,
        pseudo_channels_per_stack=64,
        banks_per_stack=256,
        pin_bw_per_stack_tbps=2.0,
        internal_bw_multiplier=internal_bw_multiplier,
        pim_fp16_tflops_per_stack=pim_fp16_tflops_per_stack,
        pim_int4_tflops_per_stack=pim_fp16_tflops_per_stack * 1.15,
        tdp_per_stack_watts=tdp_per_stack_watts,
        static_per_stack_watts=3.0,
        bank_pj_per_byte=1.8,  # ~0.225 pJ/bit near-bank row-buffer hit + short TSV
        mac_pj_per_flop_fp16=0.25,
        mac_pj_per_flop_int4=0.28,
    )


RUBIN_HBM4_PIM_DEFAULT = make_rubin_hbm4_pim(
    internal_bw_multiplier=6.0,
    tdp_per_stack_watts=20.0,
    pim_fp16_tflops_per_stack=32.0,
)
