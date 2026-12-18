"""Calibrated hardware profiles for HBM3e GPUs vs. SRAM-first accelerators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class HardwareSpec:
    """Physics-calibrated accelerator unit specification (per chip / per wafer)."""

    name: str
    arch_class: str  # "hbm_gpu", "sram_lpu", "wafer_sram_pinned", "wafer_memoryx_stream"

    # Primary on-package / on-die memory
    mem_capacity_gb: float
    mem_bw_tb_s: float
    usable_mem_fraction: float

    # Peak dense compute (TFLOP/s)
    fp16_tflops: float
    fp8_tflops: float
    fp4_tflops: Optional[float]  # None if hardware has no native FP4 tensor core

    # Sustained efficiency factors (roofline derating)
    eta_mem: float
    eta_comp: float

    # Interconnect (chip-to-chip / NVLink / SwarmX)
    c2c_bw_gb_s: float  # unidirectional bandwidth per chip/wafer (GB/s)
    c2c_latency_us: float  # per-collective / per-hop latency (us)
    fast_domain_chips: int  # max chips in fast scale-up domain (e.g. 8 NVLink, 72 NVL72, 576 pod)
    scaleout_bw_gb_s: float  # inter-domain scale-out bandwidth (GB/s)
    scaleout_latency_us: float

    # Off-chip/off-wafer weight streaming (only used for wafer_memoryx_stream)
    off_wafer_stream_bw_tb_s: Optional[float] = None
    off_wafer_layer_overhead_us: float = 0.0

    # Power & TCO (system-amortized per chip/wafer)
    chip_tdp_w: float = 700.0
    rack_amortized_kw: float = 1.275  # includes host CPU, networking, PSU, fans
    capex_usd_per_unit: float = 32_000.0  # system-amortized CapEx per accelerator unit
    depreciation_years: float = 3.0
    pue: float = 1.30
    electricity_usd_per_kwh: float = 0.10
    colo_and_ops_fraction_annual: float = 0.12  # annual maintenance/colo as fraction of CapEx
    utilization_factor: float = 0.70  # effective cluster duty cycle for TCO $/M-tok

    # Standard rack power budget for normalized tok/s/rack comparison
    standard_rack_kw: float = 40.0

    @property
    def usable_mem_bytes(self) -> float:
        return self.mem_capacity_gb * self.usable_mem_fraction * 1e9

    def peak_tflops(self, precision: str = "fp8") -> float:
        p = precision.lower()
        if p == "fp16":
            return self.fp16_tflops
        if p == "fp8":
            return self.fp8_tflops
        if p == "fp4":
            if self.fp4_tflops is None:
                raise ValueError(f"{self.name} does not support native FP4 compute")
            return self.fp4_tflops
        raise ValueError(f"Unsupported precision: {precision}")

    def ridge_point(self, precision: str = "fp8", effective: bool = False) -> float:
        """Hardware roofline ridge point I* = TFLOP/s / (TB/s) in FLOP/byte."""
        tflops = self.peak_tflops(precision)
        bw = self.mem_bw_tb_s
        if effective:
            tflops *= self.eta_comp
            bw *= self.eta_mem
        return tflops / bw

    def compute_to_memory_ratio(self, precision: str = "fp8") -> float:
        """TFLOP/s per GB of primary memory (exposes the SRAM capacity wall)."""
        return self.peak_tflops(precision) / self.mem_capacity_gb

    @property
    def capex_per_gb_usd(self) -> float:
        """System-amortized CapEx per GB of primary memory ($/GB)."""
        return self.capex_usd_per_unit / self.mem_capacity_gb

    @property
    def hourly_tco_usd(self) -> float:
        """Total amortized hourly cost per accelerator unit ($/hr)."""
        hours_per_year = 8760.0
        capex_hr = self.capex_usd_per_unit / (self.depreciation_years * hours_per_year)
        ops_hr = (self.capex_usd_per_unit * self.colo_and_ops_fraction_annual) / hours_per_year
        power_hr = self.rack_amortized_kw * self.pue * self.electricity_usd_per_kwh
        return capex_hr + ops_hr + power_hr

    @property
    def units_per_40kw_rack(self) -> float:
        return self.standard_rack_kw / self.rack_amortized_kw


# 1. NVIDIA H100 SXM5 (80 GB HBM3 @ 3.35 TB/s, 989 FP16 / 1979 FP8 TFLOP/s)
H100_SXM5 = HardwareSpec(
    name="H100-SXM5",
    arch_class="hbm_gpu",
    mem_capacity_gb=80.0,
    mem_bw_tb_s=3.35,
    usable_mem_fraction=0.85,
    fp16_tflops=989.0,
    fp8_tflops=1979.0,
    fp4_tflops=None,
    eta_mem=0.80,
    eta_comp=0.65,
    c2c_bw_gb_s=450.0,  # NVLink 4.0 unidirectional (900 GB/s bidir)
    c2c_latency_us=3.0,
    fast_domain_chips=8,
    scaleout_bw_gb_s=50.0,  # 400 Gbps NDR InfiniBand
    scaleout_latency_us=12.0,
    chip_tdp_w=700.0,
    rack_amortized_kw=1.275,  # 10.2 kW per 8-GPU HGX node
    capex_usd_per_unit=32_000.0,  # ~$256K per 8-GPU HGX node
)

# 2. NVIDIA B200 SXM (192 GB HBM3e @ 8.0 TB/s, 2250 FP16 / 4500 FP8 / 9000 FP4 TFLOP/s)
B200_SXM = HardwareSpec(
    name="B200-SXM",
    arch_class="hbm_gpu",
    mem_capacity_gb=192.0,
    mem_bw_tb_s=8.0,
    usable_mem_fraction=0.85,
    fp16_tflops=2250.0,
    fp8_tflops=4500.0,
    fp4_tflops=9000.0,
    eta_mem=0.80,
    eta_comp=0.65,
    c2c_bw_gb_s=900.0,  # NVLink 5.0 unidirectional (1800 GB/s bidir)
    c2c_latency_us=2.5,
    fast_domain_chips=72,  # NVL72 scale-up rack domain
    scaleout_bw_gb_s=100.0,  # 800 Gbps XDR InfiniBand
    scaleout_latency_us=10.0,
    chip_tdp_w=1000.0,
    rack_amortized_kw=1.67,  # ~120 kW per 72-GPU NVL72 rack
    capex_usd_per_unit=45_000.0,  # ~$360K per 8-GPU HGX B200 / ~$3.24M per NVL72
)

# 3. SRAM-LPU Cluster (Groq-class: 230 MB on-chip SRAM @ 80 TB/s, deterministic C2C fabric)
GROQ_LPU = HardwareSpec(
    name="Groq-LPU",
    arch_class="sram_lpu",
    mem_capacity_gb=0.230,  # 230 MB on-chip SRAM
    mem_bw_tb_s=80.0,  # 80 TB/s on-chip SRAM bandwidth
    usable_mem_fraction=0.80,  # 184 MB usable for weights + KV (46 MB for instructions/buffers)
    fp16_tflops=188.0,
    fp8_tflops=750.0,  # INT8/FP8 tensor engine throughput
    fp4_tflops=None,
    eta_mem=0.85,  # deterministic compiler-scheduled SRAM access
    eta_comp=0.75,
    c2c_bw_gb_s=320.0,  # 640 GB/s bidirectional RealScale C2C links
    c2c_latency_us=1.20,  # realistic SerDes + deterministic fabric hop latency (~1.2 us)
    fast_domain_chips=576,  # 9-rack deterministic pod
    scaleout_bw_gb_s=160.0,
    scaleout_latency_us=2.40,
    chip_tdp_w=285.0,
    rack_amortized_kw=0.36,  # ~23 kW per 64-chip rack (8x 8-chip GroqNodes)
    capex_usd_per_unit=20_000.0,  # ~$160K per 8-chip GroqNode system
)

# 4a. Cerebras WSE-3 (Multi-wafer SRAM-pinned mode: 44 GB on-wafer SRAM @ 21 PB/s)
WSE3_PINNED = HardwareSpec(
    name="Cerebras-WSE3-Pinned",
    arch_class="wafer_sram_pinned",
    mem_capacity_gb=44.0,
    mem_bw_tb_s=21_000.0,  # 21 PB/s on-wafer SRAM bandwidth
    usable_mem_fraction=0.80,  # 35.2 GB usable for weights + KV per wafer
    fp16_tflops=15_625.0,  # dense FP16 equivalent (62.5 PFLOP/s peak with sparsity)
    fp8_tflops=31_250.0,  # dense FP8 equivalent (125 PFLOP/s peak with sparsity)
    fp4_tflops=None,
    eta_mem=0.70,
    eta_comp=0.65,
    c2c_bw_gb_s=1_200.0,  # SwarmX inter-wafer fabric (~1.2 TB/s per CS-3)
    c2c_latency_us=1.80,
    fast_domain_chips=64,  # SwarmX cluster domain
    scaleout_bw_gb_s=600.0,
    scaleout_latency_us=5.0,
    chip_tdp_w=23_000.0,
    rack_amortized_kw=26.0,  # CS-3 chassis + SwarmX + MemoryX overhead
    capex_usd_per_unit=2_000_000.0,
)

# 4b. Cerebras WSE-3 (Single-wafer + off-wafer MemoryX weight streaming mode)
WSE3_MEMORYX_STREAM = HardwareSpec(
    name="Cerebras-WSE3-MemoryX",
    arch_class="wafer_memoryx_stream",
    mem_capacity_gb=44.0,
    mem_bw_tb_s=21_000.0,
    usable_mem_fraction=0.80,
    fp16_tflops=15_625.0,
    fp8_tflops=31_250.0,
    fp4_tflops=None,
    eta_mem=0.70,
    eta_comp=0.65,
    c2c_bw_gb_s=1_200.0,
    c2c_latency_us=1.80,
    fast_domain_chips=64,
    scaleout_bw_gb_s=600.0,
    scaleout_latency_us=5.0,
    off_wafer_stream_bw_tb_s=1.20,  # 1.2 TB/s MemoryX -> CS-3 weight streaming fabric
    off_wafer_layer_overhead_us=1.50,
    chip_tdp_w=23_000.0,
    rack_amortized_kw=26.0,
    capex_usd_per_unit=2_000_000.0,
)

HARDWARE_PROFILES: Dict[str, HardwareSpec] = {
    "H100": H100_SXM5,
    "B200": B200_SXM,
    "Groq-LPU": GROQ_LPU,
    "WSE3-Pinned": WSE3_PINNED,
    "WSE3-MemoryX": WSE3_MEMORYX_STREAM,
}
