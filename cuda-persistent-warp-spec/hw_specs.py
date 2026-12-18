"""Hardware specifications for NVIDIA Hopper (H100 SXM5) and Blackwell (B200 SXM).

All constants reflect public architectural specifications for SM count, SMEM/TMEM
capacity, register file geometry, `setmaxnreg` granularity, L2 cache capacity,
HBM bandwidth, Tensor Core (WGMMA / UMMA) throughput, and SFU throughput.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPUArchSpec:
    """Cycle-accurate SM & memory hierarchy specification for a GPU architecture."""

    name: str
    arch_family: str  # "Hopper" or "Blackwell"
    num_sms: int
    smem_bytes_per_sm: int
    tmem_bytes_per_sm: int  # 0 on Hopper; 256 KB on Blackwell
    regs_per_sm: int  # 32-bit registers per SM
    max_regs_per_thread: int
    setmaxnreg_min: int
    setmaxnreg_max: int
    setmaxnreg_step: int
    l2_cache_bytes: int
    hbm_bw_bytes_per_s: float
    l2_bw_bytes_per_s: float
    clock_hz: float
    fp16_tflops: float
    fp8_tflops: float
    sfu_ops_per_cycle_per_sm: int
    tma_issue_overhead_cycles: int
    tma_base_latency_cycles: int  # HBM/L2 round-trip base latency
    cta_launch_overhead_cycles: int
    mbarrier_sync_cycles: int
    local_spill_penalty_cycles_per_reg: float  # Cycles lost per spilled reg per K-iter
    supports_tmem: bool
    supports_setmaxnreg: bool

    @property
    def hbm_bytes_per_cycle_per_sm(self) -> float:
        """Per-SM share of HBM bandwidth in bytes per SM clock cycle."""
        return self.hbm_bw_bytes_per_s / (self.clock_hz * self.num_sms)

    @property
    def l2_bytes_per_cycle_per_sm(self) -> float:
        """Per-SM share of L2 bandwidth in bytes per SM clock cycle."""
        return self.l2_bw_bytes_per_s / (self.clock_hz * self.num_sms)

    def tc_flops_per_cycle_per_sm(self, dtype: str = "fp16") -> float:
        """Tensor Core peak FLOPs per cycle per SM for the given dtype."""
        tflops = self.fp8_tflops if dtype.lower() == "fp8" else self.fp16_tflops
        return (tflops * 1e12) / (self.clock_hz * self.num_sms)

    def dtype_bytes(self, dtype: str = "fp16") -> int:
        return 1 if dtype.lower() == "fp8" else 2


H100_SXM5 = GPUArchSpec(
    name="H100-SXM5",
    arch_family="Hopper",
    num_sms=132,
    smem_bytes_per_sm=228 * 1024,  # 228 KB configurable SMEM
    tmem_bytes_per_sm=0,
    regs_per_sm=65536,
    max_regs_per_thread=255,
    setmaxnreg_min=24,
    setmaxnreg_max=256,
    setmaxnreg_step=8,
    l2_cache_bytes=50 * 1024 * 1024,  # 50 MB L2
    hbm_bw_bytes_per_s=3.35e12,  # 3.35 TB/s HBM3
    l2_bw_bytes_per_s=12.0e12,  # 12 TB/s L2
    clock_hz=1.83e9,  # 1.83 GHz Tensor Core boost
    fp16_tflops=989.0,  # Dense FP16/BF16 Tensor Core
    fp8_tflops=1979.0,  # Dense FP8 Tensor Core
    sfu_ops_per_cycle_per_sm=16,  # 16 MUFU/SFU ops/cycle/SM
    tma_issue_overhead_cycles=18,
    tma_base_latency_cycles=260,
    cta_launch_overhead_cycles=1450,
    mbarrier_sync_cycles=12,
    local_spill_penalty_cycles_per_reg=7.5,
    supports_tmem=False,
    supports_setmaxnreg=True,
)

B200_SXM = GPUArchSpec(
    name="B200-SXM",
    arch_family="Blackwell",
    num_sms=148,
    smem_bytes_per_sm=228 * 1024,  # 228 KB SMEM
    tmem_bytes_per_sm=256 * 1024,  # 256 KB dedicated Tensor Memory (TMEM)
    regs_per_sm=65536,
    max_regs_per_thread=255,
    setmaxnreg_min=24,
    setmaxnreg_max=256,
    setmaxnreg_step=8,
    l2_cache_bytes=126 * 1024 * 1024,  # 126 MB L2
    hbm_bw_bytes_per_s=8.0e12,  # 8.0 TB/s HBM3e
    l2_bw_bytes_per_s=24.0e12,  # 24 TB/s L2
    clock_hz=1.85e9,  # 1.85 GHz
    fp16_tflops=2250.0,  # Dense FP16/BF16 UMMA (tcgen05)
    fp8_tflops=4500.0,  # Dense FP8 UMMA
    sfu_ops_per_cycle_per_sm=16,  # SFU remains 16 ops/cycle/SM -> higher SFU/TC ratio
    tma_issue_overhead_cycles=14,
    tma_base_latency_cycles=240,
    cta_launch_overhead_cycles=1400,
    mbarrier_sync_cycles=10,
    local_spill_penalty_cycles_per_reg=6.5,
    supports_tmem=True,
    supports_setmaxnreg=True,
)

ARCH_REGISTRY = {
    "h100": H100_SXM5,
    "b200": B200_SXM,
}
