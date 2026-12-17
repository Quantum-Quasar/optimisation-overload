"""Hardware specifications and roofline runtime models for activation checkpointing & offloading."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareSpec:
    """Accelerator compute, HBM, and host-device interconnect specification."""

    name: str
    hbm_capacity_gb: float
    peak_bf16_tflops: float
    effective_mfu: float
    hbm_bw_gbs: float
    hbm_bw_eff: float
    dma_bw_gbs: float          # Unidirectional host-device DMA bandwidth (PCIe / NVLink-C2C)
    dma_bw_eff: float          # Sustained pinned-DMA efficiency
    dma_setup_us: float        # Per-transfer DMA launch latency (microseconds)
    interconnect_name: str

    @property
    def hbm_capacity_bytes(self) -> int:
        return int(self.hbm_capacity_gb * (1024 ** 3))

    @property
    def effective_flops_per_s(self) -> float:
        return self.peak_bf16_tflops * 1e12 * self.effective_mfu

    @property
    def effective_hbm_bps(self) -> float:
        return self.hbm_bw_gbs * 1e9 * self.hbm_bw_eff

    @property
    def effective_dma_bps(self) -> float:
        return self.dma_bw_gbs * 1e9 * self.dma_bw_eff

    @property
    def arithmetic_ridge_flops_per_byte(self) -> float:
        """Operational intensity (FLOPs/byte) where Tensor Core compute equals HBM bandwidth."""
        return self.effective_flops_per_s / self.effective_hbm_bps

    def op_time_s(self, flops: float, hbm_io_bytes: int) -> float:
        """Roofline wall-clock execution time for an operator on this GPU."""
        t_compute = flops / self.effective_flops_per_s
        t_mem = hbm_io_bytes / self.effective_hbm_bps
        return max(t_compute, t_mem)

    def dma_time_s(self, n_bytes: int) -> float:
        """Wall-clock time for a unidirectional D2H or H2D pinned DMA transfer."""
        if n_bytes <= 0:
            return 0.0
        return (self.dma_setup_us * 1e-6) + (n_bytes / self.effective_dma_bps)


# 80GB NVIDIA H100 SXM5 over PCIe Gen5 x16 (64 GB/s unidirectional nominal, ~85% pinned DMA eff)
H100_80GB_PCIE5 = HardwareSpec(
    name="H100-80GB-PCIe5",
    hbm_capacity_gb=80.0,
    peak_bf16_tflops=989.0,
    effective_mfu=0.55,        # ~544 TFLOP/s effective BF16 Tensor Core
    hbm_bw_gbs=3350.0,
    hbm_bw_eff=0.80,           # ~2680 GB/s effective HBM3
    dma_bw_gbs=64.0,           # PCIe Gen5 x16 unidirectional 64 GB/s
    dma_bw_eff=0.85,           # ~54.4 GB/s sustained pinned DMA
    dma_setup_us=15.0,
    interconnect_name="PCIe Gen5 x16 (64 GB/s)",
)

# 192GB NVIDIA B200 / Grace-Blackwell NVLink-C2C (450 GB/s unidirectional nominal, ~88% eff)
B200_192GB_NVLINK_C2C = HardwareSpec(
    name="B200-192GB-NVLink-C2C",
    hbm_capacity_gb=192.0,
    peak_bf16_tflops=2250.0,
    effective_mfu=0.55,        # ~1237.5 TFLOP/s effective BF16 Tensor Core
    hbm_bw_gbs=8000.0,
    hbm_bw_eff=0.80,           # ~6400 GB/s effective HBM3e
    dma_bw_gbs=450.0,          # NVLink-C2C unidirectional 450 GB/s
    dma_bw_eff=0.88,           # ~396 GB/s sustained DMA
    dma_setup_us=5.0,
    interconnect_name="NVLink-C2C (450 GB/s)",
)

HARDWARE_CATALOG: dict[str, HardwareSpec] = {
    "h100_pcie5": H100_80GB_PCIE5,
    "b200_c2c": B200_192GB_NVLINK_C2C,
}
