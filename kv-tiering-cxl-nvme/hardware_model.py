"""Hardware and analytical cost models for a 3-tier KV-cache memory hierarchy.

Calibrated to H100 SXM5 / B200 SXM HBM3e, PCIe Gen5 / CXL 3.0 / NVLink-C2C
Host DRAM, and Gen5 NVMe / 4x RAID-0 Gen5 NVMe SSDs for Llama-3-70B-FP8
long-context (32K-256K) inference using coalesced 2 MB (1024-token) KV blocks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ModelKVSpec:
    """KV-cache geometry and compute profile for a serving model."""

    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype_bytes: int  # 1 for FP8, 2 for FP16/BF16
    params_billions: float
    tokens_per_page: int = 1024  # Coalesced KV block: 1024 tokens = 2 MB/layer

    @property
    def bytes_per_token_per_layer(self) -> int:
        # K and V tensors
        return 2 * self.num_kv_heads * self.head_dim * self.dtype_bytes

    @property
    def page_bytes_per_layer(self) -> int:
        return self.tokens_per_page * self.bytes_per_token_per_layer

    @property
    def page_bytes_all_layers(self) -> int:
        return self.page_bytes_per_layer * self.num_layers

    @property
    def weight_bytes_per_layer(self) -> float:
        return (self.params_billions * 1e9 * self.dtype_bytes) / self.num_layers


LLAMA3_70B_FP8 = ModelKVSpec(
    name="Llama-3-70B-FP8",
    num_layers=80,
    num_kv_heads=8,
    head_dim=128,
    dtype_bytes=1,
    params_billions=70.0,
    tokens_per_page=1024,  # 2 MB per layer-block, 160 MB across 80 layers
)


@dataclass(frozen=True)
class HardwareProfile:
    """Calibrated 3-tier memory hierarchy hardware profile."""

    name: str
    # Tier 0: HBM3e
    hbm_bw_gbps: float          # TB/s * 1000
    hbm_lat_us: float           # access latency in microseconds
    hbm_kv_capacity_gb: float   # HBM budget reserved for KV cache
    gpu_fp8_tflops: float       # effective sustained FP8 TFLOPS (prefill)
    # Tier 1: Host DRAM / CXL 3.0 / NVLink-C2C
    dram_bw_gbps: float         # unidirectional DMA bandwidth (GB/s)
    dram_lat_us: float          # round-trip / DMA setup latency (us)
    dram_kv_capacity_gb: float  # Host/CXL DRAM KV budget
    # Tier 2: NVMe Gen5 SSD (single or RAID-0)
    nvme_read_bw_gbps: float    # sequential read bandwidth (GB/s)
    nvme_write_bw_gbps: float   # sequential write bandwidth (GB/s)
    nvme_lat_us: float          # random read base latency (us)
    nvme_write_lat_us: float    # write commit latency (us)
    nvme_max_iops: float        # aggregate random IOPS ceiling
    nvme_kv_capacity_gb: float  # NVMe KV cache pool size
    nvme_queue_depth: int = 48  # effective concurrent NVMe queue depth

    def effective_nvme_read_bw_gbps(self, chunk_bytes: int) -> float:
        """Effective NVMe read bandwidth accounting for IOPS wall and Little's Law."""
        if chunk_bytes <= 0:
            return 0.0
        iops_bw_gbps = (self.nvme_max_iops * chunk_bytes) / 1e9
        t_seq_s = chunk_bytes / (self.nvme_read_bw_gbps * 1e9)
        t_io_s = (self.nvme_lat_us * 1e-6) + t_seq_s
        qd_bw_gbps = (self.nvme_queue_depth * chunk_bytes / t_io_s) / 1e9
        return min(self.nvme_read_bw_gbps, iops_bw_gbps, qd_bw_gbps)

    def effective_nvme_write_bw_gbps(self, chunk_bytes: int) -> float:
        """Effective NVMe write bandwidth accounting for IOPS wall."""
        if chunk_bytes <= 0:
            return 0.0
        write_iops_bw_gbps = (0.5 * self.nvme_max_iops * chunk_bytes) / 1e9
        return min(self.nvme_write_bw_gbps, write_iops_bw_gbps)

    def fetch_time_us(
        self,
        tier: int,
        transfer_bytes: int,
        io_chunk_bytes: int | None = None,
    ) -> float:
        """Single-transfer fetch time in microseconds from tier (0=HBM, 1=DRAM/CXL, 2=NVMe)."""
        if transfer_bytes <= 0:
            return 0.0
        if tier == 0:
            return self.hbm_lat_us + (transfer_bytes / (self.hbm_bw_gbps * 1e3))
        if tier == 1:
            return self.dram_lat_us + (transfer_bytes / (self.dram_bw_gbps * 1e3))
        if tier == 2:
            chunk = io_chunk_bytes if io_chunk_bytes is not None else transfer_bytes
            eff_bw = self.effective_nvme_read_bw_gbps(chunk)
            num_ios = max(1, math.ceil(transfer_bytes / max(1, chunk)))
            batches = math.ceil(num_ios / max(1, self.nvme_queue_depth))
            if chunk < transfer_bytes:
                return batches * self.nvme_lat_us + (transfer_bytes / (eff_bw * 1e3))
            return self.nvme_lat_us + (transfer_bytes / (eff_bw * 1e3))
        raise ValueError(f"Unknown tier: {tier}")

    def nvme_write_time_us(
        self,
        transfer_bytes: int,
        io_chunk_bytes: int | None = None,
    ) -> float:
        """NVMe write time in microseconds for a KV page/block."""
        chunk = io_chunk_bytes if io_chunk_bytes is not None else transfer_bytes
        eff_bw = self.effective_nvme_write_bw_gbps(chunk)
        link_bw = min(eff_bw, self.dram_bw_gbps)
        return self.nvme_write_lat_us + (transfer_bytes / (link_bw * 1e3))

    def layer_decode_time_us(
        self,
        model: ModelKVSpec,
        active_batch_kv_bytes_per_layer: int,
    ) -> float:
        """Roofline per-layer decode compute time (us) when KV is resident in HBM."""
        weight_read_us = model.weight_bytes_per_layer / (self.hbm_bw_gbps * 1e3)
        kv_read_us = active_batch_kv_bytes_per_layer / (self.hbm_bw_gbps * 1e3)
        kernel_overhead_us = 18.0
        return weight_read_us + kv_read_us + kernel_overhead_us

    def page_recompute_time_us(
        self,
        model: ModelKVSpec,
        context_position_tokens: int,
    ) -> float:
        """Time (us) to recompute a single layer-page (tokens_per_page tokens) on GPU.

        Includes FFN/QKV projection FLOPs and causal attention FLOPs scaling linearly
        with context_position_tokens.
        """
        p_tok = model.tokens_per_page
        proj_flops = 2.0 * (model.params_billions * 1e9 / model.num_layers) * p_tok
        d_model = 8192
        attn_flops = 4.0 * d_model * p_tok * max(p_tok, context_position_tokens)
        total_flops = proj_flops + attn_flops
        return (total_flops / (self.gpu_fp8_tflops * 1e12)) * 1e6


def exact_lookahead_depth(fetch_time_us: float, layer_time_us: float) -> int:
    """Exact minimum lookahead depth delta* = ceil(T_fetch / T_layer)."""
    if fetch_time_us <= 0.0:
        return 0
    if layer_time_us <= 0.0:
        raise ValueError("layer_time_us must be positive")
    return int(math.ceil(fetch_time_us / layer_time_us))


def exact_admission_threshold(
    t_write_us: float,
    t_read_us: float,
    t_recompute_us: float,
) -> float:
    """Conservative write+read amortization threshold p*_reuse = (T_write + T_read) / T_recompute."""
    if t_recompute_us <= 0.0:
        return float("inf")
    return (t_write_us + t_read_us) / t_recompute_us


def exact_expected_read_threshold(
    t_write_us: float,
    t_read_us: float,
    t_recompute_us: float,
) -> float:
    """Tight expected-read break-even threshold p_tight = T_write / (T_recompute - T_read)."""
    if t_recompute_us <= t_read_us:
        return float("inf")
    return t_write_us / (t_recompute_us - t_read_us)


def should_fetch_vs_recompute(t_read_us: float, t_recompute_us: float) -> bool:
    """Returns True iff fetching from NVMe is strictly faster than on-GPU recomputation."""
    return t_read_us < t_recompute_us


# Standard calibrated hardware profiles
H100_PCIE5_NVME = HardwareProfile(
    name="H100-SXM5 + PCIe5-DRAM + 1x-Gen5-NVMe",
    hbm_bw_gbps=3350.0,
    hbm_lat_us=0.10,
    hbm_kv_capacity_gb=32.0,
    gpu_fp8_tflops=1500.0,
    dram_bw_gbps=64.0,
    dram_lat_us=1.20,
    dram_kv_capacity_gb=256.0,
    nvme_read_bw_gbps=14.0,
    nvme_write_bw_gbps=11.0,
    nvme_lat_us=55.0,
    nvme_write_lat_us=70.0,
    nvme_max_iops=1_400_000.0,
    nvme_kv_capacity_gb=4096.0,
    nvme_queue_depth=32,  # 4KB QD=32 -> 2.33 GB/s (6.0x collapse vs 14 GB/s)
)

H100_CXL3_RAID0 = HardwareProfile(
    name="H100-SXM5 + CXL3-DRAM + 4x-RAID0-Gen5-NVMe",
    hbm_bw_gbps=3350.0,
    hbm_lat_us=0.10,
    hbm_kv_capacity_gb=32.0,
    gpu_fp8_tflops=1500.0,
    dram_bw_gbps=128.0,
    dram_lat_us=0.40,
    dram_kv_capacity_gb=512.0,
    nvme_read_bw_gbps=56.0,
    nvme_write_bw_gbps=44.0,
    nvme_lat_us=45.0,
    nvme_write_lat_us=60.0,
    nvme_max_iops=1_200_000.0,  # 4KB IOPS wall -> 4.8 GB/s (11.7x collapse vs 56 GB/s)
    nvme_kv_capacity_gb=8192.0,
    nvme_queue_depth=56,  # 4KB QD=56 -> 4.8 GB/s IOPS-bound (11.7x collapse)
)

B200_NVLINK_C2C_RAID0 = HardwareProfile(
    name="B200-SXM + NVLink-C2C + 4x-RAID0-Gen5-NVMe",
    hbm_bw_gbps=8000.0,
    hbm_lat_us=0.08,
    hbm_kv_capacity_gb=96.0,
    gpu_fp8_tflops=3600.0,
    dram_bw_gbps=450.0,
    dram_lat_us=0.20,
    dram_kv_capacity_gb=512.0,
    nvme_read_bw_gbps=56.0,
    nvme_write_bw_gbps=44.0,
    nvme_lat_us=45.0,
    nvme_write_lat_us=60.0,
    nvme_max_iops=1_500_000.0,
    nvme_kv_capacity_gb=8192.0,
    nvme_queue_depth=56,
)

PROFILES: Dict[str, HardwareProfile] = {
    "h100_pcie5": H100_PCIE5_NVME,
    "h100_cxl3": H100_CXL3_RAID0,
    "b200_c2c": B200_NVLINK_C2C_RAID0,
}
