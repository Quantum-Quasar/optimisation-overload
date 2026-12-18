"""4-Tier 2027+ Hardware-Coherent KV Fabric Model (HBM3e + NVLink-C2C + CXL 3.1 + NVMe).

Models physical bandwidth, load-store latency, Little's Law cacheline-vs-page walls,
CXL 3.1 Back-Invalidation (BI) coherency storms, M/G/1 Pollaczek-Khinchine queueing
delay, and exact HazardPrefetch-CXL break-even thresholds for 512K-1M+ context serving.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FabricProfile:
    """Hardware profile for a multi-node 2027+ coherent KV memory fabric."""

    name: str
    # Cluster topology
    num_nodes: int = 8
    # Model KV geometry (2027+ 70B-class GQA-4/MLA FP8: 80 layers, 32 KiB/token total, 400 B/token/layer)
    # 1M tokens = 32 GiB KV cache; 16K-token logical block = 512 MiB total (6.4 MiB/layer)
    num_layers: int = 80
    kv_bytes_per_token_total: int = 32_768  # 32 KiB/token across 80 layers
    chunk_tokens: int = 16_384  # 16K tokens per logical KV block (= 512 MiB total, 6.4 MiB/layer)
    # Per-node Tier 0: Local HBM3e KV budget (in 16K-token blocks)
    hbm_kv_chunks_per_node: int = 96  # 96 * 16K = 1.5M tokens (~48 GiB HBM KV budget)
    hbm_bw_gbps: float = 8_000.0
    hbm_latency_ns: float = 100.0
    # Per-node Tier 1: NVLink-C2C coherent host/peer memory (in 16K-token blocks)
    c2c_kv_chunks_per_node: int = 256  # 4M tokens (~128 GiB on NVLink-C2C)
    c2c_bw_gbps: float = 900.0
    c2c_latency_ns: float = 150.0
    # Shared Tier 2: Multi-node Pooled CXL 3.1 Type-3 Switch Fabric (in 16K-token blocks)
    cxl_pool_chunks: int = 2_048  # 32M tokens (~1 TiB pooled across cluster)
    cxl_bw_gbps: float = 64.0  # 64 GB/s (x8) or 128 GB/s (x16) per host port
    cxl_latency_ns: float = 320.0  # 250-400 ns CXL 3.1 switch load-store
    cxl_qd_max: int = 64  # Outstanding CXL.mem transactions per port (MSHR depth)
    cxl_flit_header_bytes: int = 16  # Protocol/flit overhead per transaction
    cxl_bi_msg_bytes: int = 64  # CXL 3.1 Back-Invalidation (BI-Inv / BI-Snp) message size
    cxl_bi_rtt_ns: float = 650.0  # Round-trip BI invalidation stall across switch
    # Shared Tier 3: Gen5 NVMe SSD archival tier
    nvme_pool_chunks: int = 16_384
    nvme_bw_gbps: float = 28.0
    nvme_latency_ns: float = 60_000.0  # 60 us
    # Compute timing (2027+ Blackwell-next / Rubin-class GPU)
    base_decode_itl_ms: float = 12.0  # Compute-bound decode ITL with 100% HBM hits (150 us/layer * 80)
    prefill_tflops_effective: float = 1_800.0  # Effective FP8 prefill TFLOP/s
    prefill_flops_per_token: float = 140e9  # ~2 * 70B FLOPs/token
    # Default coalesced CXL 3.1 transfer page size (bytes)
    default_cxl_page_bytes: int = 32_768  # 32 KiB coalesced page

    @property
    def chunk_bytes_total(self) -> int:
        return self.chunk_tokens * self.kv_bytes_per_token_total

    @property
    def chunk_bytes_per_layer(self) -> int:
        return self.chunk_bytes_total // self.num_layers

    @property
    def layer_compute_us(self) -> float:
        return (self.base_decode_itl_ms * 1_000.0) / self.num_layers

    def effective_cxl_bw_gbps(self, xfer_bytes: int) -> float:
        """Effective CXL 3.1 bandwidth (GB/s) for a given transfer granularity.

        Captures both:
          1. Little's Law concurrency ceiling: QD * xfer_bytes / cxl_latency_ns
          2. Protocol flit header efficiency: xfer_bytes / (xfer_bytes + flit_header_bytes)
        """
        if xfer_bytes <= 0:
            raise ValueError("xfer_bytes must be positive")
        littles_law_gbps = (self.cxl_qd_max * xfer_bytes) / self.cxl_latency_ns
        raw_bw = min(self.cxl_bw_gbps, littles_law_gbps)
        payload_eff = xfer_bytes / (xfer_bytes + self.cxl_flit_header_bytes)
        return raw_bw * payload_eff

    def cxl_fetch_time_us(self, n_bytes: int, xfer_bytes: int | None = None) -> float:
        """Pure unloaded CXL 3.1 transfer + latency time in microseconds."""
        if n_bytes <= 0:
            return 0.0
        page_sz = self.default_cxl_page_bytes if xfer_bytes is None else xfer_bytes
        eff_bw = self.effective_cxl_bw_gbps(page_sz)
        xfer_us = (n_bytes / eff_bw) / 1_000.0
        n_tx = max(1, math.ceil(n_bytes / page_sz))
        lat_us = (self.cxl_latency_ns / 1_000.0) * math.ceil(n_tx / self.cxl_qd_max)
        return xfer_us + lat_us

    def c2c_fetch_time_us(self, n_bytes: int) -> float:
        """Pure NVLink-C2C transfer + latency time in microseconds."""
        if n_bytes <= 0:
            return 0.0
        xfer_us = (n_bytes / self.c2c_bw_gbps) / 1_000.0
        return xfer_us + (self.c2c_latency_ns / 1_000.0)

    def nvme_fetch_time_us(self, n_bytes: int) -> float:
        """Pure NVMe transfer + latency time in microseconds."""
        if n_bytes <= 0:
            return 0.0
        xfer_us = (n_bytes / self.nvme_bw_gbps) / 1_000.0
        return xfer_us + (self.nvme_latency_ns / 1_000.0)

    def recompute_chunk_time_ms(self) -> float:
        """Time in ms to recompute one 16K-token KV block on GPU."""
        total_flops = self.chunk_tokens * self.prefill_flops_per_token
        return (total_flops / (self.prefill_tflops_effective * 1e12)) * 1_000.0


def mg1_queueing_delay_us(rho: float, mean_service_us: float, cv2: float = 1.5) -> float:
    """Pollaczek-Khinchine M/G/1 mean queueing delay in microseconds.

    W_q = (rho / (1 - rho)) * mean_service_us * (1 + cv2) / 2.
    Clamps rho at 0.992 to represent finite-horizon saturation blowup without Inf.
    """
    if rho <= 0.0:
        return 0.0
    r = min(rho, 0.992)
    return (r / (1.0 - r)) * mean_service_us * 0.5 * (1.0 + cv2)


def hazard_breakeven_threshold(c_stall_us: float, c_false_us: float) -> float:
    """Exact HazardPrefetch-CXL break-even probability p* = C_false / (C_stall + C_false)."""
    if c_stall_us <= 0.0:
        return 1.0
    if c_false_us <= 0.0:
        return 0.0
    return c_false_us / (c_stall_us + c_false_us)


def cxl_bi_traffic_bytes(num_mutable_writes: int, num_sharers: int, msg_bytes: int = 64) -> int:
    """Exact CXL 3.1 Back-Invalidation traffic in bytes: w * (sharers - 1) * msg_bytes."""
    if num_mutable_writes <= 0 or num_sharers <= 1:
        return 0
    return num_mutable_writes * (num_sharers - 1) * msg_bytes


def make_cxl3_64g_profile(num_nodes: int = 8) -> FabricProfile:
    """Baseline 2027+ cluster: HBM3e + 900 GB/s NVLink-C2C + 64 GB/s CXL 3.1 pooled switch."""
    return FabricProfile(
        name="CXL3.1-64GBs-NVLinkC2C",
        num_nodes=num_nodes,
        cxl_bw_gbps=64.0,
        cxl_latency_ns=320.0,
    )


def make_cxl3_128g_profile(num_nodes: int = 8) -> FabricProfile:
    """High-bandwidth 2027+ cluster: HBM3e + 900 GB/s NVLink-C2C + 128 GB/s CXL 3.1 x16."""
    return FabricProfile(
        name="CXL3.1-128GBs-NVLinkC2C",
        num_nodes=num_nodes,
        cxl_bw_gbps=128.0,
        cxl_latency_ns=260.0,
    )
