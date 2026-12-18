"""Hardware profiles and flash physics models for ZNS NVMe + CXL-RAM vs Conventional FTL NVMe.

Models realistic enterprise Gen5 NVMe SSDs (Conventional FTL with 14% over-provisioning vs
NVMe 2.0 Zoned Namespace SSD) paired with a CXL 3.1 DRAM write-coalescing pool.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class StorageHardwareProfile:
    """Enterprise Gen5 NVMe (Conventional FTL / ZNS) + CXL 3.1 DRAM hardware parameters."""

    name: str = "Gen5-Enterprise-ZNS-CXL3"
    # SSD geometry & endurance
    ssd_capacity_gb: float = 15360.0        # 15.36 TB enterprise NVMe SSD
    rated_dwpd: float = 3.0                 # 3.0 Drive Writes Per Day over 5-year warranty
    warranty_years: float = 5.0
    over_provisioning: float = 0.14         # 14% OP for conventional FTL SSD
    # ZNS parameters (NVMe 2.0 Zoned Namespaces)
    zone_capacity_mb: float = 1024.0        # 1.0 GB append-only flash zones
    zns_append_unit_kb: int = 256           # 256 KB optimal ZNS append / NAND superpage stripe
    max_open_zones: int = 14                # Standard enterprise ZNS controller limit (e.g. WD ZN540/Samsung ZNS)
    max_active_zones: int = 14
    num_nand_channels: int = 16
    dies_per_channel: int = 4
    # Bandwidths (GB/s)
    seq_write_bw_gbps: float = 10.0         # Sustained sequential flash write bandwidth
    seq_read_bw_gbps: float = 14.0          # Sustained sequential flash read bandwidth
    random_4k_write_iops: float = 400_000.0 # ~1.64 GB/s ceiling for unaligned 4 KB random FTL writes
    # Latencies (milliseconds)
    base_read_lat_ms: float = 0.090         # 90 us NAND page read + PCIe Gen5 transfer
    base_write_lat_ms: float = 0.065        # 65 us controller DRAM/SLC-buffered write ack
    nand_program_ms: float = 0.450          # 450 us TLC NAND page program
    nand_erase_ms: float = 4.500            # 4.5 ms NAND block erase (blocks die reads during GC)
    # CXL 3.1 DRAM pool
    cxl_ring_capacity_gb: float = 64.0      # 64 GB byte-addressable CXL-RAM write-coalescing ring
    cxl_bw_gbps: float = 64.0               # 64 GB/s CXL 3.1 x16 bandwidth
    cxl_lat_ms: float = 0.0003              # 300 ns CXL.mem access latency
    # Read-isolation write pacing ceiling on ZNS channels
    zns_write_rho_cap: float = 0.75

    @property
    def total_nand_endurance_tbw(self) -> float:
        """Total physical NAND Terabytes Written (TBW) before wear-out."""
        return (self.ssd_capacity_gb / 1000.0) * self.rated_dwpd * 365.0 * self.warranty_years

    def effective_dwpd(self, waf: float) -> float:
        """Effective host-visible Drive Writes Per Day for a given Write Amplification Factor."""
        return self.rated_dwpd / max(1.0, waf)

    def endurance_lifetime_years(self, host_gb_per_day: float, waf: float) -> float:
        """Projected SSD lifetime in years under sustained daily host write volume and WAF."""
        daily_flash_tb = (host_gb_per_day / 1000.0) * max(1.0, waf)
        if daily_flash_tb <= 0.0:
            return float("inf")
        return self.total_nand_endurance_tbw / (daily_flash_tb * 365.0)

    def min_cxl_ring_gb(
        self,
        checkpoint_size_gb: float,
        burst_rate_gbps: float,
        num_classes: int,
    ) -> float:
        """Exact minimum CXL-RAM ring capacity C_ring* for zero GPU checkpoint burst stall."""
        staging_gb = (num_classes * self.zns_append_unit_kb) / (1024.0 * 1024.0)
        if burst_rate_gbps <= self.seq_write_bw_gbps:
            return staging_gb
        excess_fraction = 1.0 - (self.seq_write_bw_gbps / burst_rate_gbps)
        return checkpoint_size_gb * excess_fraction + staging_gb

    def unaligned_ftl_write_bw_gbps(self, write_size_kb: int) -> float:
        """Effective Conventional FTL write bandwidth under small random writes."""
        if write_size_kb >= 64:
            return self.seq_write_bw_gbps
        # IOPS-limited + RMW penalty for sub-64 KB random FTL writes
        iops_bw = (self.random_4k_write_iops * (write_size_kb * 1024.0)) / 1e9
        # Sub-16KB triggers additional FTL L2P mapping cache misses
        l2p_factor = 0.72 if write_size_kb <= 4 else (0.85 if write_size_kb <= 16 else 0.94)
        return min(self.seq_write_bw_gbps, iops_bw * l2p_factor)

    def padding_waf_for_direct_zns(self, write_size_kb: int) -> float:
        """Padding write amplification when writing uncoalesced small I/Os directly to ZNS."""
        if write_size_kb <= 0:
            raise ValueError("write_size_kb must be positive")
        if write_size_kb >= self.zns_append_unit_kb:
            return math.ceil(write_size_kb / self.zns_append_unit_kb) * (
                self.zns_append_unit_kb / write_size_kb
            )
        return self.zns_append_unit_kb / float(write_size_kb)


DEFAULT_HARDWARE = StorageHardwareProfile()
