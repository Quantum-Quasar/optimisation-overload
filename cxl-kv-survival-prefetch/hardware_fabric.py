"""Hardware fabric model for coherent NVLink-C2C / CXL 3.1 / Gen5 NVMe KV tiers.

Models exact transfer times, base fabric latencies, capacity budgets, and
closed-form break-even probability thresholds for prefetching and NVMe write-back.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TierSpec:
    """Physical parameters for a single KV memory tier."""

    name: str
    read_bw_gbps: float      # GB/s (decimal, 1e9 bytes/s)
    write_bw_gbps: float     # GB/s
    base_latency_us: float   # One-way fabric/media access latency in microseconds
    capacity_blocks: int     # Resident block capacity in the simulation
    write_endurance_cost: float  # Normalized wear/energy cost per byte written


@dataclass(frozen=True)
class FabricProfile:
    """Coherent multi-tier KV fabric profile."""

    name: str
    block_size_mb: float
    c2c: TierSpec            # Tier 0: NVLink-C2C coherent GPU-host fabric (900 GB/s)
    cxl: TierSpec            # Tier 1: CXL 3.1 coherent memory pool (128 GB/s)
    nvme: TierSpec           # Tier 2: Gen5 RAID-0 NVMe tier (28 GB/s)
    tail_slo_us: float       # Strict p99 per-step stall SLO budget in microseconds
    recompute_time_us: float # Time to recompute one KV block instead of fetching
    layer_compute_us: float  # Compute time per transformer layer during decode

    @property
    def block_size_bytes(self) -> float:
        return self.block_size_mb * 1e6

    def fetch_time_us(self, tier_name: str, num_blocks: int = 1) -> float:
        """Exact transfer + base latency in microseconds for fetching blocks from tier."""
        spec = self.get_tier(tier_name)
        if num_blocks <= 0:
            return 0.0
        total_bytes = num_blocks * self.block_size_bytes
        # bytes / (GB/s * 1e9) * 1e6 = bytes / (read_bw_gbps * 1e3)
        transfer_us = total_bytes / (spec.read_bw_gbps * 1e3)
        return spec.base_latency_us + transfer_us

    def write_time_us(self, tier_name: str, num_blocks: int = 1) -> float:
        """Exact write latency in microseconds for demoting blocks to tier."""
        spec = self.get_tier(tier_name)
        if num_blocks <= 0:
            return 0.0
        total_bytes = num_blocks * self.block_size_bytes
        transfer_us = total_bytes / (spec.write_bw_gbps * 1e3)
        return spec.base_latency_us + transfer_us

    def get_tier(self, tier_name: str) -> TierSpec:
        if tier_name == "c2c":
            return self.c2c
        if tier_name == "cxl":
            return self.cxl
        if tier_name == "nvme":
            return self.nvme
        raise ValueError(f"Unknown tier: {tier_name}")

    def prefetch_break_even_prob(self, src_tier: str, dst_tier: str = "c2c") -> float:
        """Minimum hit probability p* for a speculative prefetch to break even on latency.

        If a prefetch from `src_tier` to `dst_tier` hits (prob p), it saves
        `S = fetch(src) - fetch(dst)` on the critical path.
        If it misses (prob 1 - p), it incurs wasted bandwidth / contention penalty
        `W = write(dst) + transfer_cost(src)` (modeled as fraction of fetch(src)).
        Break-even: p * S >= (1 - p) * W  =>  p* = W / (S + W).
        """
        t_src = self.fetch_time_us(src_tier)
        t_dst = self.fetch_time_us(dst_tier)
        benefit = max(0.0, t_src - t_dst)
        # Wasted prefetch occupies src read link + dst write path
        cost = self.write_time_us(dst_tier) + (t_src - self.get_tier(src_tier).base_latency_us)
        if benefit <= 0.0:
            return 1.0
        return cost / (benefit + cost)

    def nvme_admission_threshold(self) -> float:
        """Minimum reuse probability p*_nvme for admitting a block to NVMe write-back.

        Consistent with TierGate-KV: p*_nvme = (T_write + T_read) / T_recompute.
        Clamped to [0, 1].
        """
        t_write = self.write_time_us("nvme")
        t_read = self.fetch_time_us("nvme")
        if self.recompute_time_us <= 0.0:
            return 1.0
        return min(1.0, (t_write + t_read) / self.recompute_time_us)

    def optimal_lookahead_depth(self, src_tier: str) -> int:
        """Closed-form optimal layer lookahead depth delta* = ceil(T_fetch / T_layer)."""
        t_fetch = self.fetch_time_us(src_tier)
        return max(1, int(math.ceil(t_fetch / self.layer_compute_us)))

    def slack_prefetch_budget_blocks(self, src_tier: str, current_stall_us: float) -> int:
        """Maximum blocks admissible into the prefetch queue without violating tail SLO."""
        remaining_us = self.tail_slo_us - current_stall_us
        if remaining_us <= 0.0:
            return 0
        spec = self.get_tier(src_tier)
        per_block_transfer_us = self.block_size_bytes / (spec.read_bw_gbps * 1e3)
        if remaining_us < spec.base_latency_us + per_block_transfer_us:
            return 0
        return int((remaining_us - spec.base_latency_us) // per_block_transfer_us)


def default_cxl31_c2c_profile(
    c2c_cap: int = 32,
    cxl_cap: int = 128,
    nvme_cap: int = 4096,
    block_size_mb: float = 2.0,
    tail_slo_us: float = 120.0,
) -> FabricProfile:
    """Canonical Audit v2 Frontier #6 fabric profile.

    - NVLink-C2C: 900 GB/s, 0.15 us base latency
    - CXL 3.1:    128 GB/s, 0.35 us base latency
    - NVMe:        28 GB/s R / 22 GB/s W, 45.0 us base latency
    """
    return FabricProfile(
        name="nvlink_c2c_cxl31_nvme",
        block_size_mb=block_size_mb,
        c2c=TierSpec(
            name="c2c",
            read_bw_gbps=900.0,
            write_bw_gbps=900.0,
            base_latency_us=0.15,
            capacity_blocks=c2c_cap,
            write_endurance_cost=0.0,
        ),
        cxl=TierSpec(
            name="cxl",
            read_bw_gbps=128.0,
            write_bw_gbps=128.0,
            base_latency_us=0.35,
            capacity_blocks=cxl_cap,
            write_endurance_cost=0.0,
        ),
        nvme=TierSpec(
            name="nvme",
            read_bw_gbps=28.0,
            write_bw_gbps=22.0,
            base_latency_us=45.0,
            capacity_blocks=nvme_cap,
            write_endurance_cost=1.0,
        ),
        tail_slo_us=tail_slo_us,
        recompute_time_us=480.0,   # Full KV block recompute at long context
        layer_compute_us=30.0,     # Decode layer compute budget
    )
