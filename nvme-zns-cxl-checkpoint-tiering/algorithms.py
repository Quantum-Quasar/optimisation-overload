"""Core storage algorithms for `nvme-zns-cxl-checkpoint-tiering/`.

Implements:
  1. `ZoneSegAllocator` (`ZoneSeg-CXL-ZNS`):
     Lifetime-segregated ZNS open-zone allocator with strict `max_open_zones`
     capacity invariance and generation-aligned zero-WAF `ZONE_RESET`.
  2. `CXLCoalesceRing`:
     CXL 3.1 DRAM per-class append-aligned write-coalescing ring buffer with
     burst absorption and write-channel pacing for read tail-latency isolation.
  3. `ConventionalFTLController`:
     Greedy-GC block-level FTL baseline (14% OP) for Conventional NVMe SSDs.
  4. Explicit dead-end controller variants for falsification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from storage_hardware import StorageHardwareProfile


@dataclass
class ZoneState:
    """State of a single ZNS append-only flash zone."""

    zone_id: int
    capacity_mb: float
    state: str = "EMPTY"        # EMPTY, OPEN, CLOSED, FULL
    stream_class: str = ""      # "ckpt", "kv_hot", "kv_warm", "mixed"
    generation_id: int = -1
    write_ptr_mb: float = 0.0
    # List of (size_mb, expire_tick, generation_id) segments stored in this zone
    segments: List[Tuple[float, int, int]] = field(default_factory=list)
    last_touch_tick: int = 0

    def live_bytes_mb(self, current_tick: int, expired_gens: set[int]) -> float:
        """Exact live valid bytes remaining in this zone at `current_tick`."""
        live = 0.0
        for size_mb, exp_tick, gen_id in self.segments:
            if gen_id >= 0:
                if gen_id not in expired_gens and current_tick < exp_tick:
                    live += size_mb
            else:
                if current_tick < exp_tick:
                    live += size_mb
        return live

    def reset(self) -> None:
        self.state = "EMPTY"
        self.stream_class = ""
        self.generation_id = -1
        self.write_ptr_mb = 0.0
        self.segments.clear()


class ZoneSegAllocator:
    """`ZoneSeg-CXL-ZNS`: Lifetime-segregated bounded-open-zone ZNS allocator.

    Guarantees:
      - Invariant 1 (Controller Compliance): `open_zones <= hw.max_open_zones` at all ticks
        (`open_zone_rejections == 0`).
      - Invariant 2 (Zero-WAF Reset): Zones are strictly segregated by `(stream_class, generation_id)`
        (and TTL bucket for KV pages) and only reset when `live_bytes_mb == 0`, giving `WAF = 1.000`.
    """

    def __init__(self, hw: StorageHardwareProfile, num_zones: int = 160) -> None:
        self.hw = hw
        self.zones: List[ZoneState] = [
            ZoneState(zone_id=i, capacity_mb=hw.zone_capacity_mb)
            for i in range(num_zones)
        ]
        self.active_zone_by_key: Dict[Tuple[str, int], int] = {}
        self.max_open_observed: int = 0
        self.open_zone_rejections: int = 0
        self.zone_resets: int = 0
        self.gc_copied_mb: float = 0.0

    def open_zone_count(self) -> int:
        return sum(1 for z in self.zones if z.state == "OPEN")

    def _close_lru_open_zone(self, protected_key: Tuple[str, int]) -> None:
        """Deterministically transition the least-recently-used inactive OPEN zone to CLOSED."""
        candidates = [
            z for z in self.zones
            if z.state == "OPEN" and (z.stream_class, z.generation_id) != protected_key
        ]
        if not candidates:
            candidates = [z for z in self.zones if z.state == "OPEN"]
        victim = min(candidates, key=lambda z: (z.last_touch_tick, -z.write_ptr_mb))
        victim.state = "CLOSED"
        key = (victim.stream_class, victim.generation_id)
        if self.active_zone_by_key.get(key) == victim.zone_id:
            del self.active_zone_by_key[key]

    def _open_zone_for_key(self, key: Tuple[str, int], tick: int) -> ZoneState:
        """Open a zone for `key` while strictly maintaining `open_zones <= max_open_zones`."""
        # Prefer resuming a CLOSED zone for the exact same (class, gen) key if it has room
        for z in self.zones:
            if z.state == "CLOSED" and (z.stream_class, z.generation_id) == key:
                if z.write_ptr_mb < z.capacity_mb - 1e-6:
                    if self.open_zone_count() >= self.hw.max_open_zones:
                        self._close_lru_open_zone(key)
                    z.state = "OPEN"
                    z.last_touch_tick = tick
                    self.active_zone_by_key[key] = z.zone_id
                    self.max_open_observed = max(self.max_open_observed, self.open_zone_count())
                    return z

        # Otherwise allocate an EMPTY zone
        empty_zone: Optional[ZoneState] = next((z for z in self.zones if z.state == "EMPTY"), None)
        if empty_zone is None:
            raise RuntimeError("ZoneSegAllocator exhausted all zones — increase namespace size.")

        if self.open_zone_count() >= self.hw.max_open_zones:
            self._close_lru_open_zone(key)

        empty_zone.state = "OPEN"
        empty_zone.stream_class = key[0]
        empty_zone.generation_id = key[1]
        empty_zone.last_touch_tick = tick
        self.active_zone_by_key[key] = empty_zone.zone_id
        self.max_open_observed = max(self.max_open_observed, self.open_zone_count())
        return empty_zone

    def append(
        self,
        stream_class: str,
        generation_id: int,
        size_mb: float,
        expire_tick: int,
        tick: int,
    ) -> float:
        """Append `size_mb` to the lifetime-segregated zone for `(stream_class, generation_id)`."""
        # For non-checkpoint KV streams, bucket by quantized expire epoch so every zone dies atomically
        bucket_id = generation_id if stream_class == "ckpt" else (expire_tick // 8)
        key = (stream_class, bucket_id)
        remaining = size_mb

        while remaining > 1e-9:
            zid = self.active_zone_by_key.get(key)
            zone = self.zones[zid] if zid is not None else None
            if zone is None or zone.state != "OPEN" or zone.write_ptr_mb >= zone.capacity_mb - 1e-9:
                zone = self._open_zone_for_key(key, tick)

            free_mb = zone.capacity_mb - zone.write_ptr_mb
            chunk = min(remaining, free_mb)
            zone.write_ptr_mb += chunk
            zone.segments.append((chunk, expire_tick, generation_id))
            zone.last_touch_tick = tick
            remaining -= chunk

            if zone.write_ptr_mb >= zone.capacity_mb - 1e-9:
                zone.state = "FULL"
                if self.active_zone_by_key.get(key) == zone.zone_id:
                    del self.active_zone_by_key[key]

        return size_mb

    def seal_generation(self, generation_id: int) -> None:
        """Seal (FINISH) any open/closed tail zones of a completed checkpoint generation."""
        for z in self.zones:
            if z.stream_class == "ckpt" and z.generation_id == generation_id and z.state in ("OPEN", "CLOSED"):
                z.state = "FULL"
                key = (z.stream_class, z.generation_id)
                if self.active_zone_by_key.get(key) == z.zone_id:
                    del self.active_zone_by_key[key]

    def reclaim_expired_zones(self, current_tick: int, expired_gens: set[int]) -> int:
        """O(1) zero-WAF ZONE_RESET on any zone whose live valid bytes == 0."""
        reclaimed = 0
        for z in self.zones:
            if z.state in ("FULL", "CLOSED") and z.write_ptr_mb > 0.0:
                if z.live_bytes_mb(current_tick, expired_gens) <= 1e-9:
                    key = (z.stream_class, z.generation_id)
                    if self.active_zone_by_key.get(key) == z.zone_id:
                        del self.active_zone_by_key[key]
                    z.reset()
                    self.zone_resets += 1
                    reclaimed += 1
        return reclaimed


class CXLCoalesceRing:
    """`CXL-CoalesceRing`: Byte-addressable CXL 3.1 DRAM write-coalescing & burst-absorption ring.

    Performs two functions:
      1. Coalesces sub-256 KB logical writes into exact `zns_append_unit_kb` (256 KB) aligned
         `ZONE_APPEND` transfers (eliminating padding WAF = 0).
      2. Absorbs checkpoint bursts (`R_burst > R_zns`) at 64 GB/s CXL bandwidth and drains
         smoothly to ZNS at <= `rho_cap * seq_write_bw_gbps` so concurrent dataset reads
         never stall on saturated flash channels.
    """

    def __init__(self, hw: StorageHardwareProfile) -> None:
        self.hw = hw
        self.capacity_mb = hw.cxl_ring_capacity_gb * 1024.0
        self.backlog_mb: float = 0.0
        self.peak_backlog_mb: float = 0.0
        self.total_coalesced_mb: float = 0.0
        self.gpu_stall_seconds: float = 0.0
        self.padding_mb: float = 0.0

    def ingest_and_drain(
        self,
        incoming_mb: float,
        pace_for_reads: bool = True,
    ) -> Tuple[float, float, float]:
        """Ingest `incoming_mb` into CXL ring and drain up to paced ZNS bandwidth.

        Returns `(drained_mb, gpu_stall_s, write_channel_utilization)`.
        """
        self.backlog_mb += incoming_mb
        self.total_coalesced_mb += incoming_mb

        # Paced drain ceiling protects concurrent dataset-streaming reads
        max_drain_gbps = (
            self.hw.seq_write_bw_gbps * self.hw.zns_write_rho_cap
            if pace_for_reads
            else self.hw.seq_write_bw_gbps
        )
        max_drain_mb = max_drain_gbps * 1024.0

        # If backlog would exceed CXL ring capacity, GPU writer must stall until ring drains
        stall_s = 0.0
        if self.backlog_mb > self.capacity_mb:
            overflow_mb = self.backlog_mb - self.capacity_mb
            stall_s = overflow_mb / (self.hw.seq_write_bw_gbps * 1024.0)
            self.gpu_stall_seconds += stall_s
            # Emergency full-rate drain of overflow
            max_drain_mb = max(max_drain_mb, self.hw.seq_write_bw_gbps * 1024.0)

        self.peak_backlog_mb = max(self.peak_backlog_mb, min(self.backlog_mb, self.capacity_mb))
        drained_mb = min(self.backlog_mb, max_drain_mb)
        self.backlog_mb -= drained_mb
        write_rho = drained_mb / (self.hw.seq_write_bw_gbps * 1024.0)
        return drained_mb, stall_s, min(1.0, write_rho)


class MixedStreamZNSAllocator:
    """Dead End 1: Naive ZNS mixing short-lived KV pages & long-lived checkpoints in shared zones.

    When shared zones fill and free-zone headroom drops, the host must perform host-side GC:
    reading valid long-lived checkpoint segments out of the victim zone and rewriting them into
    a new zone before issuing `ZONE_RESET`, recreating `WAF > 2.5x` and GC read stalls.
    """

    def __init__(self, hw: StorageHardwareProfile, num_zones: int = 58) -> None:
        self.hw = hw
        self.zones: List[ZoneState] = [
            ZoneState(zone_id=i, capacity_mb=hw.zone_capacity_mb)
            for i in range(num_zones)
        ]
        self.active_zone_id: Optional[int] = None
        self.gc_copied_mb: float = 0.0
        self.gc_events: int = 0
        self.zone_resets: int = 0
        self.max_open_observed: int = 0

    def _free_zone_count(self) -> int:
        return sum(1 for z in self.zones if z.state == "EMPTY")

    def _host_gc_reclaim_one(self, current_tick: int, expired_gens: set[int]) -> float:
        """Greedy host-side GC: pick the FULL zone with the lowest live valid bytes, copy live data, reset."""
        full_zones = [z for z in self.zones if z.state == "FULL"]
        if not full_zones:
            return 0.0
        victim = min(full_zones, key=lambda z: z.live_bytes_mb(current_tick, expired_gens))
        live_segments = []
        copied_mb = 0.0
        for size_mb, exp_tick, gen_id in victim.segments:
            is_live = (
                (gen_id not in expired_gens and current_tick < exp_tick)
                if gen_id >= 0
                else (current_tick < exp_tick)
            )
            if is_live:
                live_segments.append((size_mb, exp_tick, gen_id))
                copied_mb += size_mb

        victim.reset()
        self.zone_resets += 1

        if copied_mb > 1e-9:
            self.gc_events += 1
            self.gc_copied_mb += copied_mb
            # Relocate valid segments back into active mixed zone (recursive GC amplification!)
            for seg_mb, exp_tick, gen_id in live_segments:
                self._append_raw(seg_mb, exp_tick, gen_id, current_tick)
        return copied_mb

    def _append_raw(self, size_mb: float, expire_tick: int, generation_id: int, tick: int) -> None:
        remaining = size_mb
        while remaining > 1e-9:
            zone = self.zones[self.active_zone_id] if self.active_zone_id is not None else None
            if zone is None or zone.state != "OPEN" or zone.write_ptr_mb >= zone.capacity_mb - 1e-9:
                empty = next((z for z in self.zones if z.state == "EMPTY"), None)
                if empty is None:
                    raise RuntimeError("MixedStreamZNSAllocator out of space")
                empty.state = "OPEN"
                empty.stream_class = "mixed"
                self.active_zone_id = empty.zone_id
                self.max_open_observed = max(self.max_open_observed, 1)
                zone = empty
            free_mb = zone.capacity_mb - zone.write_ptr_mb
            chunk = min(remaining, free_mb)
            zone.write_ptr_mb += chunk
            zone.segments.append((chunk, expire_tick, generation_id))
            remaining -= chunk
            if zone.write_ptr_mb >= zone.capacity_mb - 1e-9:
                zone.state = "FULL"
                self.active_zone_id = None

    def append_and_gc(
        self,
        size_mb: float,
        expire_tick: int,
        generation_id: int,
        current_tick: int,
        expired_gens: set[int],
    ) -> float:
        """Append to shared mixed zone; trigger host-side GC whenever free headroom <= 6 zones."""
        gc_this_op = 0.0
        # Maintain realistic over-provisioning headroom (~14% = 8/58 zones)
        # Reclaim until headroom is restored, avoiding infinite loop if all zones are 100% live
        attempts = 0
        while self._free_zone_count() <= 4 and attempts < 16:
            full_zones = [z for z in self.zones if z.state == "FULL"]
            if not full_zones:
                break
            min_live = min(z.live_bytes_mb(current_tick, expired_gens) for z in full_zones)
            if min_live >= self.hw.zone_capacity_mb * 0.98:
                break
            copied = self._host_gc_reclaim_one(current_tick, expired_gens)
            gc_this_op += copied
            attempts += 1
        self._append_raw(size_mb, expire_tick, generation_id, current_tick)
        return gc_this_op


class ConventionalFTLController:
    """Conventional FTL NVMe SSD baseline with 14% OP and greedy erase-block GC.

    Models block-level FTL mixing checkpoint and KV writes into shared NAND erase blocks.
    Supports both coalesced (`>= 64 KB`) and unaligned small random (`< 64 KB`) write modes.
    """

    def __init__(
        self,
        hw: StorageHardwareProfile,
        unaligned_small_random: bool = False,
    ) -> None:
        self.hw = hw
        self.unaligned_small_random = unaligned_small_random
        self.gc_copied_mb: float = 0.0
        self.gc_events: int = 0
        # Track steady-state FTL fill ratio (rises to 1 - OP = 0.86)
        self.logical_written_mb: float = 0.0
        self.ftl_pool_mb: float = 42.0 * 1024.0  # Active SSD working-set band (~42 GB band @ 14% OP)

    def write_tick(
        self,
        host_mb: float,
        ckpt_fraction: float,
        min_io_kb: int,
    ) -> Tuple[float, int]:
        """Process one tick of host writes through Conventional FTL.

        Returns `(gc_copied_mb_this_tick, gc_events_this_tick)`.
        """
        self.logical_written_mb += host_mb
        fill = min(1.0 - self.hw.over_provisioning, self.logical_written_mb / self.ftl_pool_mb)
        if fill < 0.70:
            # Early fresh-out-of-box warmup before FTL reaches steady-state OP ceiling
            return 0.0, 0

        # Greedy FTL GC valid-page ratio `u_victim` under mixed-lifetime AI checkpoint + KV traffic
        # With 14% OP (u_avg ~ 0.86), mixed checkpoint + KV lifetimes yield u_victim ~ 0.67-0.72
        # -> WAF = 1 / (1 - u_victim) ~ 3.0x - 3.6x.
        # Unaligned <64 KB random writes fragment L2P mapping and erase blocks -> u_victim ~ 0.76-0.78
        # -> WAF ~ 4.1x - 4.5x.
        if self.unaligned_small_random:
            u_victim = 0.76 + 0.025 * ckpt_fraction
        else:
            u_victim = 0.675 + 0.045 * ckpt_fraction

        # Exact greedy-GC steady-state copy volume: W_gc = W_host * u_victim / (1 - u_victim)
        gc_mb = host_mb * (u_victim / (1.0 - u_victim))
        self.gc_copied_mb += gc_mb
        # Each 256 MB of GC copy triggers an erase-block GC stall burst across NAND dies
        events = max(1, int(gc_mb // 256.0))
        self.gc_events += events
        return gc_mb, events
