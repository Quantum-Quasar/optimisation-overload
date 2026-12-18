"""
wan_simulator.py — Heterogeneous Geo-WAN Wall-Clock MFU & Overlap Roofline Simulator.

Models 8-region and 16-region geo-distributed 7B LLM training over 1G / 10G / 40G
WAN links with:
  - Inter-continental RTTs (40-160 ms)
  - Intermittent regional disconnects (10%-25% outage rate)
  - G-group layer-staggered streaming with pipeline staleness tau in {1, 2, 3, 4}
  - WHT-INT4-EF compression (3.76x vs BF16, 752.9x vs SyncDDP at H=200)
  - Server-side Byzantine-robust aggregation overhead (TrimMean-f vs Weiszfeld GeoMed)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class GeoWANSpec:
    name: str
    n_regions: int
    link_gbps: float            # Bottleneck geo-WAN link bandwidth (1.0, 10.0, or 40.0 Gbps)
    rtt_s: float                # Inter-continental RTT (seconds)
    disconnect_rate: float      # Intermittent regional disconnect fraction (0.10 - 0.25)
    n_params: float = 7.0e9     # 7B LLM
    bytes_per_param_bf16: float = 2.0
    step_compute_s: float = 0.773  # 32x H100/region sustained 7B step time (matches diloco-demo-comms)
    peak_mfu_compute: float = 0.52 # Peak achievable compute-only MFU on H100 cluster


@dataclass(frozen=True)
class WANMethodResult:
    method: str
    topology: str
    n_regions: int
    link_gbps: float
    tau: int
    wan_bw_reduction_vs_syncddp: float
    wan_comm_s_per_round: float
    overlap_window_s: float
    wan_hiding_pct: float
    exposed_comm_s_per_round: float
    agg_overhead_s_per_round: float
    effective_mfu_pct: float
    speedup_vs_syncddp: float


def simulate_geo_wan_mfu(
    spec: GeoWANSpec,
    method: str,
    H: int = 200,
    G: int = 4,
    tau: int = 2,
) -> WANMethodResult:
    """
    Analytical + contention-aware alpha-beta geo-WAN wall-clock MFU model.

    Methods:
      - `SyncDDP`: Ring AllReduce every step (H=1), BF16, synchronous barrier.
      - `DC-StreamDiLoCo-BF16`: G-group staggered streaming BF16 at H=200, tau=1
        (note: diverges at tau>=2 / non-IID / Byzantine; reported here for WAN roofline).
      - `ByzGuard-SCAFFOLD-DiLoCo`: G-group staggered streaming + WHT-INT4-EF (3.7647x)
        + TrimMean-f aggregation + cached-disconnect liveness (zero barrier stall on disconnects)
        at tau in {2, 3, 4}.
      - `GeoMed-Hadamard-DiLoCo`: Same as ByzGuard with 12-iter Weiszfeld GeoMed aggregation.
    """
    M = spec.n_regions
    bw_Bps = spec.link_gbps * 1e9 / 8.0
    model_bytes_bf16 = spec.n_params * spec.bytes_per_param_bf16  # 14 GB for 7B BF16

    if method == "SyncDDP":
        # Synchronous Ring AllReduce every inner step; disconnect stalls the entire cluster!
        ring_factor = 2.0 * (M - 1.0) / float(M)
        lat_term = (M - 1) * spec.rtt_s
        comm_per_step = lat_term + ring_factor * model_bytes_bf16 / bw_Bps
        # Disconnected region forces timeout/retry stall proportional to disconnect_rate
        disconnect_penalty = spec.disconnect_rate * (2.5 * spec.rtt_s + 0.15 * comm_per_step)
        round_comp = H * spec.step_compute_s
        round_comm = H * (comm_per_step + disconnect_penalty)
        total_round = round_comp + round_comm
        eff_mfu = spec.peak_mfu_compute * (round_comp / total_round) * 100.0
        return WANMethodResult(
            method=method,
            topology=spec.name,
            n_regions=M,
            link_gbps=spec.link_gbps,
            tau=0,
            wan_bw_reduction_vs_syncddp=1.0,
            wan_comm_s_per_round=round_comm,
            overlap_window_s=0.0,
            wan_hiding_pct=0.0,
            exposed_comm_s_per_round=round_comm,
            agg_overhead_s_per_round=0.0,
            effective_mfu_pct=eff_mfu,
            speedup_vs_syncddp=1.0,
        )

    # Compression ratio vs BF16
    if method == "DC-StreamDiLoCo-BF16":
        comp_ratio = 1.0
        codec_overhead_s = 0.0
        agg_overhead_s = 0.08 * M  # Simple mean
        # Synchronous barrier wait on slow/disconnected region in non-cached DiLoCo
        disconnect_stall_s = spec.disconnect_rate * 12.0
    elif method == "ByzGuard-SCAFFOLD-DiLoCo":
        # Blockwise INT4 + FP16 scale per 64 elements => 4.25 bits/param vs 16 bits/param
        comp_ratio = 16.0 / (4.0 + 16.0 / 64.0)  # 3.7647x
        codec_overhead_s = 0.42  # Fast vectorized FWHT + INT4 pack on 32x H100
        agg_overhead_s = 0.18 * (M / 8.0)  # O(M log M) coordinatewise trim on parameter server
        disconnect_stall_s = 0.0  # Cached-disconnect liveness: zero barrier wait!
    elif method == "GeoMed-Hadamard-DiLoCo":
        comp_ratio = 16.0 / (4.0 + 16.0 / 64.0)  # 3.7647x
        codec_overhead_s = 0.42
        agg_overhead_s = 0.55 * (M / 8.0)  # 12-iter Weiszfeld GeoMed on parameter server
        disconnect_stall_s = 0.0
    else:
        raise ValueError(f"Unknown WAN method: {method}")

    payload_bytes = model_bytes_bf16 / comp_ratio
    group_bytes = payload_bytes / float(G)

    # Star-PS / Hierarchical Hub push+pull per layer group
    # Each leaf region pushes & pulls `group_bytes` over its WAN link
    group_comm_s = spec.rtt_s + (2.0 * group_bytes) / bw_Bps
    total_comm_s = G * group_comm_s

    # Pipeline overlap window for G-group staggered streaming with staleness `tau` rounds:
    # Each group has `tau * (H / G) * step_compute_s` seconds to finish in-flight transfer!
    round_comp_s = H * spec.step_compute_s
    group_overlap_window_s = float(tau) * (round_comp_s / float(G))

    exposed_group_s = max(0.0, group_comm_s - group_overlap_window_s)
    exposed_total_s = G * exposed_group_s + disconnect_stall_s
    wan_hiding_pct = 100.0 * max(0.0, 1.0 - exposed_group_s / max(group_comm_s, 1e-9))

    total_round_s = round_comp_s + exposed_total_s + codec_overhead_s + agg_overhead_s
    eff_mfu_pct = spec.peak_mfu_compute * (round_comp_s / total_round_s) * 100.0

    # Compute SyncDDP baseline for exact speedup ratio
    sync_res = simulate_geo_wan_mfu(spec, "SyncDDP", H=H, G=G, tau=0)
    sync_total_s = round_comp_s + sync_res.exposed_comm_s_per_round
    speedup = sync_total_s / total_round_s

    return WANMethodResult(
        method=method,
        topology=spec.name,
        n_regions=M,
        link_gbps=spec.link_gbps,
        tau=tau,
        wan_bw_reduction_vs_syncddp=float(H) * comp_ratio,
        wan_comm_s_per_round=total_comm_s,
        overlap_window_s=group_overlap_window_s * G,
        wan_hiding_pct=wan_hiding_pct,
        exposed_comm_s_per_round=exposed_total_s,
        agg_overhead_s_per_round=codec_overhead_s + agg_overhead_s,
        effective_mfu_pct=eff_mfu_pct,
        speedup_vs_syncddp=speedup,
    )


GEO_WAN_TOPOLOGIES: List[GeoWANSpec] = [
    GeoWANSpec("8-Region 1G Geo-WAN (20% disc)", n_regions=8, link_gbps=1.0, rtt_s=0.140, disconnect_rate=0.20),
    GeoWANSpec("8-Region 10G Geo-WAN (15% disc)", n_regions=8, link_gbps=10.0, rtt_s=0.100, disconnect_rate=0.15),
    GeoWANSpec("16-Region 1G Geo-WAN (25% disc)", n_regions=16, link_gbps=1.0, rtt_s=0.160, disconnect_rate=0.25),
    GeoWANSpec("16-Region 10G Geo-WAN (20% disc)", n_regions=16, link_gbps=10.0, rtt_s=0.110, disconnect_rate=0.20),
    GeoWANSpec("16-Region 40G Geo-WAN (10% disc)", n_regions=16, link_gbps=40.0, rtt_s=0.060, disconnect_rate=0.10),
]
