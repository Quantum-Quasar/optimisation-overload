"""
loop2_heterogeneous_sim.py — Heterogeneous WAN Island Wall-Clock & Overlap Simulator.

Extends Loop 1's homogeneous alpha-beta simulator to realistic geo-distributed topologies:
  - Asymmetric island link bandwidths (e.g., [1 Gbps, 10 Gbps, 10 Gbps, 100 Gbps])
  - Asymmetric hop RTT latencies and heavy-tailed packet jitter
  - Heterogeneous island compute speeds (straggler islands at 0.5x-0.75x speed)
  - Staggered G-group layer-wise Streaming DiLoCo (100% WAN hiding condition)
  - Adaptive per-link compression (allocating tighter INT2/WHT to slow 1G islands
    while fast 100G islands send INT4/BF16, preventing bottleneck-link starvation)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from analytical_model import CLUSTER_SCALES, ClusterScale


@dataclass(frozen=True)
class HeterogeneousIsland:
    name: str
    bandwidth_gbps: float        # Egress/ingress WAN link bandwidth (Gbps)
    latency_s: float             # One-way WAN latency alpha_m (seconds)
    compute_speed_mult: float    # Relative sustained compute speed (1.0 = nominal, 0.6 = straggler)
    packet_jitter_sigma: float   # Heavy-tail network jitter sigma
    comp_jitter_sigma: float     # Local compute jitter sigma

    @property
    def bandwidth_bytes_per_s(self) -> float:
        return self.bandwidth_gbps * 1e9 / 8.0


HETEROGENEOUS_TOPOLOGIES: Dict[str, List[HeterogeneousIsland]] = {
    # Mixed 1G / 10G / 10G / 100G WAN islands with 1 slow straggler (0.65x compute on 1G link)
    "het_wan_1g_10g_100g": [
        HeterogeneousIsland("Island-A (1G WAN, straggler)", 1.0, 65e-3, 0.65, 0.35, 0.06),
        HeterogeneousIsland("Island-B (10G WAN, nominal)", 10.0, 40e-3, 1.00, 0.22, 0.04),
        HeterogeneousIsland("Island-C (10G WAN, nominal)", 10.0, 35e-3, 1.00, 0.20, 0.04),
        HeterogeneousIsland("Island-D (100G Metro, fast)", 100.0, 5e-3, 1.00, 0.08, 0.02),
    ],
    # Asymmetric 2G / 10G / 10G / 10G WAN with homogeneous compute (pure bandwidth asymmetry)
    "het_wan_2g_10g_symcomp": [
        HeterogeneousIsland("Island-A (2G WAN)", 2.0, 55e-3, 1.00, 0.30, 0.04),
        HeterogeneousIsland("Island-B (10G WAN)", 10.0, 40e-3, 1.00, 0.22, 0.04),
        HeterogeneousIsland("Island-C (10G WAN)", 10.0, 40e-3, 1.00, 0.22, 0.04),
        HeterogeneousIsland("Island-D (10G WAN)", 10.0, 35e-3, 1.00, 0.20, 0.04),
    ],
}


def heterogeneous_allreduce_time_s(
    payload_bytes: float,
    islands: Sequence[HeterogeneousIsland],
    per_island_compression: Sequence[float] | None = None,
    topology: str = "ring",  # "ring" (bottlenecked by min B_m) or "star_ps" (per-island link)
) -> float:
    """
    Exact alpha-beta AllReduce time across heterogeneous WAN islands:
      - Ring AllReduce: bottlenecked by the slowest link min_m (B_m * c_m) for the
        2*(M-1)/M * payload transfer, plus sum of ring hop latencies 2*sum(alpha_m)*(M-1)/M.
      - Star/Parameter-Server (hub at fastest island): each leaf sends+receives
        2 * payload / (c_m * B_m) + 2 * alpha_m in parallel; total time is max over leaves!
        With per-island adaptive compression c_m, slow 1G islands use higher compression
        (e.g. WHT-INT2 = 7.4x vs BF16) to match fast islands!
    """
    M = len(islands)
    if M <= 1:
        return 0.0
    comps = [1.0] * M if per_island_compression is None else [float(c) for c in per_island_compression]

    if topology == "ring":
        # Ring bandwidth is bottlenecked by minimum effective link rate across all M links
        eff_bw = min(islands[m].bandwidth_bytes_per_s * comps[m] for m in range(M))
        mean_lat = sum(isl.latency_s for isl in islands) / float(M)
        lat_term = 2.0 * (M - 1) * mean_lat
        bw_term = 2.0 * ((M - 1.0) / float(M)) * payload_bytes / eff_bw
        return lat_term + bw_term

    if topology == "star_ps":
        # Hub is the fastest-bandwidth island; other M-1 islands push+pull in parallel
        hub_idx = max(range(M), key=lambda i: islands[i].bandwidth_gbps)
        hub_bw = islands[hub_idx].bandwidth_bytes_per_s
        # Hub aggregate egress/ingress contention across M-1 leaves
        leaf_bytes = [payload_bytes / comps[m] for m in range(M) if m != hub_idx]
        hub_time = 2.0 * sum(leaf_bytes) / hub_bw
        leaf_times = [
            2.0 * islands[m].latency_s + 2.0 * (payload_bytes / comps[m]) / islands[m].bandwidth_bytes_per_s
            for m in range(M)
            if m != hub_idx
        ]
        return max(hub_time, max(leaf_times))

    raise ValueError(f"Unknown topology: {topology}")


def staggered_overlap_hiding_ratio(
    cluster: ClusterScale,
    islands: Sequence[HeterogeneousIsland],
    H: int,
    n_groups: int,
    tau_steps: int,
    per_island_compression: Sequence[float] | None = None,
    topology: str = "ring",
) -> Tuple[float, float, float]:
    """
    Theorem 2 check: For G-group staggered Streaming DiLoCo with pipeline window
    `tau_steps`, each group carries `N / G` parameters.
    100% WAN hiding holds iff:
        t_comm(N/G) <= tau_steps * t_comp_step_fastest_island

    Returns (group_comm_s, overlap_window_s, hidden_fraction in [0, 1]).
    """
    group_payload = (cluster.n_params * cluster.bytes_per_param) / float(max(1, n_groups))
    t_comm_g = heterogeneous_allreduce_time_s(
        payload_bytes=group_payload,
        islands=islands,
        per_island_compression=per_island_compression,
        topology=topology,
    )
    fastest_speed = max(isl.compute_speed_mult for isl in islands)
    t_comp_fast = cluster.step_compute_time_s / fastest_speed
    overlap_window = float(tau_steps) * t_comp_fast
    hidden_frac = min(1.0, overlap_window / max(1e-12, t_comm_g))
    return t_comm_g, overlap_window, hidden_frac


@dataclass
class HetWallClockResult:
    method: str
    topology_name: str
    total_wall_s: float
    compute_s: float
    exposed_comm_s: float
    straggler_wait_s: float
    codec_overhead_s: float
    comm_hidden_pct: float
    mfu_effective_ratio: float
    speedup_vs_ddp: float = 1.0


def simulate_heterogeneous_wan(
    method_name: str,
    steps: int,
    H: int,
    n_groups: int,
    tau_steps: int,
    islands: Sequence[HeterogeneousIsland],
    cluster: ClusterScale,
    per_island_compression: Sequence[float] | None = None,
    comm_topology: str = "ring",
    allow_async_straggler_weighting: bool = False,
    overlap_mode: str = "barrier",  # "barrier", "ddp_bwd", "staggered_stream"
    codec_overhead_frac: float = 0.0,
    n_mc_rounds: int = 200,
    seed: int = 42,
    topology_name: str = "het_wan",
) -> HetWallClockResult:
    """
    Deterministic Monte Carlo heterogeneous WAN wall-clock simulator.

    Models:
      1. Heterogeneous island compute speeds:
         - Barrier sync (`allow_async_straggler_weighting=False`): every island must
           finish all H steps, so round compute time is bottlenecked by the slowest
           island `max_m (H * t_comp / speed_m * jitter_m)`.
         - Time-bounded / straggler-weighted sync (`allow_async_straggler_weighting=True`):
           sync triggers on a fixed wall-clock cadence (nominal H * t_comp); slow islands
           contribute H_m = floor(speed_m * H) steps weighted by optimal inverse-variance
           weights w_m*, eliminating deterministic straggler barrier wait!
      2. Staggered G-group streaming overlap (`overlap_mode="staggered_stream"`):
         - Each of G groups transfers N/G params over WAN concurrently with `tau_steps`
           of inner compute; exposed comm per group is max(0, t_comm_g - tau_steps * t_step).
    """
    rng = np.random.default_rng(seed)
    M = len(islands)
    t_comp_nom = cluster.step_compute_time_s
    n_rounds = max(1, steps // H)
    rem_steps = steps - n_rounds * H

    # Per-round compute time across islands
    round_comp_nom = float(H) * t_comp_nom
    comp_draws = np.empty((n_mc_rounds, M), dtype=np.float64)
    for m, isl in enumerate(islands):
        eff_sig = isl.comp_jitter_sigma / math.sqrt(float(H))
        jitter = np.exp(-0.5 * eff_sig**2 + eff_sig * rng.standard_normal(n_mc_rounds))
        comp_draws[:, m] = (round_comp_nom / isl.compute_speed_mult) * jitter

    if allow_async_straggler_weighting:
        # Time-bounded round: fast/nominal islands finish H steps, slow island submits H_m steps
        nominal_idx = [m for m, isl in enumerate(islands) if isl.compute_speed_mult >= 0.99]
        if nominal_idx:
            mean_round_comp = float(np.mean(np.max(comp_draws[:, nominal_idx], axis=1)))
        else:
            mean_round_comp = float(np.mean(np.median(comp_draws, axis=1)))
    else:
        # Hard barrier waits for slowest straggler island every sync round
        mean_round_comp = float(np.mean(np.max(comp_draws, axis=1)))

    round_straggler_s = max(0.0, mean_round_comp - round_comp_nom)
    round_codec_s = round_comp_nom * codec_overhead_frac

    # Communication time per group (or whole model if n_groups == 1)
    G = max(1, n_groups)
    group_payload = (cluster.n_params * cluster.bytes_per_param) / float(G)
    base_group_comm = heterogeneous_allreduce_time_s(
        payload_bytes=group_payload,
        islands=islands,
        per_island_compression=per_island_compression,
        topology=comm_topology,
    )
    # Worst-case packet jitter dominated by highest-jitter island
    max_net_sig = max(isl.packet_jitter_sigma for isl in islands)
    comm_draws = np.exp(-0.5 * max_net_sig**2 + max_net_sig * rng.standard_normal((n_mc_rounds, G)))
    group_comm_samples = base_group_comm * comm_draws  # (n_mc, G)

    if overlap_mode == "barrier":
        exposed_per_round = float(np.mean(np.sum(group_comm_samples, axis=1)))
        raw_comm_per_round = exposed_per_round
    elif overlap_mode == "ddp_bwd":
        ov_win = 0.65 * round_comp_nom
        raw_comm_per_round = float(np.mean(np.sum(group_comm_samples, axis=1)))
        exposed_per_round = float(np.mean(np.maximum(0.0, np.sum(group_comm_samples, axis=1) - ov_win)))
    elif overlap_mode == "staggered_stream":
        # Each group g overlaps with tau_steps of inner compute
        ov_win_g = float(tau_steps) * t_comp_nom
        raw_comm_per_round = float(np.mean(np.sum(group_comm_samples, axis=1)))
        exposed_per_round = float(np.mean(np.sum(np.maximum(0.0, group_comm_samples - ov_win_g), axis=1)))
    else:
        raise ValueError(f"Unknown overlap_mode: {overlap_mode}")

    total_comp_s = float(steps) * t_comp_nom
    total_straggler_s = float(n_rounds) * round_straggler_s + float(rem_steps) * (round_straggler_s / float(H))
    total_codec_s = total_comp_s * codec_overhead_frac
    total_exposed_comm_s = float(n_rounds) * exposed_per_round
    total_raw_comm_s = float(n_rounds) * raw_comm_per_round
    total_wall_s = total_comp_s + total_straggler_s + total_codec_s + total_exposed_comm_s

    hidden_pct = 100.0 * (1.0 - total_exposed_comm_s / max(1e-12, total_raw_comm_s)) if total_raw_comm_s > 0 else 100.0

    return HetWallClockResult(
        method=method_name,
        topology_name=topology_name,
        total_wall_s=total_wall_s,
        compute_s=total_comp_s,
        exposed_comm_s=total_exposed_comm_s,
        straggler_wait_s=total_straggler_s,
        codec_overhead_s=total_codec_s,
        comm_hidden_pct=max(0.0, min(100.0, hidden_pct)),
        mfu_effective_ratio=total_comp_s / max(1e-12, total_wall_s),
    )
