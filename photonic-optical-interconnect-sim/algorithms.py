"""Novel optical interconnect algorithms and falsified baselines.

Implements:
  1. ShadowOCS-TopoOpt (Novel Algorithm 1):
     - Demand-aware MoE affinity weighted multi-port b-matching on dynamic OCS
       ports (d_dyn = d - d_base out of 64 800G optical ports per 64-GPU pod)
       to establish 1-hop direct optical circuits with proportional multi-port
       bundling for heavy-hitter expert pairs, minimizing byte-hop load and
       eliminating hot-link congestion.
     - Multi-plane make-before-break shadow-plane optical scheduler hiding
       MEMS-OCS reconfiguration latency (1-10 ms) behind compute/active planes
       with zero stop-the-world stall whenever T_epoch >= P * T_reconf.
  2. SyncSlot-CPO + FaultGuard-OCS (Novel Algorithm 2):
     - Guard-banded global TDMA slot scheduler for fast silicon-photonic CPO
       (0.1-1 us) guaranteeing 0% packet drops vs unbuffered asynchronous switching.
     - Plane-disjoint optical fault isolation bounding single-OCS/transceiver
       blast radius to 0 disconnected pods and <= 1/P temporary bandwidth dip.
  3. Falsified Dead Ends:
     - F1: Stop-the-world MEMS-OCS reconfiguration every micro-batch.
     - F2: Static uniform 3D-Torus under Zipfian MoE expert skew.
     - F3: Unbuffered fast-OCS switching without synchronized slot scheduling.
     - F4: Unisolated single-plane optical fabric ignoring transceiver/OCS faults.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Set, Tuple

from fabric_model import (
    ClusterSpec,
    FabricTechSpec,
    TECH_ELECTRICAL_FATTREE,
    TECH_MEMS_OCS_CPO,
    build_torus_3d_edges,
    electrical_fattree_cost_and_energy,
    optical_ocs_cost_and_energy,
    torus_3d_distance,
)


@dataclass(frozen=True)
class TopologyRoutingResult:
    """Routing and congestion metrics for a traffic matrix on an optical graph."""

    avg_hops: float
    total_byte_hops_gb: float
    baseline_torus_byte_hops_gb: float
    byte_hop_reduction_pct: float
    direct_traffic_fraction: float
    max_link_load_gb: float
    link_capacity_gb_per_step: float
    congestion_factor: float  # max(1.0, max_link_load / effective_link_cap)
    num_direct_circuits: int


def demand_aware_b_matching(
    num_pods: int,
    traffic: Dict[Tuple[int, int], float],
    dims: Tuple[int, int, int],
    base_edges: Set[Tuple[int, int]],
    dynamic_ports_per_pod: int,
    port_cap_gb: float,
) -> Dict[Tuple[int, int], int]:
    """Weighted Multi-Port Maximum-Gain b-Matching for direct optical circuits.

    Stage 1 (Hop Elimination & Proportional Port Allocation):
      Greedily assign direct optical ports to the highest byte-hop gain pairs
      W_{uv} * (h_torus(u,v) - 1) (with h_torus >= 2) subject to per-pod degree
      limit `dynamic_ports_per_pod`, allocating ceil(W_{uv} / port_cap_gb)
      parallel optical ports so heavy-hitter MoE pairs fit at congestion <= 1.0.

    Stage 2 (Residual Port Bundling):
      Distribute any remaining spare dynamic ports onto the highest per-port
      utilization direct pairs until max utilization <= 1.0 or ports are full.

    Returns a mapping {(u, v): num_parallel_ports}.
    """
    if dynamic_ports_per_pod <= 0:
        return {}

    candidates: List[Tuple[float, Tuple[int, int]]] = []
    for (u, v), vol in traffic.items():
        if vol <= 0.0:
            continue
        h = torus_3d_distance(u, v, dims)
        if h >= 2:
            gain = vol * (h - 1)
            candidates.append((gain, (u, v)))
        elif (u, v) in base_edges and vol > port_cap_gb:
            # Heavy 1-hop torus neighbor also needs parallel dynamic ports to avoid bottleneck
            candidates.append((vol, (u, v)))

    candidates.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))

    deg = [0] * num_pods
    direct_ports: Dict[Tuple[int, int], int] = {}

    for _, (u, v) in candidates:
        vol = traffic[(u, v)]
        needed = max(1, int(math.ceil(vol / max(port_cap_gb, 1e-9))))
        avail = min(dynamic_ports_per_pod - deg[u], dynamic_ports_per_pod - deg[v])
        if avail <= 0:
            continue
        alloc = min(needed, avail)
        direct_ports[(u, v)] = alloc
        deg[u] += alloc
        deg[v] += alloc

    if direct_ports:
        while True:
            best_pair = None
            best_load_per_port = 0.0
            for (u, v), k_ports in direct_ports.items():
                if deg[u] < dynamic_ports_per_pod and deg[v] < dynamic_ports_per_pod:
                    lpp = traffic[(u, v)] / k_ports
                    if lpp > best_load_per_port:
                        best_load_per_port = lpp
                        best_pair = (u, v)
            if best_pair is None or best_load_per_port <= port_cap_gb:
                break
            u, v = best_pair
            direct_ports[best_pair] += 1
            deg[u] += 1
            deg[v] += 1

    return direct_ports


def evaluate_optical_routing(
    cluster: ClusterSpec,
    traffic: Dict[Tuple[int, int], float],
    use_demand_b_matching: bool,
    step_compute_time_s: float,
    active_plane_fraction: float = 1.0,
) -> TopologyRoutingResult:
    """Evaluate exact hop count, byte-hop reduction, and hot-link congestion.

    Base topology: 3D-Torus backbone using 2 ports per torus direction (12 ports/pod
    out of 64 physical 800G optical ports per 64-GPU pod), guaranteeing full
    2-edge-connected connectivity. Remaining 52 ports/pod are allocated via
    weighted multi-port b-matching when use_demand_b_matching=True.
    """
    m = cluster.num_pods
    dims, base_edge_list = build_torus_3d_edges(m)
    base_edges = set(base_edge_list)

    # 6 torus directions; allocate 2 ports/direction (12 ports) for backbone if d >= 24
    ports_per_torus_dir = 2 if cluster.optical_ports_per_pod >= 24 else 1
    d_base = min(6 * ports_per_torus_dir, cluster.optical_ports_per_pod)
    d_dyn = max(0, cluster.optical_ports_per_pod - d_base)

    single_port_cap_gb = (
        cluster.port_bw_gbytes_s * active_plane_fraction * step_compute_time_s
    )

    if use_demand_b_matching and d_dyn > 0:
        direct_ports = demand_aware_b_matching(
            m, traffic, dims, base_edges, d_dyn, single_port_cap_gb
        )
    else:
        direct_ports = {}

    total_vol = sum(traffic.values())
    if total_vol <= 0.0:
        return TopologyRoutingResult(
            avg_hops=1.0,
            total_byte_hops_gb=0.0,
            baseline_torus_byte_hops_gb=0.0,
            byte_hop_reduction_pct=0.0,
            direct_traffic_fraction=1.0,
            max_link_load_gb=0.0,
            link_capacity_gb_per_step=single_port_cap_gb,
            congestion_factor=1.0,
            num_direct_circuits=sum(direct_ports.values()),
        )

    total_byte_hops = 0.0
    baseline_torus_byte_hops = 0.0
    direct_vol = 0.0

    dx, dy, dz = dims

    def idx(x: int, y: int, z: int) -> int:
        return ((x % dx) * dy + (y % dy)) * dz + (z % dz)

    def coords(p: int) -> Tuple[int, int, int]:
        x = p // (dy * dz)
        rem = p % (dy * dz)
        return x, rem // dz, rem % dz

    torus_edge_load: Dict[Tuple[int, int], float] = {e: 0.0 for e in base_edges}
    direct_pair_load_per_port: Dict[Tuple[int, int], float] = {}

    def route_torus_xyz(u: int, v: int, vol: float) -> int:
        ux, uy, uz = coords(u)
        vx, vy, vz = coords(v)
        cx, cy, cz = ux, uy, uz
        hops = 0
        for axis_len, cur, tgt, axis in (
            (dx, cx, vx, 0),
            (dy, cy, vy, 1),
            (dz, cz, vz, 2),
        ):
            fwd = (tgt - cur) % axis_len
            bwd = (cur - tgt) % axis_len
            step = 1 if fwd <= bwd else -1
            steps = min(fwd, bwd)
            for _ in range(steps):
                a = idx(cx, cy, cz)
                if axis == 0:
                    cx = (cx + step) % dx
                elif axis == 1:
                    cy = (cy + step) % dy
                else:
                    cz = (cz + step) % dz
                b = idx(cx, cy, cz)
                e = (a, b) if a < b else (b, a)
                if e in torus_edge_load:
                    torus_edge_load[e] += vol
                hops += 1
        return hops

    for (u, v), vol in traffic.items():
        h_torus = torus_3d_distance(u, v, dims)
        baseline_torus_byte_hops += vol * h_torus

        if (u, v) in direct_ports:
            total_byte_hops += vol * 1.0
            direct_vol += vol
            direct_pair_load_per_port[(u, v)] = vol / direct_ports[(u, v)]
        elif (u, v) in base_edges:
            total_byte_hops += vol * 1.0
            direct_vol += vol
            torus_edge_load[(u, v)] += vol
        else:
            h_routed = route_torus_xyz(u, v, vol)
            total_byte_hops += vol * h_routed

    avg_hops = total_byte_hops / total_vol
    reduction_pct = (
        100.0 * (baseline_torus_byte_hops - total_byte_hops) / baseline_torus_byte_hops
        if baseline_torus_byte_hops > 0.0
        else 0.0
    )

    if use_demand_b_matching:
        torus_cap_gb = ports_per_torus_dir * single_port_cap_gb
        direct_cap_gb = single_port_cap_gb
    else:
        # Static 3D-Torus spreads all d ports evenly across the 6 torus directions
        torus_cap_gb = (
            (cluster.pod_bw_gbytes_s / 6.0)
            * active_plane_fraction
            * step_compute_time_s
        )
        direct_cap_gb = torus_cap_gb

    max_torus_ratio = (
        max(torus_edge_load.values()) / torus_cap_gb if torus_edge_load else 0.0
    )
    max_direct_ratio = (
        max(direct_pair_load_per_port.values()) / direct_cap_gb
        if direct_pair_load_per_port
        else 0.0
    )
    congestion = max(1.0, max_torus_ratio, max_direct_ratio)

    max_load = max(
        max(torus_edge_load.values()) if torus_edge_load else 0.0,
        max(direct_pair_load_per_port.values()) if direct_pair_load_per_port else 0.0,
    )

    return TopologyRoutingResult(
        avg_hops=avg_hops,
        total_byte_hops_gb=total_byte_hops,
        baseline_torus_byte_hops_gb=baseline_torus_byte_hops,
        byte_hop_reduction_pct=reduction_pct,
        direct_traffic_fraction=direct_vol / total_vol,
        max_link_load_gb=max_load,
        link_capacity_gb_per_step=torus_cap_gb,
        congestion_factor=congestion,
        num_direct_circuits=sum(direct_ports.values()),
    )


@dataclass(frozen=True)
class StepPerformanceResult:
    """Step-time, MFU, exposed stall, energy, and CapEx for a fabric strategy."""

    strategy: str
    num_gpus: int
    compute_time_ms: float
    comm_time_ms: float
    reconf_stall_ms: float
    total_step_time_ms: float
    mfu_pct: float
    avg_hops: float
    congestion_factor: float
    pj_per_bit: float
    capex_per_gpu_usd: float
    peak_fabric_power_mw: float


def evaluate_shadow_ocs_vs_baselines(
    cluster: ClusterSpec,
    traffic: Dict[Tuple[int, int], float],
    step_compute_ms: float = 10.0,
    ideal_mfu_pct: float = 55.0,
    reconf_latency_ms: float = 5.0,
    reconf_interval_steps: int = 10,
    tech_ocs: FabricTechSpec = TECH_MEMS_OCS_CPO,
) -> Dict[str, StepPerformanceResult]:
    """Compare 4 fabric strategies on identical cluster & MoE traffic matrix."""
    compute_s = step_compute_ms * 1e-3
    total_vol = sum(traffic.values())
    pod_vol_avg = (2.0 * total_vol) / cluster.num_pods if cluster.num_pods > 0 else 0.0
    ideal_comm_s = pod_vol_avg / cluster.pod_bw_gbytes_s

    # 1. Electrical Fat-Tree (full bisection)
    elec_cost = electrical_fattree_cost_and_energy(cluster, TECH_ELECTRICAL_FATTREE)
    elec_comm_ms = ideal_comm_s * 1e3
    elec_step_ms = max(step_compute_ms, elec_comm_ms)
    elec_mfu = ideal_mfu_pct * (step_compute_ms / elec_step_ms)

    res_elec = StepPerformanceResult(
        strategy="Electrical-FatTree",
        num_gpus=cluster.num_gpus,
        compute_time_ms=step_compute_ms,
        comm_time_ms=elec_comm_ms,
        reconf_stall_ms=0.0,
        total_step_time_ms=elec_step_ms,
        mfu_pct=elec_mfu,
        avg_hops=1.0,
        congestion_factor=1.0,
        pj_per_bit=elec_cost["pj_per_bit"],
        capex_per_gpu_usd=elec_cost["capex_per_gpu_usd"],
        peak_fabric_power_mw=elec_cost["peak_fabric_power_mw"],
    )

    # 2. Static Uniform 3D-Torus (F2 Dead End under Zipfian skew)
    torus_routing = evaluate_optical_routing(
        cluster, traffic, use_demand_b_matching=False, step_compute_time_s=compute_s
    )
    torus_cost = optical_ocs_cost_and_energy(
        cluster, tech_ocs, avg_hops=torus_routing.avg_hops
    )
    torus_comm_ms = max(
        ideal_comm_s * torus_routing.avg_hops * 1e3,
        step_compute_ms * torus_routing.congestion_factor
        if torus_routing.congestion_factor > 1.0
        else ideal_comm_s * torus_routing.avg_hops * 1e3,
    )
    torus_step_ms = max(step_compute_ms, torus_comm_ms)
    torus_mfu = ideal_mfu_pct * (step_compute_ms / torus_step_ms)

    res_torus = StepPerformanceResult(
        strategy="Static-3D-Torus",
        num_gpus=cluster.num_gpus,
        compute_time_ms=step_compute_ms,
        comm_time_ms=torus_comm_ms,
        reconf_stall_ms=0.0,
        total_step_time_ms=torus_step_ms,
        mfu_pct=torus_mfu,
        avg_hops=torus_routing.avg_hops,
        congestion_factor=torus_routing.congestion_factor,
        pj_per_bit=torus_cost["pj_per_bit"],
        capex_per_gpu_usd=torus_cost["capex_per_gpu_usd"],
        peak_fabric_power_mw=torus_cost["peak_fabric_power_mw"],
    )

    # 3. Stop-the-World MEMS-OCS every micro-batch (F1 Dead End)
    stw_routing = evaluate_optical_routing(
        cluster, traffic, use_demand_b_matching=True, step_compute_time_s=compute_s
    )
    stw_cost = optical_ocs_cost_and_energy(
        cluster, tech_ocs, avg_hops=stw_routing.avg_hops
    )
    stw_comm_ms = max(
        ideal_comm_s * stw_routing.avg_hops * 1e3,
        step_compute_ms * stw_routing.congestion_factor
        if stw_routing.congestion_factor > 1.0
        else ideal_comm_s * stw_routing.avg_hops * 1e3,
    )
    stw_stall_ms = reconf_latency_ms
    stw_step_ms = max(step_compute_ms, stw_comm_ms) + stw_stall_ms
    stw_mfu = ideal_mfu_pct * (step_compute_ms / stw_step_ms)

    res_stw = StepPerformanceResult(
        strategy="StopTheWorld-MEMS-K1",
        num_gpus=cluster.num_gpus,
        compute_time_ms=step_compute_ms,
        comm_time_ms=stw_comm_ms,
        reconf_stall_ms=stw_stall_ms,
        total_step_time_ms=stw_step_ms,
        mfu_pct=stw_mfu,
        avg_hops=stw_routing.avg_hops,
        congestion_factor=stw_routing.congestion_factor,
        pj_per_bit=stw_cost["pj_per_bit"],
        capex_per_gpu_usd=stw_cost["capex_per_gpu_usd"],
        peak_fabric_power_mw=stw_cost["peak_fabric_power_mw"],
    )

    # 4. Novel Algorithm 1: ShadowOCS-TopoOpt (P-plane Make-Before-Break + b-Matching)
    # Exact epoch-averaged step time:
    #   - Steady fraction (1 - P*T_reconf/T_epoch): all P planes active (frac = 1.0)
    #   - Rolling reconf fraction (P*T_reconf/T_epoch): P-1 planes active (frac = (P-1)/P)
    #   - Zero stop-the-world stall whenever T_epoch >= P * T_reconf!
    p = cluster.num_planes
    t_epoch_ms = reconf_interval_steps * step_compute_ms
    active_frac_rolling = (p - 1.0) / p
    if t_epoch_ms >= p * reconf_latency_ms:
        reconf_window_frac = (p * reconf_latency_ms) / t_epoch_ms
        shadow_stall_ms = 0.0
    else:
        reconf_window_frac = 1.0
        shadow_stall_ms = max(
            0.0, (p * reconf_latency_ms - t_epoch_ms) / reconf_interval_steps
        )

    routing_steady = evaluate_optical_routing(
        cluster,
        traffic,
        use_demand_b_matching=True,
        step_compute_time_s=compute_s,
        active_plane_fraction=1.0,
    )
    routing_rolling = evaluate_optical_routing(
        cluster,
        traffic,
        use_demand_b_matching=True,
        step_compute_time_s=compute_s,
        active_plane_fraction=active_frac_rolling,
    )
    comm_steady_ms = max(
        ideal_comm_s * routing_steady.avg_hops * 1e3,
        step_compute_ms * routing_steady.congestion_factor
        if routing_steady.congestion_factor > 1.0
        else ideal_comm_s * routing_steady.avg_hops * 1e3,
    )
    comm_rolling_ms = max(
        (ideal_comm_s / active_frac_rolling) * routing_rolling.avg_hops * 1e3,
        step_compute_ms * routing_rolling.congestion_factor
        if routing_rolling.congestion_factor > 1.0
        else (ideal_comm_s / active_frac_rolling) * routing_rolling.avg_hops * 1e3,
    )

    step_steady_ms = max(step_compute_ms, comm_steady_ms)
    step_rolling_ms = max(step_compute_ms, comm_rolling_ms)
    shadow_step_ms = (
        (1.0 - reconf_window_frac) * step_steady_ms
        + reconf_window_frac * step_rolling_ms
        + shadow_stall_ms
    )
    shadow_comm_ms = (
        (1.0 - reconf_window_frac) * comm_steady_ms
        + reconf_window_frac * comm_rolling_ms
    )
    shadow_avg_hops = (
        (1.0 - reconf_window_frac) * routing_steady.avg_hops
        + reconf_window_frac * routing_rolling.avg_hops
    )
    shadow_cong = (
        (1.0 - reconf_window_frac) * routing_steady.congestion_factor
        + reconf_window_frac * routing_rolling.congestion_factor
    )
    shadow_cost = optical_ocs_cost_and_energy(
        cluster, tech_ocs, avg_hops=shadow_avg_hops
    )
    shadow_mfu = ideal_mfu_pct * (step_compute_ms / shadow_step_ms)

    res_shadow = StepPerformanceResult(
        strategy="ShadowOCS-TopoOpt",
        num_gpus=cluster.num_gpus,
        compute_time_ms=step_compute_ms,
        comm_time_ms=shadow_comm_ms,
        reconf_stall_ms=shadow_stall_ms,
        total_step_time_ms=shadow_step_ms,
        mfu_pct=shadow_mfu,
        avg_hops=shadow_avg_hops,
        congestion_factor=shadow_cong,
        pj_per_bit=shadow_cost["pj_per_bit"],
        capex_per_gpu_usd=shadow_cost["capex_per_gpu_usd"],
        peak_fabric_power_mw=shadow_cost["peak_fabric_power_mw"],
    )

    return {
        "electrical_fattree": res_elec,
        "static_3d_torus": res_torus,
        "stop_the_world_mems_k1": res_stw,
        "shadow_ocs_topoopt": res_shadow,
    }


@dataclass(frozen=True)
class FastCpoSlotResult:
    """TDMA slot efficiency and packet-drop metrics for Fast Silicon-Photonic CPO."""

    mode: str
    slot_duration_us: float
    guard_band_us: float
    reconf_latency_us: float
    clock_skew_us: float
    packet_drop_rate: float
    retransmit_overhead_factor: float
    effective_goodput_pct: float
    tail_latency_us: float


def evaluate_syncslot_cpo(
    slot_duration_us: float = 25.0,
    reconf_latency_us: float = 0.5,
    clock_skew_us: float = 0.15,
    prop_delta_us: float = 0.20,
    packet_size_bytes: int = 4096,
    link_bw_gbps: float = 800.0,
    rdma_rto_us: float = 150.0,
) -> Dict[str, FastCpoSlotResult]:
    """Compare SyncSlot-CPO (guard-banded TDMA) vs Unbuffered Unsynchronized Fast-OCS (F3)."""
    t_guard_min = reconf_latency_us + 2.0 * clock_skew_us + prop_delta_us
    if slot_duration_us <= t_guard_min:
        raise ValueError("slot_duration_us must exceed minimum guard band")

    sync_goodput_pct = 100.0 * (slot_duration_us - t_guard_min) / slot_duration_us
    sync_tail_us = slot_duration_us + t_guard_min

    res_sync = FastCpoSlotResult(
        mode="SyncSlot-CPO",
        slot_duration_us=slot_duration_us,
        guard_band_us=t_guard_min,
        reconf_latency_us=reconf_latency_us,
        clock_skew_us=clock_skew_us,
        packet_drop_rate=0.0,
        retransmit_overhead_factor=1.0,
        effective_goodput_pct=sync_goodput_pct,
        tail_latency_us=sync_tail_us,
    )

    pkt_tx_us = (packet_size_bytes * 8.0) / (link_bw_gbps * 1e3)
    vuln_window_us = reconf_latency_us + 2.0 * clock_skew_us + pkt_tx_us
    raw_collision_prob = min(0.95, vuln_window_us / slot_duration_us)
    retransmit_factor = 1.0 + raw_collision_prob * (rdma_rto_us / slot_duration_us)
    unsync_goodput_pct = 100.0 * (1.0 - raw_collision_prob) / retransmit_factor
    unsync_tail_us = slot_duration_us + rdma_rto_us * (1.0 + raw_collision_prob)

    res_unsync = FastCpoSlotResult(
        mode="Unbuffered-Unsync-FastOCS",
        slot_duration_us=slot_duration_us,
        guard_band_us=0.0,
        reconf_latency_us=reconf_latency_us,
        clock_skew_us=clock_skew_us,
        packet_drop_rate=raw_collision_prob,
        retransmit_overhead_factor=retransmit_factor,
        effective_goodput_pct=unsync_goodput_pct,
        tail_latency_us=unsync_tail_us,
    )

    return {
        "syncslot_cpo": res_sync,
        "unbuffered_unsync_fast_ocs": res_unsync,
    }


@dataclass(frozen=True)
class FaultIsolationResult:
    """Optical transceiver & OCS fault blast radius and ETTR comparison."""

    mode: str
    num_gpus: int
    num_planes: int
    optical_faults_per_day: float
    blast_radius_disconnected_pod_frac: float
    single_fault_bw_dip_pct: float
    job_restarts_per_day: float
    ettr_pct: float


def evaluate_faultguard_ocs(
    cluster: ClusterSpec,
    tech: FabricTechSpec = TECH_MEMS_OCS_CPO,
    ocs_unit_mtbf_hours: float = 100_000.0,
    restart_penalty_minutes: float = 15.0,
    hot_reroute_seconds: float = 0.015,
) -> Dict[str, FaultIsolationResult]:
    """Compare FaultGuard-OCS (P-plane disjoint) vs Unisolated Single-Plane OCS (F4)."""
    n = cluster.num_gpus
    p = cluster.num_planes
    n_ocs = math.ceil(n / tech.switch_radix)

    lambda_opt_per_hr = (n / tech.transceiver_mtbf_hours) + (n_ocs / ocs_unit_mtbf_hours)
    faults_per_day = lambda_opt_per_hr * 24.0

    # 1. Naive Unisolated Single-Plane Optical Fabric (F4 Dead End)
    ettr_naive_exact_pct = 100.0 / (
        1.0 + lambda_opt_per_hr * (restart_penalty_minutes / 60.0)
    )

    res_naive = FaultIsolationResult(
        mode="Unisolated-SinglePlane-OCS",
        num_gpus=n,
        num_planes=1,
        optical_faults_per_day=faults_per_day,
        blast_radius_disconnected_pod_frac=1.0,
        single_fault_bw_dip_pct=100.0,
        job_restarts_per_day=faults_per_day,
        ettr_pct=ettr_naive_exact_pct,
    )

    # 2. FaultGuard-OCS (Novel Algorithm 2B: P-plane disjoint striping + 1-hop bypass)
    rebalance_min = 2.0
    bw_dip_frac = 1.0 / p
    eff_lost_hr_per_fault = (hot_reroute_seconds / 3600.0) + bw_dip_frac * (
        rebalance_min / 60.0
    )
    ettr_fg_pct = 100.0 / (1.0 + lambda_opt_per_hr * eff_lost_hr_per_fault)

    res_fg = FaultIsolationResult(
        mode="FaultGuard-OCS",
        num_gpus=n,
        num_planes=p,
        optical_faults_per_day=faults_per_day,
        blast_radius_disconnected_pod_frac=0.0,
        single_fault_bw_dip_pct=100.0 * bw_dip_frac,
        job_restarts_per_day=0.0,
        ettr_pct=ettr_fg_pct,
    )

    return {
        "unisolated_single_plane": res_naive,
        "faultguard_ocs": res_fg,
    }
