"""Physical and architectural models for 2027+ photonic/optical interconnects.

Models 1K-64K GPU clusters comparing:
  1. 2-Tier / 3-Tier Electrical Fat-Tree (51.2T electrical switches + pluggable OSFP)
  2. MEMS-OCS Direct Optical Fabric with Co-Packaged Optics (CPO)
  3. Fast Silicon-Photonic CPO-OCS (sub-microsecond switching)

All quantities use deterministic FP64 analytical formulas grounded in
switch-radix Clos equations, transceiver/SerDes pJ/bit energy budgets,
and 3D-Torus / demand-aware graph hop-count physics.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class FabricTechSpec:
    """Hardware parameters for an interconnect technology."""

    name: str
    switch_radix: int
    reconf_latency_s: float  # Optical circuit reconfiguration time (seconds)
    e_transceiver_pj_per_bit: float  # End-to-end optical/copper link energy
    e_switch_pj_per_bit: float  # Per-switch traversal energy
    e_dac_pj_per_bit: float  # NIC-to-ToR copper DAC energy (if applicable)
    switch_port_cost_usd: float  # Cost per 800G switch port
    transceiver_cost_usd: float  # Cost per 800G optical transceiver end
    dac_cost_usd: float  # Cost per 800G copper DAC cable
    transceiver_mtbf_hours: float  # Per-link optical transceiver/flap MTBF


@dataclass(frozen=True)
class ClusterSpec:
    """Cluster scale and GPU compute/communication parameters."""

    num_gpus: int
    gpus_per_pod: int = 64  # Scale-up NVLink domain size
    gpu_bw_gbps: float = 800.0  # Scale-out full-duplex per GPU (800 Gbps = 100 GB/s)
    gpu_peak_tflops: float = 2250.0  # B200/Rubin-class FP8/BF16 effective TFLOP/s
    optical_ports_per_pod: int = 64  # Logical optical ports/planes per 64-GPU pod
    num_planes: int = 4  # Independent OCS planes (d / P ports per plane)
    gpu_mtbf_hours: float = 50_000.0

    @property
    def num_pods(self) -> int:
        assert self.num_gpus % self.gpus_per_pod == 0
        return self.num_gpus // self.gpus_per_pod

    @property
    def pod_bw_gbytes_s(self) -> float:
        # 800 Gbps = 100 GB/s per GPU -> 6400 GB/s per 64-GPU pod
        return (self.gpu_bw_gbps / 8.0) * self.gpus_per_pod

    @property
    def port_bw_gbytes_s(self) -> float:
        return self.pod_bw_gbytes_s / self.optical_ports_per_pod


# Reference 2027+ interconnect technology presets
TECH_ELECTRICAL_FATTREE = FabricTechSpec(
    name="Electrical-FatTree-800G",
    switch_radix=64,  # 51.2 Tbps switch ASIC (64 x 800G)
    reconf_latency_s=0.0,
    e_transceiver_pj_per_bit=15.0,  # Pluggable DSP OSFP 800G link (both ends)
    e_switch_pj_per_bit=8.0,  # Packet switch ASIC + SerDes per hop
    e_dac_pj_per_bit=4.0,  # NIC-to-Leaf copper DAC
    switch_port_cost_usd=350.0,
    transceiver_cost_usd=650.0,
    dac_cost_usd=120.0,
    transceiver_mtbf_hours=80_000.0,
)

TECH_MEMS_OCS_CPO = FabricTechSpec(
    name="MEMS-OCS-CPO-800G",
    switch_radix=256,  # 256-port 3D MEMS optical circuit switch
    reconf_latency_s=5.0e-3,  # 5 ms nominal MEMS mirror settling (1-10 ms range)
    e_transceiver_pj_per_bit=5.0,  # Silicon-photonic CPO link (both ends)
    e_switch_pj_per_bit=0.2,  # Passive MEMS mirror hold/control (zero O-E-O)
    e_dac_pj_per_bit=0.0,
    switch_port_cost_usd=150.0,  # Passive MEMS-OCS port cost
    transceiver_cost_usd=280.0,  # Co-packaged silicon photonics engine per 800G
    dac_cost_usd=0.0,
    transceiver_mtbf_hours=80_000.0,  # Hyperscale optical link/laser MTBF
)

TECH_FAST_CPO_OCS = FabricTechSpec(
    name="Fast-CPO-OCS-800G",
    switch_radix=64,  # 64-port MZI/SOA fast photonic switch
    reconf_latency_s=0.5e-6,  # 0.5 us fast photonic switching (0.1-1.0 us range)
    e_transceiver_pj_per_bit=5.0,  # CPO link (both ends)
    e_switch_pj_per_bit=1.5,  # Active photonic tuning / SOA gain
    e_dac_pj_per_bit=0.0,
    switch_port_cost_usd=220.0,
    transceiver_cost_usd=280.0,
    dac_cost_usd=0.0,
    transceiver_mtbf_hours=80_000.0,
)


def fattree_tiers(num_gpus: int, radix: int = 64) -> int:
    """Minimum Clos tiers required for full-bisection connectivity."""
    max_2tier = (radix * radix) // 2  # 2048 for k=64
    max_3tier = (radix * radix * radix) // 4  # 65536 for k=64
    if num_gpus <= max_2tier:
        return 2
    if num_gpus <= max_3tier:
        return 3
    raise ValueError(f"num_gpus={num_gpus} exceeds 3-tier Clos capacity {max_3tier}")


def electrical_fattree_cost_and_energy(
    cluster: ClusterSpec, tech: FabricTechSpec = TECH_ELECTRICAL_FATTREE
) -> Dict[str, float]:
    """Exact Clos switch count, transceiver count, CapEx, and pJ/bit energy."""
    n = cluster.num_gpus
    k = tech.switch_radix
    tiers = fattree_tiers(n, k)

    if tiers == 2:
        # Leaf (2N/k) + Spine (N/k) = 3N/k switches, 3N switch ports
        # Path: GPU -DAC- Leaf -Opt- Spine -Opt- Leaf -DAC- GPU
        switch_ports_per_gpu = 3.0
        opt_transceivers_per_gpu = 2.0
        dac_cables_per_gpu = 1.0
        path_sw_hops = 3
        path_opt_links = 2
        path_dac_links = 2
    else:
        # 3-tier Clos: Leaf (2N/k) + Spine (2N/k) + Core (N/k) = 5N/k switches
        # Total links: N DACs (GPU-Leaf), 4N optical transceivers (Leaf-Spine + Spine-Core)
        # Cross-pod path: 5 switch hops, 4 optical links, 2 DAC links.
        switch_ports_per_gpu = 5.0
        opt_transceivers_per_gpu = 4.0
        dac_cables_per_gpu = 1.0
        path_sw_hops = 5
        path_opt_links = 4
        path_dac_links = 2

    total_switches = (switch_ports_per_gpu * n) / k
    capex_per_gpu = (
        switch_ports_per_gpu * tech.switch_port_cost_usd
        + opt_transceivers_per_gpu * tech.transceiver_cost_usd
        + dac_cables_per_gpu * tech.dac_cost_usd
    )
    pj_per_bit = (
        path_sw_hops * tech.e_switch_pj_per_bit
        + path_opt_links * tech.e_transceiver_pj_per_bit
        + path_dac_links * tech.e_dac_pj_per_bit
    )
    # Peak fabric power at 100% link utilization (800 Gbps/GPU = 8e11 bits/s)
    peak_fabric_power_mw = (pj_per_bit * (cluster.gpu_bw_gbps * 1e9) * 1e-12 * n) / 1e6

    return {
        "tiers": float(tiers),
        "total_switches": total_switches,
        "switch_ports_per_gpu": switch_ports_per_gpu,
        "transceivers_per_gpu": opt_transceivers_per_gpu,
        "capex_per_gpu_usd": capex_per_gpu,
        "total_capex_musd": (capex_per_gpu * n) / 1e6,
        "pj_per_bit": pj_per_bit,
        "peak_fabric_power_mw": peak_fabric_power_mw,
    }


def optical_ocs_cost_and_energy(
    cluster: ClusterSpec,
    tech: FabricTechSpec,
    avg_hops: float = 1.0,
    e_pod_forward_pj_per_bit: float = 4.0,
) -> Dict[str, float]:
    """Direct OCS + CPO switch count, CapEx, and hop-weighted pJ/bit energy."""
    n = cluster.num_gpus
    k = tech.switch_radix
    switch_ports_per_gpu = 1.0
    cpo_engines_per_gpu = 1.0
    total_ocs_switches = math.ceil((switch_ports_per_gpu * n) / k)

    capex_per_gpu = (
        switch_ports_per_gpu * tech.switch_port_cost_usd
        + cpo_engines_per_gpu * tech.transceiver_cost_usd
    )
    pj_per_bit = (
        avg_hops * (tech.e_transceiver_pj_per_bit + tech.e_switch_pj_per_bit)
        + max(0.0, avg_hops - 1.0) * e_pod_forward_pj_per_bit
    )
    peak_fabric_power_mw = (pj_per_bit * (cluster.gpu_bw_gbps * 1e9) * 1e-12 * n) / 1e6

    return {
        "tiers": 1.0,
        "total_switches": float(total_ocs_switches),
        "switch_ports_per_gpu": switch_ports_per_gpu,
        "transceivers_per_gpu": cpo_engines_per_gpu,
        "capex_per_gpu_usd": capex_per_gpu,
        "total_capex_musd": (capex_per_gpu * n) / 1e6,
        "pj_per_bit": pj_per_bit,
        "peak_fabric_power_mw": peak_fabric_power_mw,
    }


def torus_3d_dims(num_pods: int) -> Tuple[int, int, int]:
    """Factor num_pods into the most balanced (dx, dy, dz) 3D-Torus dimensions."""
    best = (num_pods, 1, 1)
    best_sum = num_pods + 2
    cube_root = int(round(num_pods ** (1.0 / 3.0))) + 2
    for x in range(1, min(num_pods, cube_root * 2) + 1):
        if num_pods % x != 0:
            continue
        rem = num_pods // x
        sq = int(math.isqrt(rem))
        for y in range(x, sq + 1):
            if rem % y == 0:
                z = rem // y
                s = x + y + z
                if s < best_sum:
                    best_sum = s
                    best = (x, y, z)
    return best


def torus_3d_coords(pod_id: int, dims: Tuple[int, int, int]) -> Tuple[int, int, int]:
    dx, dy, dz = dims
    x = pod_id // (dy * dz)
    rem = pod_id % (dy * dz)
    y = rem // dz
    z = rem % dz
    return (x, y, z)


def torus_3d_distance(u: int, v: int, dims: Tuple[int, int, int]) -> int:
    """Exact wrap-around Manhattan hop distance on a 3D-Torus."""
    if u == v:
        return 0
    ux, uy, uz = torus_3d_coords(u, dims)
    vx, vy, vz = torus_3d_coords(v, dims)
    dx, dy, dz = dims
    dist_x = min(abs(ux - vx), dx - abs(ux - vx))
    dist_y = min(abs(uy - vy), dy - abs(uy - vy))
    dist_z = min(abs(uz - vz), dz - abs(uz - vz))
    return dist_x + dist_y + dist_z


def build_torus_3d_edges(num_pods: int) -> Tuple[Tuple[int, int, int], List[Tuple[int, int]]]:
    """Return 3D-Torus dimensions and undirected edge list."""
    dims = torus_3d_dims(num_pods)
    dx, dy, dz = dims
    edges = set()

    def idx(x: int, y: int, z: int) -> int:
        return ((x % dx) * dy + (y % dy)) * dz + (z % dz)

    for x in range(dx):
        for y in range(dy):
            for z in range(dz):
                u = idx(x, y, z)
                neighbors = [
                    idx(x + 1, y, z),
                    idx(x, y + 1, z),
                    idx(x, y, z + 1),
                ]
                for v in neighbors:
                    if u != v:
                        edges.add((min(u, v), max(u, v)))
    return dims, sorted(edges)


def generate_zipfian_moe_traffic(
    num_pods: int,
    alpha: float,
    pod_volume_gb: float = 24.0,
    partners_per_pod: int = 8,
    seed: int = 42,
) -> Dict[Tuple[int, int], float]:
    """Generate a physically feasible, doubly-bounded Zipfian MoE traffic matrix.

    Each pod exchanges up to `pod_volume_gb` per step across `partners_per_pod`
    expert-affinity partner pods (symmetric matching rings/permutations at
    arbitrary 3D-Torus distances), with traffic weights following Zipf(alpha):
      w_r = 1 / r^alpha for r = 1..partners_per_pod.

    Because every partner layer is a symmetric involution/permutation (every pod
    has degree <= 1 per layer), every pod's total egress is strictly bounded by
    `pod_volume_gb` (physically realizable on a 64-GPU pod's NIC bandwidth),
    while heavy-hitter MoE pairs sit at arbitrary multi-hop 3D-Torus distances.
    """
    if num_pods < 2:
        return {}

    state = (seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)

    def next_u32() -> int:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return (state >> 32) & 0xFFFFFFFF

    k_layers = min(partners_per_pod, num_pods - 1)
    # Zipfian weights across the k_layers partner tiers
    if alpha <= 0.0:
        layer_weights = [1.0] * k_layers
    else:
        layer_weights = [1.0 / ((r + 1) ** alpha) for r in range(k_layers)]
    w_sum = sum(layer_weights)
    layer_vols = [pod_volume_gb * (w / w_sum) for w in layer_weights]

    # Build k_layers edge-disjoint perfect matchings (symmetric pod pairings)
    # using deterministic random permutations so hot expert pairs span non-local
    # 3D-Torus distances while every pod has exact total egress == pod_volume_gb.
    traffic: Dict[Tuple[int, int], float] = {}
    used_pairs = set()

    for layer_idx in range(k_layers):
        vol = layer_vols[layer_idx]
        perm = list(range(num_pods))
        for i in range(num_pods - 1, 0, -1):
            j = next_u32() % (i + 1)
            perm[i], perm[j] = perm[j], perm[i]

        for i in range(0, num_pods - 1, 2):
            u, v = perm[i], perm[i + 1]
            key = (u, v) if u < v else (v, u)
            if key in used_pairs:
                # Accumulate if collision on small M
                traffic[key] = traffic.get(key, 0.0) + vol
            else:
                used_pairs.add(key)
                traffic[key] = vol

    return traffic
