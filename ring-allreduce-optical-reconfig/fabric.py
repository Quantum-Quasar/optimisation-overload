"""Physical 100K-GPU hybrid NVLink/Clos + MEMS OCS cluster fabric model.

Models a 102,400-GPU cluster (1,600 NVLink pods x 64 GPUs/pod, logical 40x40 pod grid)
combining:
  - Intra-pod NVLink fabric (900 GB/s unidirectional per GPU, 0.5 us hop latency)
  - Inter-pod electrical Clos fabric (50 GB/s NIC, 2:1 oversubscription, 1.25x ECMP
    congestion factor -> 20 GB/s effective bandwidth, 6.0 us multi-hop latency,
    supporting Double-Binary-Tree AllReduce for small latency-bound collectives and
    2D Torus Ring for large bandwidth-bound collectives)
  - Inter-pod Optical Circuit Switch (OCS) fabric (48 GB/s direct circuit bandwidth,
    2.0 us optical path latency, MEMS mirror reconfiguration latency 50 us..10 ms,
    optical port radix R = 320 by default).
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ClusterFabric:
    """Hardware parameters for a 100K-GPU hybrid NVLink / Clos / OCS cluster."""

    gpus_per_pod: int = 64
    pod_grid_x: int = 40
    pod_grid_y: int = 40

    # Intra-pod NVLink parameters (per GPU unidirectional)
    nvlink_bw_gbps: float = 900.0
    nvlink_alpha_us: float = 0.5

    # Inter-pod NIC & electrical Clos parameters (per GPU)
    nic_bw_gbps: float = 50.0  # 400 Gb/s NIC
    clos_oversubscription: float = 2.0
    clos_ecmp_penalty: float = 1.25
    clos_alpha_us: float = 6.0  # 5-hop leaf-spine-core-spine-leaf

    # Inter-pod Optical Circuit Switch (OCS) parameters
    ocs_line_efficiency: float = 0.96
    ocs_alpha_us: float = 2.0  # Direct 1-hop optical circuit
    ocs_reconfig_us: float = 2000.0  # Nominal 2 ms MEMS mirror reconfig (sweep: 50 us..10 ms)
    ocs_radix: int = 320  # Optical switch port radix R (e.g., 320x320 MEMS OCS)
    ocs_oeo_hop_overhead_us: float = 3.5  # Per extra O-E-O hop latency if radix exceeded

    @property
    def num_pods(self) -> int:
        return self.pod_grid_x * self.pod_grid_y

    @property
    def total_gpus(self) -> int:
        return self.gpus_per_pod * self.num_pods

    @property
    def clos_eff_bw_gbps(self) -> float:
        """Effective per-GPU inter-pod Clos bandwidth (GB/s) under oversub + ECMP."""
        return self.nic_bw_gbps / (self.clos_oversubscription * self.clos_ecmp_penalty)

    @property
    def ocs_eff_bw_gbps(self) -> float:
        """Effective per-GPU 1-hop direct OCS circuit bandwidth (GB/s)."""
        return self.nic_bw_gbps * self.ocs_line_efficiency

    def ocs_multihop_bw_gbps(self, hops: int) -> float:
        """Effective OCS bandwidth under h-hop O-E-O relaying (B_ocs / h)."""
        if hops < 1:
            raise ValueError("hops must be >= 1")
        return self.ocs_eff_bw_gbps / float(hops)

    def hop_inversion_threshold(self) -> int:
        """Smallest integer O-E-O hop count h where B_ocs / h <= B_clos."""
        return int(math.ceil(self.ocs_eff_bw_gbps / self.clos_eff_bw_gbps))

    def min_hops_for_radix(self, active_peers: int, radix: int | None = None) -> int:
        """Minimum O-E-O hop count required to connect `active_peers` with radix R."""
        r = self.ocs_radix if radix is None else radix
        if r < 2:
            raise ValueError("OCS radix must be >= 2")
        if active_peers <= 1 or active_peers <= r:
            return 1
        return int(math.ceil(math.log(active_peers) / math.log(r)))

    @staticmethod
    def ring_volume_factor(num_ranks: int) -> float:
        """Exact Ring-AllReduce per-rank volume factor 2 * (P - 1) / P."""
        if num_ranks < 1:
            raise ValueError("num_ranks must be >= 1")
        return 2.0 * (num_ranks - 1) / float(num_ranks)

    @staticmethod
    def transfer_time_us(volume_mb: float, bw_gbps: float) -> float:
        """Convert volume in MB (10^6 B) and bandwidth in GB/s (10^9 B/s) to us."""
        if bw_gbps <= 0.0:
            raise ValueError("bw_gbps must be > 0")
        return (1000.0 * volume_mb) / bw_gbps

    def inter_pod_ring_steps_2d(self) -> int:
        """Total latency steps for 2D inter-pod torus/grid AllReduce: 2*(X-1) + 2*(Y-1)."""
        return 2 * (self.pod_grid_x - 1) + 2 * (self.pod_grid_y - 1)

    def inter_pod_tree_steps(self) -> int:
        """Latency steps for pipelined Double-Binary-Tree AllReduce: 2 * ceil(log2(K))."""
        return 2 * int(math.ceil(math.log2(max(2, self.num_pods))))

    def breakeven_message_mb(
        self,
        epoch_collectives: int = 1,
        num_peers: int | None = None,
        collective_type: str = "allreduce",
        reconfig_us: float | None = None,
        ocs_hops: int = 1,
        use_clos_tree_baseline: bool = True,
    ) -> float:
        """Exact closed-form amortizing message-size threshold M* (in MB).

        Computes the smallest per-GPU message size M* (MB) where epoch-batched 1-hop
        OCS 2D-Torus breaks even with SOTA electrical Clos (Double-Binary-Tree for
        small latency-bound collectives):

            T_reconfig / E + A_ocs + V_factor * (1000 * M / B_ocs_eff)
                = A_clos + V_factor * (1000 * M / B_clos)

        Returns `math.inf` if `B_ocs_eff <= B_clos` (e.g., O-E-O hop inversion).
        """
        if epoch_collectives < 1:
            raise ValueError("epoch_collectives must be >= 1")
        t_rec = self.ocs_reconfig_us if reconfig_us is None else reconfig_us
        b_clos = self.clos_eff_bw_gbps
        b_ocs = self.ocs_multihop_bw_gbps(ocs_hops)
        if b_ocs <= b_clos:
            return math.inf

        p = self.num_pods if num_peers is None else num_peers
        if collective_type == "allreduce":
            v_factor = self.ring_volume_factor(p)
            ocs_steps = self.inter_pod_ring_steps_2d()
            clos_steps = self.inter_pod_tree_steps() if use_clos_tree_baseline else ocs_steps
        elif collective_type == "alltoall":
            v_factor = (p - 1) / float(p)
            ocs_steps = 1
            clos_steps = 1
        else:
            raise ValueError(f"Unknown collective_type: {collective_type}")

        alpha_clos_total = clos_steps * self.clos_alpha_us
        alpha_ocs_total = ocs_steps * (
            self.ocs_alpha_us + (ocs_hops - 1) * self.ocs_oeo_hop_overhead_us
        )
        net_overhead_us = (t_rec / float(epoch_collectives)) + (
            alpha_ocs_total - alpha_clos_total
        )
        if net_overhead_us <= 0.0:
            return 0.0

        bw_gain_us_per_mb = v_factor * 1000.0 * ((1.0 / b_clos) - (1.0 / b_ocs))
        return net_overhead_us / bw_gain_us_per_mb

    def with_overrides(self, **kwargs) -> "ClusterFabric":
        """Return a new ClusterFabric with selected fields overridden."""
        params = {
            "gpus_per_pod": self.gpus_per_pod,
            "pod_grid_x": self.pod_grid_x,
            "pod_grid_y": self.pod_grid_y,
            "nvlink_bw_gbps": self.nvlink_bw_gbps,
            "nvlink_alpha_us": self.nvlink_alpha_us,
            "nic_bw_gbps": self.nic_bw_gbps,
            "clos_oversubscription": self.clos_oversubscription,
            "clos_ecmp_penalty": self.clos_ecmp_penalty,
            "clos_alpha_us": self.clos_alpha_us,
            "ocs_line_efficiency": self.ocs_line_efficiency,
            "ocs_alpha_us": self.ocs_alpha_us,
            "ocs_reconfig_us": self.ocs_reconfig_us,
            "ocs_radix": self.ocs_radix,
            "ocs_oeo_hop_overhead_us": self.ocs_oeo_hop_overhead_us,
        }
        params.update(kwargs)
        return ClusterFabric(**params)


def default_100k_cluster() -> ClusterFabric:
    """Return the canonical 102,400-GPU hybrid NVLink/Clos + MEMS OCS cluster."""
    return ClusterFabric()
