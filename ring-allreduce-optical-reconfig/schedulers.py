"""Topology-aware collective schedulers for 100K-GPU hybrid NVLink/Clos + OCS clusters.

Implements all 4 compared strategies plus exact numerical Ring-AllReduce verification:
  1. StaticClosRingScheduler        : Static Clos Ring-AllReduce (pod-level 1D ring & flat 100K ring)
  2. NaivePerStepOCSScheduler       : Naive per-step OCS reconfiguration (E=1 MEMS thrashing)
  3. Hierarchical2DClosScheduler    : Fat-Tree Hierarchical 2D AllReduce (NVLink + Clos Tree/2D-Ring)
  4. OCSEpochScheduler              : Novel demand-aware epoch-batched OCS + hybrid Clos fallback
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from fabric import ClusterFabric
from workloads import CollectiveOp, MoEEpochWorkload


@dataclass(frozen=True)
class CollectiveMetrics:
    """Aggregated timing and utilization metrics for a collective stream."""

    scheduler_name: str
    total_time_ms: float
    mean_step_us: float
    p99_step_us: float
    reconfig_time_ms: float
    reconfig_count: int
    ocs_routed_ops: int
    clos_fallback_ops: int
    total_volume_gb_per_gpu: float


def verify_ring_allreduce_exactness(
    num_ranks: int = 16,
    elements_per_rank: int = 1024,
    seed: int = 42,
) -> dict[str, float | int | bool]:
    """Run an exact discrete Ring-AllReduce (ReduceScatter + AllGather) in FP64.

    Verifies:
      - Exact FP64 sum parity against direct reference (`max_abs_err < 1e-13`).
      - Exact per-rank byte volume conservation `2 * (P - 1) / P * M` (`0` byte error).
      - Exact cluster-wide byte volume conservation `2 * (P - 1) * M`.
    """
    assert elements_per_rank % num_ranks == 0, "elements_per_rank must be divisible by num_ranks"
    rng = np.random.default_rng(seed)
    tensors = [rng.standard_normal(elements_per_rank, dtype=np.float64) for _ in range(num_ranks)]
    ref_sum = np.sum(np.stack(tensors, axis=0), axis=0)

    chunk_elems = elements_per_rank // num_ranks
    bytes_per_elem = 8  # FP64
    chunk_bytes = chunk_elems * bytes_per_elem
    buffers = [t.copy() for t in tensors]

    bytes_sent_per_rank = [0 for _ in range(num_ranks)]

    # Phase 1: Reduce-Scatter ((P - 1) steps)
    for step in range(num_ranks - 1):
        incoming: list[tuple[int, int, np.ndarray]] = []
        for r in range(num_ranks):
            send_chunk_idx = (r - step) % num_ranks
            dst = (r + 1) % num_ranks
            s0 = send_chunk_idx * chunk_elems
            s1 = s0 + chunk_elems
            incoming.append((dst, send_chunk_idx, buffers[r][s0:s1].copy()))
            bytes_sent_per_rank[r] += chunk_bytes
        for dst, c_idx, payload in incoming:
            s0 = c_idx * chunk_elems
            s1 = s0 + chunk_elems
            buffers[dst][s0:s1] += payload

    # Phase 2: All-Gather ((P - 1) steps)
    for step in range(num_ranks - 1):
        incoming_ag: list[tuple[int, int, np.ndarray]] = []
        for r in range(num_ranks):
            send_chunk_idx = (r - step + 1) % num_ranks
            dst = (r + 1) % num_ranks
            s0 = send_chunk_idx * chunk_elems
            s1 = s0 + chunk_elems
            incoming_ag.append((dst, send_chunk_idx, buffers[r][s0:s1].copy()))
            bytes_sent_per_rank[r] += chunk_bytes
        for dst, c_idx, payload in incoming_ag:
            s0 = c_idx * chunk_elems
            s1 = s0 + chunk_elems
            buffers[dst][s0:s1] = payload

    max_abs_err = float(max(np.max(np.abs(buf - ref_sum)) for buf in buffers))
    expected_per_rank_bytes = 2 * (num_ranks - 1) * chunk_bytes
    expected_total_bytes = num_ranks * expected_per_rank_bytes
    actual_total_bytes = sum(bytes_sent_per_rank)
    byte_mismatches = sum(1 for b in bytes_sent_per_rank if b != expected_per_rank_bytes)

    return {
        "num_ranks": num_ranks,
        "tensor_bytes": elements_per_rank * bytes_per_elem,
        "expected_per_rank_bytes": expected_per_rank_bytes,
        "actual_per_rank_bytes": bytes_sent_per_rank[0],
        "expected_total_bytes": expected_total_bytes,
        "actual_total_bytes": actual_total_bytes,
        "byte_mismatches": byte_mismatches,
        "max_abs_err": max_abs_err,
        "exact_parity": (byte_mismatches == 0) and (max_abs_err < 1e-13),
    }


def _intra_pod_nvlink_allreduce_us(fabric: ClusterFabric, message_mb: float) -> float:
    """Intra-pod NVLink Ring ReduceScatter + AllGather cost (us) on G GPUs."""
    g = fabric.gpus_per_pod
    steps = 2 * (g - 1)
    vol_mb = fabric.ring_volume_factor(g) * message_mb
    return steps * fabric.nvlink_alpha_us + fabric.transfer_time_us(vol_mb, fabric.nvlink_bw_gbps)


def _inter_pod_2d_allreduce_us(
    fabric: ClusterFabric,
    message_mb: float,
    bw_gbps: float,
    alpha_us: float,
) -> float:
    """Inter-pod 2D Torus/Grid ReduceScatter+AllGather cost (us) across X*Y pods.

    Exact volume conservation:
      Row RS: (X-1)/X * M  ->  Col RS: (Y-1)/Y * (M/X)
      Total RS + AG = 2*(K-1)/K * M, with only 2*(X-1) + 2*(Y-1) startup steps.
    """
    k = fabric.num_pods
    steps = fabric.inter_pod_ring_steps_2d()
    vol_mb = fabric.ring_volume_factor(k) * message_mb
    return steps * alpha_us + fabric.transfer_time_us(vol_mb, bw_gbps)


def _inter_pod_clos_sota_us(fabric: ClusterFabric, message_mb: float) -> float:
    """SOTA electrical Clos inter-pod AllReduce (min of Double-Binary-Tree and 2D Ring)."""
    k = fabric.num_pods
    vol_mb = fabric.ring_volume_factor(k) * message_mb
    tree_us = fabric.inter_pod_tree_steps() * fabric.clos_alpha_us + fabric.transfer_time_us(
        vol_mb, fabric.clos_eff_bw_gbps
    )
    ring2d_us = _inter_pod_2d_allreduce_us(
        fabric, message_mb, bw_gbps=fabric.clos_eff_bw_gbps, alpha_us=fabric.clos_alpha_us
    )
    return min(tree_us, ring2d_us)


class StaticClosRingScheduler:
    """Baseline 1: Static Clos Ring-AllReduce (pod-level 1D ring or flat 100K-GPU ring)."""

    def __init__(self, flat_100k: bool = False):
        self.flat_100k = flat_100k
        self.name = "Static-Clos-Flat100K-Ring" if flat_100k else "Static-Clos-Ring"

    def allreduce_us(self, fabric: ClusterFabric, message_mb: float) -> float:
        if self.flat_100k:
            p = fabric.total_gpus
            steps = 2 * (p - 1)
            vol_mb = fabric.ring_volume_factor(p) * message_mb
            return steps * fabric.clos_alpha_us + fabric.transfer_time_us(
                vol_mb, fabric.clos_eff_bw_gbps
            )
        intra = _intra_pod_nvlink_allreduce_us(fabric, message_mb)
        k = fabric.num_pods
        steps = 2 * (k - 1)
        vol_mb = fabric.ring_volume_factor(k) * message_mb
        inter = steps * fabric.clos_alpha_us + fabric.transfer_time_us(
            vol_mb, fabric.clos_eff_bw_gbps
        )
        return intra + inter

    def run_stream(self, fabric: ClusterFabric, ops: list[CollectiveOp]) -> CollectiveMetrics:
        latencies = np.array(
            [self.allreduce_us(fabric, op.message_mb) for op in ops], dtype=np.float64
        )
        total_vol_gb = (
            sum(fabric.ring_volume_factor(fabric.num_pods) * op.message_mb for op in ops) / 1000.0
        )
        return CollectiveMetrics(
            scheduler_name=self.name,
            total_time_ms=float(np.sum(latencies) / 1000.0),
            mean_step_us=float(np.mean(latencies)),
            p99_step_us=float(np.percentile(latencies, 99)),
            reconfig_time_ms=0.0,
            reconfig_count=0,
            ocs_routed_ops=0,
            clos_fallback_ops=len(ops),
            total_volume_gb_per_gpu=float(total_vol_gb),
        )

    def run_moe_alltoall(
        self, fabric: ClusterFabric, epochs: list[MoEEpochWorkload]
    ) -> dict[str, float]:
        """Static 1D ring routing for Sparse MoE AllToAll: computes exact max directed link load."""
        step_times_us: list[float] = []
        peak_transit_ratios: list[float] = []
        for ep in epochs:
            p = ep.num_ep_pods
            mat = ep.demand_matrix_mb
            cw_load = np.zeros(p, dtype=np.float64)
            ccw_load = np.zeros(p, dtype=np.float64)
            for i in range(p):
                for j in range(p):
                    if i == j or mat[i, j] <= 0.0:
                        continue
                    w = mat[i, j]
                    d_cw = (j - i) % p
                    d_ccw = (i - j) % p
                    if d_cw <= d_ccw:
                        for h in range(d_cw):
                            cw_load[(i + h) % p] += w
                    else:
                        for h in range(d_ccw):
                            ccw_load[(i - h) % p] += w
            max_link_mb = float(max(np.max(cw_load), np.max(ccw_load)))
            peak_transit_ratios.append(max_link_mb / max(ep.message_mb_per_gpu, 1e-9))
            step_us = (p // 2) * fabric.clos_alpha_us + fabric.transfer_time_us(
                max_link_mb, fabric.clos_eff_bw_gbps
            )
            for _ in range(ep.steps_in_epoch):
                step_times_us.append(step_us)
        arr = np.array(step_times_us, dtype=np.float64)
        return {
            "scheduler_name": self.name,
            "total_time_ms": float(np.sum(arr) / 1000.0),
            "mean_step_us": float(np.mean(arr)),
            "p99_step_us": float(np.percentile(arr, 99)),
            "reconfig_time_ms": 0.0,
            "mean_transit_amplification": float(np.mean(peak_transit_ratios)),
        }


class NaivePerStepOCSScheduler:
    """Baseline 2: Naive per-step OCS reconfiguration (reconfigures MEMS on every collective)."""

    def __init__(self, ocs_hops: int = 1, name: str = "Naive-PerStep-OCS"):
        self.ocs_hops = ocs_hops
        self.name = name

    def allreduce_us(self, fabric: ClusterFabric, message_mb: float) -> float:
        intra = _intra_pod_nvlink_allreduce_us(fabric, message_mb)
        bw = fabric.ocs_multihop_bw_gbps(self.ocs_hops)
        alpha = fabric.ocs_alpha_us + (self.ocs_hops - 1) * fabric.ocs_oeo_hop_overhead_us
        inter = _inter_pod_2d_allreduce_us(fabric, message_mb, bw_gbps=bw, alpha_us=alpha)
        return fabric.ocs_reconfig_us + intra + inter

    def run_stream(self, fabric: ClusterFabric, ops: list[CollectiveOp]) -> CollectiveMetrics:
        latencies = np.array(
            [self.allreduce_us(fabric, op.message_mb) for op in ops], dtype=np.float64
        )
        reconfig_ms = (len(ops) * fabric.ocs_reconfig_us) / 1000.0
        total_vol_gb = (
            sum(fabric.ring_volume_factor(fabric.num_pods) * op.message_mb for op in ops) / 1000.0
        )
        return CollectiveMetrics(
            scheduler_name=self.name,
            total_time_ms=float(np.sum(latencies) / 1000.0),
            mean_step_us=float(np.mean(latencies)),
            p99_step_us=float(np.percentile(latencies, 99)),
            reconfig_time_ms=float(reconfig_ms),
            reconfig_count=len(ops),
            ocs_routed_ops=len(ops),
            clos_fallback_ops=0,
            total_volume_gb_per_gpu=float(total_vol_gb),
        )

    def run_moe_alltoall(
        self, fabric: ClusterFabric, epochs: list[MoEEpochWorkload]
    ) -> dict[str, float]:
        """Reconfigures OCS on every single MoE step (E=1) with no Clos fallback."""
        step_times_us: list[float] = []
        total_reconfig_us = 0.0
        for ep in epochs:
            mat = ep.demand_matrix_mb
            max_egress = float(np.max(np.sum(mat, axis=1)))
            max_ingress = float(np.max(np.sum(mat, axis=0)))
            bottleneck_mb = max(max_egress, max_ingress)
            eff_hops = max(self.ocs_hops, fabric.min_hops_for_radix(ep.num_ep_pods))
            eff_bw = fabric.ocs_multihop_bw_gbps(eff_hops)
            eff_alpha = fabric.ocs_alpha_us + (eff_hops - 1) * fabric.ocs_oeo_hop_overhead_us
            step_us = (
                fabric.ocs_reconfig_us
                + eff_alpha
                + fabric.transfer_time_us(bottleneck_mb, eff_bw)
            )
            for _ in range(ep.steps_in_epoch):
                step_times_us.append(step_us)
                total_reconfig_us += fabric.ocs_reconfig_us
        arr = np.array(step_times_us, dtype=np.float64)
        return {
            "scheduler_name": self.name,
            "total_time_ms": float(np.sum(arr) / 1000.0),
            "mean_step_us": float(np.mean(arr)),
            "p99_step_us": float(np.percentile(arr, 99)),
            "reconfig_time_ms": float(total_reconfig_us / 1000.0),
            "mean_transit_amplification": 1.0,
        }


class Hierarchical2DClosScheduler:
    """Baseline 3: Fat-Tree Hierarchical 2D AllReduce (NVLink + SOTA Clos Tree/2D-Ring)."""

    def __init__(self):
        self.name = "Hierarchical-2D-Clos"

    def allreduce_us(self, fabric: ClusterFabric, message_mb: float) -> float:
        intra = _intra_pod_nvlink_allreduce_us(fabric, message_mb)
        inter = _inter_pod_clos_sota_us(fabric, message_mb)
        return intra + inter

    def run_stream(self, fabric: ClusterFabric, ops: list[CollectiveOp]) -> CollectiveMetrics:
        latencies = np.array(
            [self.allreduce_us(fabric, op.message_mb) for op in ops], dtype=np.float64
        )
        total_vol_gb = (
            sum(fabric.ring_volume_factor(fabric.num_pods) * op.message_mb for op in ops) / 1000.0
        )
        return CollectiveMetrics(
            scheduler_name=self.name,
            total_time_ms=float(np.sum(latencies) / 1000.0),
            mean_step_us=float(np.mean(latencies)),
            p99_step_us=float(np.percentile(latencies, 99)),
            reconfig_time_ms=0.0,
            reconfig_count=0,
            ocs_routed_ops=0,
            clos_fallback_ops=len(ops),
            total_volume_gb_per_gpu=float(total_vol_gb),
        )

    def run_moe_alltoall(
        self, fabric: ClusterFabric, epochs: list[MoEEpochWorkload]
    ) -> dict[str, float]:
        """Electrical Fat-Tree/Clos AllToAll: bottlenecked by hot-expert incast over B_clos."""
        step_times_us: list[float] = []
        for ep in epochs:
            mat = ep.demand_matrix_mb
            max_egress = float(np.max(np.sum(mat, axis=1)))
            max_ingress = float(np.max(np.sum(mat, axis=0)))
            bottleneck_mb = max(max_egress, max_ingress)
            step_us = fabric.clos_alpha_us + fabric.transfer_time_us(
                bottleneck_mb, fabric.clos_eff_bw_gbps
            )
            for _ in range(ep.steps_in_epoch):
                step_times_us.append(step_us)
        arr = np.array(step_times_us, dtype=np.float64)
        return {
            "scheduler_name": self.name,
            "total_time_ms": float(np.sum(arr) / 1000.0),
            "mean_step_us": float(np.mean(arr)),
            "p99_step_us": float(np.percentile(arr, 99)),
            "reconfig_time_ms": 0.0,
            "mean_transit_amplification": 1.0,
        }


class OCSEpochScheduler:
    """Novel `OCS-EpochSched`: Demand-aware epoch-batched OCS + Hybrid Clos fallback.

    Key algorithmic components:
      1. Closed-form amortizing threshold M*(E, T_reconfig): computes exact break-even
         message size against SOTA Clos Double-Binary-Tree across an epoch of E collectives.
      2. Hybrid Clos fallback: small latency-bound collectives (M < M*) bypass MEMS
         switching entirely and run over Clos Double-Binary-Tree with zero stall.
      3. Radix-feasible 1-hop optical circuit synthesis:
         - For AllReduce: 2D optical torus (optical degree d = 4 << R = 320, strictly h = 1).
         - For Sparse MoE AllToAll: radix-feasible 1-hop heavy-hitter optical circuit
           matching using up to `min(gpus_per_pod, ocs_radix)` direct optical uplinks per
           pod (carrying dominant hot-expert traffic at 48 GB/s) + concurrent Clos tail
           (20 GB/s), reconfiguring MEMS mirrors once per epoch of E steps.
    """

    def __init__(self, epoch_collectives: int = 20):
        if epoch_collectives < 1:
            raise ValueError("epoch_collectives must be >= 1")
        self.epoch_collectives = epoch_collectives
        self.name = "OCS-EpochSched"

    def threshold_mb(
        self,
        fabric: ClusterFabric,
        epoch_collectives: int | None = None,
        collective_type: str = "allreduce",
    ) -> float:
        e = self.epoch_collectives if epoch_collectives is None else epoch_collectives
        return fabric.breakeven_message_mb(
            epoch_collectives=e,
            collective_type=collective_type,
            ocs_hops=1,
            use_clos_tree_baseline=True,
        )

    def allreduce_amortized_us(
        self,
        fabric: ClusterFabric,
        message_mb: float,
        epoch_collectives: int | None = None,
    ) -> tuple[float, str]:
        """Return (amortized_time_us, chosen_fabric) for a single AllReduce size."""
        e = self.epoch_collectives if epoch_collectives is None else epoch_collectives
        intra = _intra_pod_nvlink_allreduce_us(fabric, message_mb)
        clos_inter = _inter_pod_clos_sota_us(fabric, message_mb)
        ocs_inter_amortized = (fabric.ocs_reconfig_us / float(e)) + _inter_pod_2d_allreduce_us(
            fabric, message_mb, bw_gbps=fabric.ocs_eff_bw_gbps, alpha_us=fabric.ocs_alpha_us
        )
        if ocs_inter_amortized < clos_inter:
            return intra + ocs_inter_amortized, "ocs"
        return intra + clos_inter, "clos"

    def run_stream(self, fabric: ClusterFabric, ops: list[CollectiveOp]) -> CollectiveMetrics:
        """Simulate a mixed collective stream with epoch-batched OCS and Hybrid Clos fallback."""
        by_epoch: dict[int, list[CollectiveOp]] = {}
        for op in ops:
            by_epoch.setdefault(op.epoch_id, []).append(op)

        latencies: list[float] = []
        reconfig_count = 0
        reconfig_us_total = 0.0
        ocs_ops = 0
        clos_ops = 0

        for epoch_id in sorted(by_epoch.keys()):
            epoch_ops = by_epoch[epoch_id]
            m_star_nom = self.threshold_mb(fabric, epoch_collectives=self.epoch_collectives)
            candidate_ocs = [op for op in epoch_ops if op.message_mb >= m_star_nom]

            clos_cand_us = sum(
                _inter_pod_clos_sota_us(fabric, op.message_mb) for op in candidate_ocs
            )
            ocs_cand_us = fabric.ocs_reconfig_us + sum(
                _inter_pod_2d_allreduce_us(
                    fabric, op.message_mb, fabric.ocs_eff_bw_gbps, fabric.ocs_alpha_us
                )
                for op in candidate_ocs
            )
            use_ocs_this_epoch = (len(candidate_ocs) > 0) and (ocs_cand_us < clos_cand_us)
            epoch_reconfigured = False

            for op in epoch_ops:
                intra = _intra_pod_nvlink_allreduce_us(fabric, op.message_mb)
                if use_ocs_this_epoch and op.message_mb >= m_star_nom:
                    rec_cost = 0.0
                    if not epoch_reconfigured:
                        rec_cost = fabric.ocs_reconfig_us
                        epoch_reconfigured = True
                        reconfig_count += 1
                        reconfig_us_total += rec_cost
                    inter = _inter_pod_2d_allreduce_us(
                        fabric, op.message_mb, fabric.ocs_eff_bw_gbps, fabric.ocs_alpha_us
                    )
                    latencies.append(rec_cost + intra + inter)
                    ocs_ops += 1
                else:
                    inter = _inter_pod_clos_sota_us(fabric, op.message_mb)
                    latencies.append(intra + inter)
                    clos_ops += 1

        arr = np.array(latencies, dtype=np.float64)
        total_vol_gb = (
            sum(fabric.ring_volume_factor(fabric.num_pods) * op.message_mb for op in ops) / 1000.0
        )
        return CollectiveMetrics(
            scheduler_name=self.name,
            total_time_ms=float(np.sum(arr) / 1000.0),
            mean_step_us=float(np.mean(arr)),
            p99_step_us=float(np.percentile(arr, 99)),
            reconfig_time_ms=float(reconfig_us_total / 1000.0),
            reconfig_count=reconfig_count,
            ocs_routed_ops=ocs_ops,
            clos_fallback_ops=clos_ops,
            total_volume_gb_per_gpu=float(total_vol_gb),
        )

    def _radix_constrained_heavy_hitter_split(
        self, demand_matrix_mb: np.ndarray, degree_budget: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Greedy maximum-weight radix-constrained 1-hop optical circuit assignment.

        Respects per-pod optical port budget `degree_budget <= min(gpus_per_pod, ocs_radix)`.
        Heavy-hitter pairs run on direct 1-hop OCS circuits (48 GB/s); residual flows spill
        concurrently onto electrical Clos (20 GB/s).
        """
        p = demand_matrix_mb.shape[0]
        ocs_mat = np.zeros_like(demand_matrix_mb)
        clos_mat = demand_matrix_mb.copy()

        out_deg = np.zeros(p, dtype=np.int64)
        in_deg = np.zeros(p, dtype=np.int64)

        flat_indices = np.argsort(demand_matrix_mb.ravel())[::-1]
        for idx in flat_indices:
            src = int(idx // p)
            dst = int(idx % p)
            if src == dst:
                continue
            w = demand_matrix_mb[src, dst]
            if w <= 0.0:
                break
            if out_deg[src] < degree_budget and in_deg[dst] < degree_budget:
                ocs_mat[src, dst] = w
                clos_mat[src, dst] = 0.0
                out_deg[src] += 1
                in_deg[dst] += 1

        return ocs_mat, clos_mat

    def run_moe_alltoall(
        self, fabric: ClusterFabric, epochs: list[MoEEpochWorkload]
    ) -> dict[str, float]:
        """Demand-aware epoch-batched 1-hop OCS + concurrent Clos tail for Sparse MoE AllToAll."""
        step_times_us: list[float] = []
        total_reconfig_us = 0.0
        ocs_offload_fractions: list[float] = []
        # Each 64-GPU pod has 64 physical optical uplinks, bounded by OCS radix R
        deg_budget = min(fabric.gpus_per_pod, fabric.ocs_radix)

        for ep in epochs:
            mat = ep.demand_matrix_mb
            clos_only_bot = max(
                float(np.max(np.sum(mat, axis=1))),
                float(np.max(np.sum(mat, axis=0))),
            )
            clos_only_step_us = fabric.clos_alpha_us + fabric.transfer_time_us(
                clos_only_bot, fabric.clos_eff_bw_gbps
            )

            ocs_mat, clos_mat = self._radix_constrained_heavy_hitter_split(mat, deg_budget)
            ocs_bot = max(
                float(np.max(np.sum(ocs_mat, axis=1))),
                float(np.max(np.sum(ocs_mat, axis=0))),
            )
            clos_tail_bot = max(
                float(np.max(np.sum(clos_mat, axis=1))),
                float(np.max(np.sum(clos_mat, axis=0))),
            )
            ocs_step_us = (
                fabric.ocs_alpha_us + fabric.transfer_time_us(ocs_bot, fabric.ocs_eff_bw_gbps)
                if ocs_bot > 0.0
                else 0.0
            )
            clos_tail_us = (
                fabric.clos_alpha_us
                + fabric.transfer_time_us(clos_tail_bot, fabric.clos_eff_bw_gbps)
                if clos_tail_bot > 0.0
                else 0.0
            )
            hybrid_step_us = max(ocs_step_us, clos_tail_us)

            if (
                fabric.ocs_reconfig_us + ep.steps_in_epoch * hybrid_step_us
                < ep.steps_in_epoch * clos_only_step_us
            ):
                total_reconfig_us += fabric.ocs_reconfig_us
                ocs_offload_fractions.append(float(np.sum(ocs_mat) / max(np.sum(mat), 1e-9)))
                for s in range(ep.steps_in_epoch):
                    rec = fabric.ocs_reconfig_us if s == 0 else 0.0
                    step_times_us.append(rec + hybrid_step_us)
            else:
                ocs_offload_fractions.append(0.0)
                for _ in range(ep.steps_in_epoch):
                    step_times_us.append(clos_only_step_us)

        arr = np.array(step_times_us, dtype=np.float64)
        return {
            "scheduler_name": self.name,
            "total_time_ms": float(np.sum(arr) / 1000.0),
            "mean_step_us": float(np.mean(arr)),
            "p99_step_us": float(np.percentile(arr, 99)),
            "reconfig_time_ms": float(total_reconfig_us / 1000.0),
            "mean_ocs_offload_fraction": float(np.mean(ocs_offload_fractions)),
            "mean_transit_amplification": 1.0,
        }
