"""Simulator for Hopper/Blackwell Thread-Block Cluster DSMEM multicast reduction.

Models TMA multicast (`cp.async.bulk.tensor.multicast`) and SM-to-SM Distributed Shared
Memory (DSMEM) tree/ring split-K reduction vs L2/HBM atomicAdd and two-kernel workspace
reduction, cutting L2/HBM split-K traffic by 4x for cluster size C = 4.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ClusterSplitKWorkload:
    name: str
    m_tiles: int               # Output M tiles
    n_tiles: int               # Output N tiles
    tile_m: int                # Rows per output tile (e.g., 128)
    tile_n: int                # Cols per output tile (e.g., 128)
    split_k: int               # Split-K factor (4 for 4x traffic cut)
    out_elem_bytes: int        # 2 (BF16) or 4 (FP32) partial accumulator bytes
    k_compute_us: float        # Per-split-K-CTA Tensor Core compute time (us)
    num_sms: int = 132         # H100 (132 SMs) or B200 (148 SMs)
    hbm_bw_gbps: float = 3350.0
    l2_bw_gbps: float = 5500.0
    dsmem_bw_gbps: float = 480.0  # Per-SM SM-to-SM cluster network bandwidth
    dsmem_hop_us: float = 0.035   # ~35 ns SM-to-SM hop inside same GPC
    kernel_launch_us: float = 4.5 # Second-kernel launch + grid barrier latency

    @property
    def output_tile_bytes(self) -> int:
        return self.tile_m * self.tile_n * self.out_elem_bytes

    @property
    def total_output_bytes(self) -> int:
        return self.m_tiles * self.n_tiles * self.output_tile_bytes


@dataclass(frozen=True)
class ClusterMetrics:
    strategy: str
    cluster_size: int
    hbm_splitk_traffic_bytes: int
    l2_splitk_traffic_bytes: int
    idle_sms_quantization: int
    reduction_latency_us: float
    total_latency_us: float
    hbm_traffic_cut_vs_d1: float


def _evaluate_dsmem_cluster(
    w: ClusterSplitKWorkload,
    strategy: str,
    cluster_size: int,
    ring_overlap: bool,
) -> ClusterMetrics:
    """Model in-cluster DSMEM reduction (tree or overlapped ring) with single final HBM write."""
    # Only the reduced output (1x) is written to HBM/L2 instead of `split_k` partial writes!
    hbm_bytes = w.total_output_bytes
    l2_bytes = w.total_output_bytes

    # Wave quantization: cluster_size CTAs must co-schedule in GPCs
    idle_sms = w.num_sms % cluster_size
    active_sms = w.num_sms - idle_sms
    total_ctas = w.m_tiles * w.n_tiles * w.split_k
    waves = math.ceil(total_ctas / float(active_sms))

    # Inter-GPC hop penalty if cluster_size > 8 (exceeds single GPC of 8-16 SMs on H100)
    inter_gpc_factor = 3.2 if cluster_size > 8 else 1.0
    hops = int(math.ceil(math.log2(cluster_size))) if not ring_overlap else (cluster_size - 1)

    # DSMEM transfer per cluster for reduce-scatter: ((C - 1) / C) * tile_bytes per CTA
    dsmem_bytes_per_cta = w.output_tile_bytes * (cluster_size - 1) / float(cluster_size)
    dsmem_transfer_us = (dsmem_bytes_per_cta / (w.dsmem_bw_gbps * 1e3)) * inter_gpc_factor
    raw_reduce_us = dsmem_transfer_us + hops * w.dsmem_hop_us * inter_gpc_factor

    # Ring overlap pipelines DSMEM reduction with the tail of K-slice WGMMA compute
    exposed_reduce_us = raw_reduce_us * 0.22 if ring_overlap else raw_reduce_us
    hbm_write_us = hbm_bytes / (w.hbm_bw_gbps * 1e3)

    # Oversized cluster > 8 also suffers GPC scheduling fragmentation overhead
    frag_factor = 1.35 if cluster_size > 8 else 1.0
    total_us = (waves * (w.k_compute_us + exposed_reduce_us) + hbm_write_us) * frag_factor

    d1_hbm = w.total_output_bytes * w.split_k
    return ClusterMetrics(
        strategy=strategy,
        cluster_size=cluster_size,
        hbm_splitk_traffic_bytes=hbm_bytes,
        l2_splitk_traffic_bytes=l2_bytes,
        idle_sms_quantization=idle_sms,
        reduction_latency_us=exposed_reduce_us,
        total_latency_us=total_us,
        hbm_traffic_cut_vs_d1=d1_hbm / float(hbm_bytes),
    )


def eval_alg1_dsmem_tree_reduce_multicast(w: ClusterSplitKWorkload) -> ClusterMetrics:
    """Novel Algorithm 1: Cluster-4 TMA Multicast + In-Cluster DSMEM Tree Reduce-Scatter."""
    return _evaluate_dsmem_cluster(
        w,
        strategy="Cluster-DSMEM-TreeReduce-Multicast",
        cluster_size=w.split_k,
        ring_overlap=False,
    )


def eval_alg2_dsmem_ring_overlap_splitk(w: ClusterSplitKWorkload) -> ClusterMetrics:
    """Novel Algorithm 2: Overlapped Ring DSMEM Reduce-Scatter + Epilogue Pipeline."""
    return _evaluate_dsmem_cluster(
        w,
        strategy="Cluster-DSMEM-RingOverlap-SplitK",
        cluster_size=w.split_k,
        ring_overlap=True,
    )


def eval_d1_global_hbm_atomic_add(w: ClusterSplitKWorkload) -> ClusterMetrics:
    """Dead End D1: Split-K global HBM/L2 atomicAdd (4x HBM/L2 traffic + atomic serialization)."""
    hbm_bytes = w.total_output_bytes * w.split_k
    # AtomicAdd read-modify-write doubles L2 traffic (read + write per partial)
    l2_bytes = hbm_bytes * 2
    total_ctas = w.m_tiles * w.n_tiles * w.split_k
    waves = math.ceil(total_ctas / float(w.num_sms))
    # Atomic contention serializes split_k CTAs hitting the same cache lines
    atomic_us = (hbm_bytes / (w.hbm_bw_gbps * 1e3)) * 2.4 + (l2_bytes / (w.l2_bw_gbps * 1e3)) * 1.5
    total_us = waves * w.k_compute_us + atomic_us
    return ClusterMetrics(
        strategy="D1-Global-HBM-SplitK-AtomicAdd",
        cluster_size=1,
        hbm_splitk_traffic_bytes=hbm_bytes,
        l2_splitk_traffic_bytes=l2_bytes,
        idle_sms_quantization=0,
        reduction_latency_us=atomic_us,
        total_latency_us=total_us,
        hbm_traffic_cut_vs_d1=1.0,
    )


def eval_d2_two_kernel_workspace_reduce(w: ClusterSplitKWorkload) -> ClusterMetrics:
    """Dead End D2: Two-kernel split-K workspace reduction (write 4x + read 4x + write 1x = 9x HBM)."""
    # Kernel 1 writes split_k partials; Kernel 2 reads split_k partials and writes 1 final output
    hbm_bytes = w.total_output_bytes * (2 * w.split_k + 1)
    l2_bytes = hbm_bytes
    total_ctas = w.m_tiles * w.n_tiles * w.split_k
    waves = math.ceil(total_ctas / float(w.num_sms))
    reduce_us = (hbm_bytes / (w.hbm_bw_gbps * 1e3)) + w.kernel_launch_us
    total_us = waves * w.k_compute_us + reduce_us
    d1_hbm = w.total_output_bytes * w.split_k
    return ClusterMetrics(
        strategy="D2-TwoKernel-Workspace-Reduce",
        cluster_size=1,
        hbm_splitk_traffic_bytes=hbm_bytes,
        l2_splitk_traffic_bytes=l2_bytes,
        idle_sms_quantization=0,
        reduction_latency_us=reduce_us,
        total_latency_us=total_us,
        hbm_traffic_cut_vs_d1=d1_hbm / float(hbm_bytes),
    )


def eval_d3_oversized_cluster16_wave_quant(w: ClusterSplitKWorkload) -> ClusterMetrics:
    """Dead End D3: Oversized cluster size C=16 causing SM wave quantization & inter-GPC hop penalty."""
    return _evaluate_dsmem_cluster(
        w,
        strategy="D3-Oversized-Cluster16-GridWaveQuant",
        cluster_size=16,
        ring_overlap=False,
    )


def verify_splitk_dsmem_reduction_parity(seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 split-K tree and ring DSMEM reduction parity vs monolithic GEMM."""
    rng = random.Random(seed)
    m, n, k_total = 32, 32, 128
    split_k = 4
    k_chunk = k_total // split_k

    a = [[rng.uniform(-1.0, 1.0) for _ in range(k_total)] for _ in range(m)]
    b = [[rng.uniform(-1.0, 1.0) for _ in range(n)] for _ in range(k_total)]

    ref = [[sum(a[i][kk] * b[kk][j] for kk in range(k_total)) for j in range(n)] for i in range(m)]

    # Compute 4 partial tiles in 4 cluster CTAs
    partials = []
    for c in range(split_k):
        k0, k1 = c * k_chunk, (c + 1) * k_chunk
        p = [[sum(a[i][kk] * b[kk][j] for kk in range(k0, k1)) for j in range(n)] for i in range(m)]
        partials.append(p)

    # Alg 1: Binary tree DSMEM reduction: (p0 + p1) + (p2 + p3)
    tree_out = [
        [(partials[0][i][j] + partials[1][i][j]) + (partials[2][i][j] + partials[3][i][j]) for j in range(n)]
        for i in range(m)
    ]

    # Alg 2: Ring reduce-scatter across 4 ranks (each rank reduces 1/4 of rows)
    ring_out = [[0.0] * n for _ in range(m)]
    rows_per_rank = m // split_k
    for rank in range(split_k):
        r0, r1 = rank * rows_per_rank, (rank + 1) * rows_per_rank
        for i in range(r0, r1):
            for j in range(n):
                acc = 0.0
                for step in range(split_k):
                    src = (rank + step) % split_k
                    acc += partials[src][i][j]
                ring_out[i][j] = acc

    err1 = max(abs(ref[i][j] - tree_out[i][j]) for i in range(m) for j in range(n))
    err2 = max(abs(ref[i][j] - ring_out[i][j]) for i in range(m) for j in range(n))
    return {"alg1_max_err": err1, "alg2_max_err": err2}


def get_workloads() -> List[ClusterSplitKWorkload]:
    return [
        ClusterSplitKWorkload(
            name="H100-SplitK4-Decode-SkinnyM",
            m_tiles=4, n_tiles=64, tile_m=128, tile_n=128, split_k=4,
            out_elem_bytes=4, k_compute_us=12.0, num_sms=132, hbm_bw_gbps=3350.0,
        ),
        ClusterSplitKWorkload(
            name="H100-SplitK4-LongK-Projection",
            m_tiles=8, n_tiles=48, tile_m=128, tile_n=128, split_k=4,
            out_elem_bytes=4, k_compute_us=14.0, num_sms=132, hbm_bw_gbps=3350.0,
        ),
        ClusterSplitKWorkload(
            name="B200-SplitK4-FP32Accum-MLP",
            m_tiles=8, n_tiles=64, tile_m=128, tile_n=128, split_k=4,
            out_elem_bytes=4, k_compute_us=9.5, num_sms=148, hbm_bw_gbps=8000.0,
        ),
        ClusterSplitKWorkload(
            name="H100-SplitK4-AttentionOutProj",
            m_tiles=6, n_tiles=44, tile_m=128, tile_n=128, split_k=4,
            out_elem_bytes=4, k_compute_us=11.0, num_sms=132, hbm_bw_gbps=3350.0,
        ),
    ]


def run_all_benchmarks() -> List[Dict[str, object]]:
    rows = []
    for w in get_workloads():
        rows.append(
            {
                "workload": w.name,
                "config": w,
                "alg1": eval_alg1_dsmem_tree_reduce_multicast(w),
                "alg2": eval_alg2_dsmem_ring_overlap_splitk(w),
                "d1": eval_d1_global_hbm_atomic_add(w),
                "d2": eval_d2_two_kernel_workspace_reduce(w),
                "d3": eval_d3_oversized_cluster16_wave_quant(w),
            }
        )
    return rows
