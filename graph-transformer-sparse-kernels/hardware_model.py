"""Hardware Roofline, L2 Cache Hit-Rate Simulator, Warp Load-Balance & Million-Node OOM Model.

Calibrated to:
- NVIDIA H100-SXM5: 80 GB HBM3 @ 3.35 TB/s, 50 MB L2, 132 SMs, 989 TFLOP/s FP16 TC, 67 TFLOP/s FP32 SIMT
- NVIDIA B200-SXM: 192 GB HBM3e @ 8.00 TB/s, 96 MB L2, 148 SMs, 2250 TFLOP/s FP16 TC, 90 TFLOP/s FP32 SIMT

Models:
1. Empirical LRU L2 cache hit-rate simulator over 128B cache-line gather traces (random vs RCM order).
2. Warp load-balance & makespan simulator (Raw Row-per-Warp CSR vs HubSplit vs Unsorted COO atomics).
3. Roofline SpMM and SDDMM-Softmax-SpMM latency, Tensor Core utilization, and HBM traffic.
4. Million-node (N = 4K .. 10M) Dense O(N^2) vs Sparse O(E) HBM memory wall calculator.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import numpy as np
import scipy.sparse as sp

from reordering import BSRBlockStats


@dataclass(frozen=True)
class GPUProfile:
    name: str
    hbm_gb: float
    hbm_bw_tb_s: float
    l2_mb: float
    num_sms: int
    warps_per_sm: int
    fp16_tc_tflops: float
    fp32_simt_tflops: float
    l2_line_bytes: int = 128

    @property
    def total_active_warps(self) -> int:
        return self.num_sms * self.warps_per_sm

    @property
    def tc_to_simt_ratio(self) -> float:
        return self.fp16_tc_tflops / self.fp32_simt_tflops

    @property
    def bsr_compute_crossover_density(self) -> float:
        """Exact compute crossover density rho* = SIMT_peak / TC_peak where 16x8 BSR beats SIMT CSR."""
        return self.fp32_simt_tflops / self.fp16_tc_tflops


H100_SXM5 = GPUProfile(
    name="H100-SXM5",
    hbm_gb=80.0,
    hbm_bw_tb_s=3.35,
    l2_mb=50.0,
    num_sms=132,
    warps_per_sm=48,
    fp16_tc_tflops=989.0,
    fp32_simt_tflops=67.0,
)

B200_SXM = GPUProfile(
    name="B200-SXM",
    hbm_gb=192.0,
    hbm_bw_tb_s=8.00,
    l2_mb=96.0,
    num_sms=148,
    warps_per_sm=48,
    fp16_tc_tflops=2250.0,
    fp32_simt_tflops=90.0,
)


@dataclass(frozen=True)
class CacheSimResult:
    total_gathers: int
    l2_hits: int
    l2_misses: int
    hit_rate: float
    hbm_traffic_factor: float  # misses / total_gathers (lower is better)


def simulate_l2_gather_cache(
    csr: sp.csr_matrix,
    cache_capacity_nodes: int = 128,
    max_edges: int = 60000,
) -> CacheSimResult:
    """Empirical LRU cache simulator on node-feature gather traces (1 node row = D*2B = 256B = 2 lines).

    Simulates streaming row-by-row CSR/BSR traversal where each edge (i, j) gathers feature row X[j].
    A scaled working-set cache capacity (`cache_capacity_nodes`, representing the ratio of L2 capacity
    to active feature table size on a million-node graph: e.g., 50 MB L2 / (1M * 256B = 256 MB) ~ 20%,
    or 128/4096 = 3.1% for a 6.4M-node working set) cleanly measures spatial/temporal locality.
    """
    indices = csr.indices
    total = min(int(indices.size), max_edges)
    if total == 0:
        return CacheSimResult(0, 0, 0, 0.0, 1.0)

    cache: OrderedDict[int, None] = OrderedDict()
    hits = 0
    misses = 0

    for idx in range(total):
        col = int(indices[idx])
        if col in cache:
            hits += 1
            cache.move_to_end(col)
        else:
            misses += 1
            cache[col] = None
            if len(cache) > cache_capacity_nodes:
                cache.popitem(last=False)

    hit_rate = hits / total
    return CacheSimResult(
        total_gathers=total,
        l2_hits=hits,
        l2_misses=misses,
        hit_rate=hit_rate,
        hbm_traffic_factor=misses / total,
    )


@dataclass(frozen=True)
class WarpBalanceResult:
    scheme: str
    num_work_items: int
    max_work_per_warp: int
    mean_work_per_warp: float
    warp_efficiency: float     # mean / max in (0, 1]
    skew_ratio: float          # max / mean (>= 1)
    makespan_edges: int        # effective bottleneck work per SM/warp wave


def simulate_warp_balance_raw_csr(csr: sp.csr_matrix, num_warps: int = 1024) -> WarpBalanceResult:
    """Raw row-per-warp CSR SpMM: each row is assigned statically to a warp (cyclic/round-robin)."""
    degrees = np.diff(csr.indptr)
    n = degrees.size
    if n == 0:
        return WarpBalanceResult("raw_csr", 0, 0, 0.0, 1.0, 1.0, 0)

    # Round-robin warp assignment over rows
    warp_loads = np.zeros(num_warps, dtype=np.int64)
    np.add.at(warp_loads, np.arange(n) % num_warps, degrees)
    max_load = int(warp_loads.max())
    mean_load = float(warp_loads.mean())
    # Single-warp tail bottleneck is also bounded below by max_degree
    max_deg = int(degrees.max())
    effective_max = max(max_load, max_deg)
    eff = float(mean_load / effective_max) if effective_max > 0 else 1.0
    skew = float(effective_max / mean_load) if mean_load > 0 else 1.0
    return WarpBalanceResult(
        scheme="raw_row_per_warp_csr",
        num_work_items=n,
        max_work_per_warp=effective_max,
        mean_work_per_warp=mean_load,
        warp_efficiency=eff,
        skew_ratio=skew,
        makespan_edges=effective_max,
    )


def simulate_warp_balance_hubsplit(
    csr: sp.csr_matrix,
    split_chunk_size: int = 64,
    num_warps: int = 1024,
) -> WarpBalanceResult:
    """HubSplit balanced work-tile scheduling: every tile has <= split_chunk_size edges."""
    degrees = np.diff(csr.indptr)
    tile_sizes = []
    for deg in degrees:
        d = int(deg)
        while d > 0:
            c = min(d, split_chunk_size)
            tile_sizes.append(c)
            d -= c

    if not tile_sizes:
        return WarpBalanceResult("hubsplit", 0, 0, 0.0, 1.0, 1.0, 0)

    tiles = np.asarray(tile_sizes, dtype=np.int64)
    # Longest-processing-time / round-robin over bounded tiles
    warp_loads = np.zeros(num_warps, dtype=np.int64)
    np.add.at(warp_loads, np.arange(tiles.size) % num_warps, tiles)
    max_load = int(warp_loads.max())
    mean_load = float(warp_loads.mean())
    eff = float(mean_load / max_load) if max_load > 0 else 1.0
    skew = float(max_load / mean_load) if mean_load > 0 else 1.0
    return WarpBalanceResult(
        scheme="hubsplit_balanced",
        num_work_items=int(tiles.size),
        max_work_per_warp=max_load,
        mean_work_per_warp=mean_load,
        warp_efficiency=eff,
        skew_ratio=skew,
        makespan_edges=max_load,
    )


def simulate_coo_atomic_contention(csr: sp.csr_matrix, warps_in_flight: int = 1024) -> dict[str, float]:
    """Model global-memory atomicAdd serialization on unsorted COO SpMM.

    When E edges are dispatched in parallel across threads/warps, all threads hitting the same
    destination row i serialize on L2/HBM atomicAdd to Y[i, :]. The worst-case serialization depth
    scales directly with max_degree d_max (and contention factor = d_max / avg_degree).
    """
    degrees = np.diff(csr.indptr)
    nnz = int(csr.nnz)
    n = int(degrees.size)
    max_deg = int(degrees.max()) if n > 0 else 0
    avg_deg = float(nnz / n) if n > 0 else 0.0
    # Expected concurrent atomic collisions on the hottest hub row
    hub_share = max_deg / max(nnz, 1)
    expected_concurrent_atomics = max(1.0, hub_share * warps_in_flight * 32.0)
    # Effective serialization overhead factor relative to conflict-free writes
    atomic_serialization_slowdown = 1.0 + 0.35 * (max_deg / max(avg_deg, 1.0))
    return {
        "max_degree": float(max_deg),
        "avg_degree": avg_deg,
        "hub_atomic_share_pct": 100.0 * hub_share,
        "expected_concurrent_hub_atomics": expected_concurrent_atomics,
        "atomic_serialization_slowdown_x": atomic_serialization_slowdown,
    }


@dataclass(frozen=True)
class RooflineResult:
    method: str
    gpu: str
    time_us: float
    hbm_bytes: float
    effective_flops: float
    actual_flops: float
    tc_util_pct: float
    speedup_vs_raw_csr: float


def roofline_spmm_comparison(
    csr_raw: sp.csr_matrix,
    raw_bsr_stats: BSRBlockStats,
    hubsplit_bsr_stats: BSRBlockStats,
    cache_raw: CacheSimResult,
    cache_reordered: CacheSimResult,
    warp_raw: WarpBalanceResult,
    warp_hubsplit: WarpBalanceResult,
    feature_dim: int = 128,
    gpu: GPUProfile = H100_SXM5,
) -> dict[str, RooflineResult]:
    """Roofline SpMM latency & utilization model comparing:
    1. Raw Row-per-Warp CSR (random order)
    2. Naive Random-Order 16x8 BSR (zero-fill blowup)
    3. Unsorted COO Atomics (atomic serialization + uncoalesced gathers)
    4. HubSplit-BSR-GraphTC (Hub-Aware RCM + density-gated 16x8 BSR + HubSplit CSR residual)
    """
    n = csr_raw.shape[0]
    e = csr_raw.nnz
    d = feature_dim
    bytes_fp16 = 2.0
    bytes_idx = 4.0

    # Useful FLOPs for Y = A @ X (2 * E * D)
    useful_flops = 2.0 * e * d
    bw_bytes_per_us = gpu.hbm_bw_tb_s * 1e6       # TB/s -> bytes / us
    tc_flops_per_us = gpu.fp16_tc_tflops * 1e6    # TFLOP/s -> FLOPs / us
    simt_flops_per_us = gpu.fp32_simt_tflops * 1e6

    # 1. Raw Row-per-Warp CSR (FP16 features + FP32 SIMT accumulation, poor L2 hit, hub warp stall)
    csr_meta_bytes = e * (bytes_idx + bytes_fp16) + (n + 1) * bytes_idx
    csr_x_bytes = e * d * bytes_fp16 * cache_raw.hbm_traffic_factor
    csr_y_bytes = n * d * bytes_fp16
    csr_total_bytes = csr_meta_bytes + csr_x_bytes + csr_y_bytes
    # Warp load imbalance stretches both effective compute and memory issue latency
    # (stall penalty calibrated smoothly from warp efficiency: 1 / sqrt(eta) for latency hiding + tail)
    csr_imbalance_penalty = 1.0 / max(warp_raw.warp_efficiency, 0.05)
    # Cap realistic GPU wave overlap so tail latency reflects dynamic block scheduling across SMs
    csr_effective_penalty = 1.0 + 0.35 * (csr_imbalance_penalty - 1.0)
    csr_t_mem = (csr_total_bytes / bw_bytes_per_us) * csr_effective_penalty
    csr_t_cmp = (useful_flops / simt_flops_per_us) * csr_effective_penalty
    t_raw_csr = max(csr_t_mem, csr_t_cmp)

    # 2. Naive Random-Order 16x8 BSR (all non-empty blocks padded to 128 elements!)
    naive_padded_flops = 2.0 * raw_bsr_stats.padded_entries * d
    naive_bsr_bytes = (
        raw_bsr_stats.padded_entries * bytes_fp16
        + raw_bsr_stats.num_nonempty_blocks * bytes_idx
        + raw_bsr_stats.num_nonempty_blocks * raw_bsr_stats.block_c * d * bytes_fp16 * cache_raw.hbm_traffic_factor
        + n * d * bytes_fp16
    )
    t_naive_bsr = max(naive_bsr_bytes / bw_bytes_per_us, naive_padded_flops / tc_flops_per_us)

    # 3. Unsorted COO Atomics
    coo_stats = simulate_coo_atomic_contention(csr_raw)
    coo_bytes = (
        e * (2 * bytes_idx + bytes_fp16)
        + e * d * bytes_fp16 * min(1.0, cache_raw.hbm_traffic_factor * 1.15)
        + e * d * bytes_fp16 * 0.25  # atomic RMW L2/HBM writeback traffic
    )
    t_coo = max(coo_bytes / bw_bytes_per_us, useful_flops / simt_flops_per_us) * (
        1.0 + 0.15 * (coo_stats["atomic_serialization_slowdown_x"] - 1.0)
    )

    # 4. HubSplit-BSR-GraphTC (Hub-Aware RCM + density-gated 16x8 BSR + HubSplit CSR residual)
    bsr_padded_flops = 2.0 * hubsplit_bsr_stats.bsr_padded_entries * d
    res_flops = 2.0 * hubsplit_bsr_stats.csr_residual_nnz * d

    # BSR reads each 8-row column tile once per 16-row strip (16x reuse in shared memory!)
    bsr_x_bytes = (
        hubsplit_bsr_stats.bsr_blocks_kept
        * hubsplit_bsr_stats.block_c
        * d
        * bytes_fp16
        * cache_reordered.hbm_traffic_factor
    )
    bsr_meta_bytes = (
        hubsplit_bsr_stats.bsr_padded_entries * bytes_fp16
        + hubsplit_bsr_stats.bsr_blocks_kept * bytes_idx
    )
    res_bytes = (
        hubsplit_bsr_stats.csr_residual_nnz * (bytes_idx + bytes_fp16)
        + hubsplit_bsr_stats.csr_residual_nnz * d * bytes_fp16 * cache_reordered.hbm_traffic_factor
    )
    hs_total_bytes = bsr_meta_bytes + bsr_x_bytes + res_bytes + n * d * bytes_fp16

    hs_imbalance_penalty = 1.0 + 0.35 * ((1.0 / max(warp_hubsplit.warp_efficiency, 0.05)) - 1.0)
    hs_t_mem = (hs_total_bytes / bw_bytes_per_us) * hs_imbalance_penalty
    hs_t_cmp = (bsr_padded_flops / tc_flops_per_us) + (res_flops / simt_flops_per_us) * hs_imbalance_penalty
    t_hubsplit = max(hs_t_mem, hs_t_cmp)

    def _pack(name: str, t_us: float, hbm_b: float, act_flops: float) -> RooflineResult:
        eff_tflops = (useful_flops / t_us) / 1e6 if t_us > 0 else 0.0
        tc_util = 100.0 * eff_tflops / gpu.fp16_tc_tflops
        return RooflineResult(
            method=name,
            gpu=gpu.name,
            time_us=t_us,
            hbm_bytes=hbm_b,
            effective_flops=useful_flops,
            actual_flops=act_flops,
            tc_util_pct=tc_util,
            speedup_vs_raw_csr=t_raw_csr / t_us if t_us > 0 else 0.0,
        )

    return {
        "raw_csr": _pack("raw_row_per_warp_csr", t_raw_csr, csr_total_bytes, useful_flops),
        "naive_bsr_random": _pack("naive_bsr_random", t_naive_bsr, naive_bsr_bytes, naive_padded_flops),
        "unsorted_coo_atomics": _pack("unsorted_coo_atomics", t_coo, coo_bytes, useful_flops),
        "hubsplit_bsr_graphtc": _pack(
            "hubsplit_bsr_graphtc", t_hubsplit, hs_total_bytes, bsr_padded_flops + res_flops
        ),
    }


def roofline_fused_attention_hbm(
    num_nodes: int,
    num_edges: int,
    bsr_stats: BSRBlockStats,
    feature_dim: int = 128,
    num_heads: int = 8,
    gpu: GPUProfile = H100_SXM5,
) -> dict[str, float]:
    """Compare HBM traffic of Unfused SDDMM -> Softmax -> SpMM vs Fused-GraphTC-Attn.

    Unfused requires 3 HBM passes over edge scores/weights (write S, read S + write alpha, read alpha)
    plus separate Q/K/V reads across kernels.
    Fused-GraphTC-Attn eliminates 100% of intermediate O(E) logit/alpha HBM traffic on BSR tiles
    and only merges O(num_split_tiles) partial (m, l, O) records for hub-split rows.
    """
    b_edge = 4.0  # FP32 attention logits & softmax weights in HBM for numerical stability
    b_feat = 2.0  # FP16 Q, K, V, O
    d = feature_dim

    # Unfused intermediate edge-score HBM traffic:
    # SDDMM writes E*H FP32 logits; Softmax reads E*H and writes E*H; SpMM reads E*H -> 4 * E * H * 4B
    unfused_edge_hbm_bytes = 4.0 * num_edges * num_heads * b_edge
    # Feature traffic (Q, K read in SDDMM; V read + O write in SpMM)
    feature_hbm_bytes = (3.0 * num_nodes * d + num_nodes * d) * b_feat
    unfused_total_bytes = unfused_edge_hbm_bytes + feature_hbm_bytes

    # Fused-GraphTC-Attn: zero intermediate edge-score HBM traffic!
    # Only reads graph structure + Q, K, V once per row-strip and writes final O
    fused_edge_hbm_bytes = 0.0
    fused_total_bytes = feature_hbm_bytes + bsr_stats.hybrid_storage_entries * 2.0

    edge_hbm_saved_pct = 100.0 * (1.0 - fused_edge_hbm_bytes / max(unfused_edge_hbm_bytes, 1.0))
    total_hbm_reduction_x = unfused_total_bytes / max(fused_total_bytes, 1.0)
    return {
        "unfused_edge_hbm_mb": unfused_edge_hbm_bytes / 1e6,
        "fused_edge_hbm_mb": fused_edge_hbm_bytes / 1e6,
        "unfused_total_hbm_mb": unfused_total_bytes / 1e6,
        "fused_total_hbm_mb": fused_total_bytes / 1e6,
        "edge_hbm_eliminated_pct": edge_hbm_saved_pct,
        "total_hbm_reduction_x": total_hbm_reduction_x,
        "gpu": gpu.name,
    }


def dense_vs_sparse_memory_scaling(
    node_counts: list[int] | None = None,
    avg_degree: int = 24,
    num_heads: int = 8,
    feature_dim: int = 128,
) -> list[dict[str, float | int | bool]]:
    """Compute exact Dense O(N^2) attention materialization vs Sparse O(E) HBM footprint.

    Dense attention materialization per layer (FP16 score matrix + FP16 softmax probs = 4 bytes/entry):
        M_dense = 4 * H * N^2  bytes
    Sparse HubSplit-BSR-GraphTC (assuming 2.0x bounded hybrid storage over E = N * avg_degree + Q/K/V):
        M_sparse = E * 12 bytes (indices + hybrid BSR values) + 4 * N * D * 2 bytes
    """
    if node_counts is None:
        node_counts = [4096, 16384, 32768, 65536, 262144, 1_000_000, 10_000_000]

    rows: list[dict[str, float | int | bool]] = []
    for n in node_counts:
        e = n * avg_degree
        dense_bytes = 4.0 * num_heads * (n ** 2)
        sparse_bytes = e * 12.0 + 4.0 * n * feature_dim * 2.0
        dense_gb = dense_bytes / (1024.0 ** 3)
        sparse_gb = sparse_bytes / (1024.0 ** 3)
        rows.append(
            {
                "num_nodes": n,
                "num_edges": e,
                "dense_attn_gb": dense_gb,
                "sparse_graphtc_gb": sparse_gb,
                "memory_reduction_x": dense_bytes / sparse_bytes,
                "oom_h100_80gb": dense_gb > 80.0,
                "oom_a100_40gb": dense_gb > 40.0,
                "oom_b200_192gb": dense_gb > 192.0,
            }
        )
    return rows


def million_node_hub_imbalance_scaling(
    num_nodes: int = 1_000_000,
    avg_degree: int = 16,
    max_hub_degree: int = 10_000,
    split_chunk_size: int = 64,
    num_warps: int = 6336,  # H100: 132 SMs * 48 active warps/SM
) -> dict[str, float]:
    """Analytical million-node power-law warp imbalance comparison (Raw CSR vs HubSplit)."""
    total_edges = num_nodes * avg_degree
    mean_edges_per_warp = total_edges / num_warps
    # Raw row-per-warp CSR: the warp holding the degree-10^4 hub executes at least max_hub_degree
    # edges (plus its share of other rows ~ mean_edges_per_warp)
    raw_max_warp_edges = mean_edges_per_warp + max_hub_degree
    raw_warp_efficiency = mean_edges_per_warp / raw_max_warp_edges

    # HubSplit: max tile size is split_chunk_size = 64, so max warp load <= mean + split_chunk_size
    hubsplit_max_warp_edges = mean_edges_per_warp + split_chunk_size
    hubsplit_warp_efficiency = mean_edges_per_warp / hubsplit_max_warp_edges

    return {
        "num_nodes": float(num_nodes),
        "total_edges": float(total_edges),
        "max_hub_degree": float(max_hub_degree),
        "mean_edges_per_warp": mean_edges_per_warp,
        "raw_csr_max_warp_edges": raw_max_warp_edges,
        "raw_csr_warp_efficiency": raw_warp_efficiency,
        "hubsplit_max_warp_edges": hubsplit_max_warp_edges,
        "hubsplit_warp_efficiency": hubsplit_warp_efficiency,
        "makespan_reduction_x": raw_max_warp_edges / hubsplit_max_warp_edges,
    }
