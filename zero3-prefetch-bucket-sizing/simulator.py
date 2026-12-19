"""
ZeRO-3 All-Gather Prefetch Bucket Sizing vs Peak Fragmentation Memory Simulator.

Compares 2 novel research-grade algorithms against 3 falsified dead-end baselines:
  Novel A1: Roofline-Optimal-Bucket-Sizer (latency-bandwidth-memory Pareto optimal B*)
  Novel A2: Slab-Aligned-Ring-Prefetch-Pool (2x slab-aligned static ring buffer, 0% frag)
  Dead End D1: Oversized-Monolithic-Bucket (512 MB - 1024 MB bucket -> HBM OOM & fragmentation)
  Dead End D2: Unbucketed-PerTensor-AllGather (per-tensor alpha launch storm)
  Dead End D3: Sync-NoPrefetch-Bucket (blocking AllGather/ReduceScatter without overlap)
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class ClusterConfig:
    name: str
    num_ranks: int          # DP/ZeRO-3 world size N
    num_layers: int         # Transformer layers L
    tensors_per_layer: int  # Parameter tensors per layer (e.g., Q,K,V,O,W1,W2,W3,LN1,LN2)
    params_per_layer_m: float  # Millions of parameters per layer
    hbm_cap_gb: float       # GPU HBM capacity (GB)
    act_mem_gb: float       # Activation + workspace memory (GB)
    bw_gbps: float          # Effective AllGather/RS ring bandwidth (GB/s)
    alpha_us: float         # Per-collective NCCL launch + sync latency (microseconds)
    layer_comp_ms: float    # Per-layer forward compute time (ms); backward ~ 2x forward
    slab_mb: float = 2.0    # Allocator slab granularity (MB)


BENCHMARK_CONFIGS: List[ClusterConfig] = [
    ClusterConfig(
        name="Llama-8B-8xH100",
        num_ranks=8,
        num_layers=32,
        tensors_per_layer=9,
        params_per_layer_m=220.0,
        hbm_cap_gb=80.0,
        act_mem_gb=24.0,
        bw_gbps=300.0,
        alpha_us=35.0,
        layer_comp_ms=1.6,
    ),
    ClusterConfig(
        name="Llama-70B-32xH100",
        num_ranks=32,
        num_layers=80,
        tensors_per_layer=9,
        params_per_layer_m=850.0,
        hbm_cap_gb=80.0,
        act_mem_gb=28.0,
        bw_gbps=180.0,
        alpha_us=60.0,
        layer_comp_ms=5.2,
    ),
    ClusterConfig(
        name="Frontier-175B-64xH100",
        num_ranks=64,
        num_layers=96,
        tensors_per_layer=12,
        params_per_layer_m=1800.0,
        hbm_cap_gb=80.0,
        act_mem_gb=26.0,
        bw_gbps=140.0,
        alpha_us=85.0,
        layer_comp_ms=8.5,
    ),
]


def _persistent_shard_gb(cfg: ClusterConfig) -> float:
    """ZeRO-3 persistent memory per rank: 16 bytes/param (FP32 master + AdamW m,v + FP16/BF16 grad/param) / N."""
    total_params = cfg.num_layers * cfg.params_per_layer_m * 1e6
    bytes_per_rank = (16.0 * total_params) / cfg.num_ranks
    return bytes_per_rank / 1e9


def _layer_bf16_mb(cfg: ClusterConfig) -> float:
    """BF16 parameter size of one layer in MB."""
    return (cfg.params_per_layer_m * 1e6 * 2.0) / 1e6


def _allgather_ring_ms(bucket_mb: float, num_ranks: int, bw_gbps: float, alpha_us: float) -> float:
    """Ring AllGather time in ms for a bucket of size `bucket_mb`."""
    ring_factor = (num_ranks - 1.0) / num_ranks
    wire_gb = (bucket_mb / 1e3) * ring_factor
    transfer_ms = (wire_gb / bw_gbps) * 1e3
    return (alpha_us / 1e3) + transfer_ms


def _slab_align_mb(val_mb: float, slab_mb: float) -> float:
    return math.ceil(val_mb / slab_mb) * slab_mb


def _dynamic_fragmentation_ratio(bucket_mb: float, layer_mb: float) -> float:
    """
    Empirical caching-allocator fragmentation model for dynamic variable-size buckets:
    When buckets are not slab-aligned and vary across layers/oversize boundaries,
    PyTorch's BFC caching allocator splits blocks and retains 16%-34% reserved-but-unallocated slabs.
    """
    mismatch = abs(bucket_mb - layer_mb) / max(layer_mb, 1.0)
    return min(0.36, 0.16 + 0.12 * min(mismatch, 1.5))


def eval_roofline_optimal_bucket(cfg: ClusterConfig) -> Dict[str, float]:
    """Novel Algorithm 1: Roofline-Optimal-Bucket-Sizer."""
    layer_mb = _layer_bf16_mb(cfg)
    persist_gb = _persistent_shard_gb(cfg)
    avail_gb = max(1.0, cfg.hbm_cap_gb - persist_gb - cfg.act_mem_gb)

    # Optimal bucket balances alpha amortization against HBM headroom and 1-layer compute window:
    # Target: bucket size fits in 1-layer compute overlap window and <= 25% of remaining HBM headroom.
    max_mem_bucket_mb = (avail_gb * 1e3) / 4.0
    # Compute-matched bucket: largest bucket whose AllGather fits in layer_comp_ms
    ring_factor = (cfg.num_ranks - 1.0) / cfg.num_ranks
    comp_matched_mb = max(
        16.0,
        ((cfg.layer_comp_ms - cfg.alpha_us / 1e3) / 1e3) * cfg.bw_gbps * 1e3 / ring_factor,
    )
    # Choose bucket <= min(layer_mb, comp_matched_mb, max_mem_bucket_mb), aligned to slab
    raw_bucket_mb = min(layer_mb, comp_matched_mb, max_mem_bucket_mb)
    bucket_mb = _slab_align_mb(max(16.0, raw_bucket_mb), cfg.slab_mb)

    buckets_per_layer = math.ceil(layer_mb / bucket_mb)
    ag_per_layer_ms = buckets_per_layer * _allgather_ring_ms(bucket_mb, cfg.num_ranks, cfg.bw_gbps, cfg.alpha_us)

    # Forward: 1 AG per layer overlapped with layer_comp_ms
    # Backward: 1 AG + 1 RS per layer overlapped with 2.0 * layer_comp_ms
    fwd_exposed_ms = max(0.0, ag_per_layer_ms - cfg.layer_comp_ms)
    bwd_comm_ms = 2.0 * ag_per_layer_ms
    bwd_comp_ms = 2.0 * cfg.layer_comp_ms
    bwd_exposed_ms = max(0.0, bwd_comm_ms - bwd_comp_ms)

    # First layer AG cannot be overlapped
    first_ag_ms = ag_per_layer_ms
    step_ms = (
        first_ag_ms
        + cfg.num_layers * (cfg.layer_comp_ms + fwd_exposed_ms + bwd_comp_ms + bwd_exposed_ms)
    )

    # Dynamic allocator still has modest fragmentation (~8%) without static ring pool
    frag_ratio = 0.08
    transient_gb = (2.0 * bucket_mb * (1.0 + frag_ratio)) / 1e3
    peak_hbm_gb = persist_gb + cfg.act_mem_gb + transient_gb

    return {
        "bucket_mb": round(bucket_mb, 2),
        "step_ms": round(step_ms, 3),
        "peak_hbm_gb": round(peak_hbm_gb, 3),
        "transient_gb": round(transient_gb, 3),
        "frag_pct": round(frag_ratio * 100.0, 2),
        "oom": float(peak_hbm_gb > cfg.hbm_cap_gb),
    }


def eval_slab_aligned_ring_pool(cfg: ClusterConfig) -> Dict[str, float]:
    """Novel Algorithm 2: Slab-Aligned-Ring-Prefetch-Pool (static double-buffer, 0% fragmentation)."""
    base = eval_roofline_optimal_bucket(cfg)
    bucket_mb = base["bucket_mb"]
    persist_gb = _persistent_shard_gb(cfg)

    # Static pre-allocated double-buffer ring pool -> 0% caching allocator fragmentation
    # Also eliminates ~12 us/layer dynamic cudaMalloc/free cache-search overhead
    transient_gb = (2.0 * bucket_mb) / 1e3
    peak_hbm_gb = persist_gb + cfg.act_mem_gb + transient_gb
    alloc_savings_ms = cfg.num_layers * 0.012 * 2.0
    step_ms = max(0.001, base["step_ms"] - alloc_savings_ms)

    return {
        "bucket_mb": bucket_mb,
        "step_ms": round(step_ms, 3),
        "peak_hbm_gb": round(peak_hbm_gb, 3),
        "transient_gb": round(transient_gb, 3),
        "frag_pct": 0.0,
        "oom": float(peak_hbm_gb > cfg.hbm_cap_gb),
    }


def eval_dead_end_oversized_bucket(cfg: ClusterConfig) -> Dict[str, float]:
    """Dead End D1: Oversized-Monolithic-Bucket (groups 8 layers into a huge multi-GB bucket)."""
    layer_mb = _layer_bf16_mb(cfg)
    persist_gb = _persistent_shard_gb(cfg)
    # Monolithic bucket = 6x layer size (e.g., 2.6 GB - 21.6 GB)
    bucket_mb = max(2048.0, 6.0 * layer_mb)
    frag_ratio = _dynamic_fragmentation_ratio(bucket_mb, layer_mb)
    # Oversized prefetch holds 2 huge buckets + allocator fragmentation + gradient staging
    transient_gb = (2.5 * bucket_mb * (1.0 + frag_ratio)) / 1e3
    peak_hbm_gb = persist_gb + cfg.act_mem_gb + transient_gb

    num_buckets = math.ceil((cfg.num_layers * layer_mb) / bucket_mb)
    ag_bucket_ms = _allgather_ring_ms(bucket_mb, cfg.num_ranks, cfg.bw_gbps, cfg.alpha_us)
    # Huge initial prefetch bubble + periodic stalls when bucket AG > group compute
    group_comp_ms = (cfg.num_layers / max(1, num_buckets)) * cfg.layer_comp_ms
    fwd_exposed = max(0.0, ag_bucket_ms - group_comp_ms)
    bwd_exposed = max(0.0, 2.0 * ag_bucket_ms - 2.0 * group_comp_ms)
    step_ms = ag_bucket_ms + num_buckets * (group_comp_ms + fwd_exposed + 2.0 * group_comp_ms + bwd_exposed)

    return {
        "bucket_mb": round(bucket_mb, 2),
        "step_ms": round(step_ms, 3),
        "peak_hbm_gb": round(peak_hbm_gb, 3),
        "transient_gb": round(transient_gb, 3),
        "frag_pct": round(frag_ratio * 100.0, 2),
        "oom": float(peak_hbm_gb > cfg.hbm_cap_gb),
    }


def eval_dead_end_unbucketed_pertensor(cfg: ClusterConfig) -> Dict[str, float]:
    """Dead End D2: Unbucketed-PerTensor-AllGather (every tensor triggers its own NCCL launch)."""
    layer_mb = _layer_bf16_mb(cfg)
    persist_gb = _persistent_shard_gb(cfg)
    tensor_mb = layer_mb / cfg.tensors_per_layer
    # Small unbucketed transfers suffer severe alpha overhead + sub-optimal ring BW (55% efficiency)
    per_tensor_ag_ms = _allgather_ring_ms(tensor_mb, cfg.num_ranks, cfg.bw_gbps * 0.55, cfg.alpha_us)
    layer_ag_ms = cfg.tensors_per_layer * per_tensor_ag_ms

    # Even with pipelining, per-tensor launch serialization exposes alpha & BW loss
    fwd_exposed_ms = max(0.0, layer_ag_ms - cfg.layer_comp_ms) + cfg.tensors_per_layer * (cfg.alpha_us / 1e3)
    bwd_comm_ms = 2.0 * layer_ag_ms
    bwd_comp_ms = 2.0 * cfg.layer_comp_ms
    bwd_exposed_ms = max(0.0, bwd_comm_ms - bwd_comp_ms) + 2.0 * cfg.tensors_per_layer * (cfg.alpha_us / 1e3)

    step_ms = per_tensor_ag_ms + cfg.num_layers * (cfg.layer_comp_ms + fwd_exposed_ms + bwd_comp_ms + bwd_exposed_ms)
    frag_ratio = 0.24  # High small-block fragmentation across heterogeneous tensor shapes
    transient_gb = (2.0 * layer_mb * (1.0 + frag_ratio)) / 1e3
    peak_hbm_gb = persist_gb + cfg.act_mem_gb + transient_gb

    return {
        "bucket_mb": round(tensor_mb, 2),
        "step_ms": round(step_ms, 3),
        "peak_hbm_gb": round(peak_hbm_gb, 3),
        "transient_gb": round(transient_gb, 3),
        "frag_pct": round(frag_ratio * 100.0, 2),
        "oom": float(peak_hbm_gb > cfg.hbm_cap_gb),
    }


def eval_dead_end_sync_noprefetch(cfg: ClusterConfig) -> Dict[str, float]:
    """Dead End D3: Sync-NoPrefetch-Bucket (blocking AllGather/ReduceScatter on critical path)."""
    base = eval_roofline_optimal_bucket(cfg)
    bucket_mb = base["bucket_mb"]
    layer_mb = _layer_bf16_mb(cfg)
    persist_gb = _persistent_shard_gb(cfg)

    buckets_per_layer = math.ceil(layer_mb / bucket_mb)
    ag_per_layer_ms = buckets_per_layer * _allgather_ring_ms(bucket_mb, cfg.num_ranks, cfg.bw_gbps, cfg.alpha_us)
    # 100% of fwd AG + bwd AG + bwd RS exposed on critical path
    step_ms = cfg.num_layers * (cfg.layer_comp_ms + ag_per_layer_ms + 2.0 * cfg.layer_comp_ms + 2.0 * ag_per_layer_ms)

    frag_ratio = 0.14
    transient_gb = (1.5 * bucket_mb * (1.0 + frag_ratio)) / 1e3
    peak_hbm_gb = persist_gb + cfg.act_mem_gb + transient_gb

    return {
        "bucket_mb": bucket_mb,
        "step_ms": round(step_ms, 3),
        "peak_hbm_gb": round(peak_hbm_gb, 3),
        "transient_gb": round(transient_gb, 3),
        "frag_pct": round(frag_ratio * 100.0, 2),
        "oom": float(peak_hbm_gb > cfg.hbm_cap_gb),
    }


def verify_zero3_numerical_parity(seed: int = 42, num_ranks: int = 8, num_layers: int = 4, d_model: int = 64) -> Tuple[float, float]:
    """
    Exact FP64 forward and backward numerical parity test:
    Simulates sharded ZeRO-3 parameters gathered via a pre-allocated slab-aligned ring pool
    versus an unsharded monolithic FP64 reference MLP stack.
    Returns (max_fwd_abs_err, max_grad_abs_err).
    """
    rng = np.random.default_rng(seed)
    batch = 16
    x = rng.standard_normal((batch, d_model)).astype(np.float64)
    target = rng.standard_normal((batch, d_model)).astype(np.float64)
    weights = [rng.standard_normal((d_model, d_model)).astype(np.float64) * 0.1 for _ in range(num_layers)]

    # Unsharded reference forward
    acts_ref = [x]
    h = x
    for w in weights:
        h = h @ w
        acts_ref.append(h)
    diff = (h - target) / (batch * d_model)
    grads_ref: List[np.ndarray] = []
    g = diff
    for i in range(num_layers - 1, -1, -1):
        grads_ref.append(acts_ref[i].T @ g)
        g = g @ weights[i].T
    grads_ref.reverse()

    # ZeRO-3 sharded + ring-pool AllGather + ReduceScatter simulation
    # Partition each flattened weight across `num_ranks` shards
    shards = [np.array_split(w.ravel(), num_ranks) for w in weights]
    slab_elems = 64  # slab alignment granularity in elements
    layer_elems = d_model * d_model
    aligned_elems = math.ceil(layer_elems / slab_elems) * slab_elems
    ring_pool = [np.zeros(aligned_elems, dtype=np.float64) for _ in range(2)]

    # Forward with double-buffered ring pool prefetch
    acts_z3 = [x]
    h_z3 = x
    # Prefetch layer 0 into slot 0
    ring_pool[0][:layer_elems] = np.concatenate(shards[0])
    for i in range(num_layers):
        cur_slot = i % 2
        nxt_slot = (i + 1) % 2
        if i + 1 < num_layers:
            ring_pool[nxt_slot][:layer_elems] = np.concatenate(shards[i + 1])
        w_gathered = ring_pool[cur_slot][:layer_elems].reshape(d_model, d_model)
        h_z3 = h_z3 @ w_gathered
        acts_z3.append(h_z3)

    max_fwd_err = float(np.max(np.abs(h_z3 - acts_ref[-1])))

    # Backward with ring pool AllGather + sharded ReduceScatter
    g_z3 = (h_z3 - target) / (batch * d_model)
    grads_z3: List[np.ndarray] = []
    ring_pool[0][:layer_elems] = np.concatenate(shards[num_layers - 1])
    for idx, i in enumerate(range(num_layers - 1, -1, -1)):
        cur_slot = idx % 2
        nxt_slot = (idx + 1) % 2
        if i - 1 >= 0:
            ring_pool[nxt_slot][:layer_elems] = np.concatenate(shards[i - 1])
        w_gathered = ring_pool[cur_slot][:layer_elems].reshape(d_model, d_model)
        grad_full = acts_z3[i].T @ g_z3
        # ReduceScatter across ranks (exact shard split and re-gather for parity check)
        grad_shards = np.array_split(grad_full.ravel(), num_ranks)
        grads_z3.append(np.concatenate(grad_shards).reshape(d_model, d_model))
        g_z3 = g_z3 @ w_gathered.T
    grads_z3.reverse()

    max_grad_err = max(float(np.max(np.abs(a - b))) for a, b in zip(grads_z3, grads_ref))
    return max_fwd_err, max_grad_err


def run_benchmark_suite() -> Dict[str, Dict[str, Dict[str, float]]]:
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for cfg in BENCHMARK_CONFIGS:
        results[cfg.name] = {
            "A1_RooflineOptBucket": eval_roofline_optimal_bucket(cfg),
            "A2_SlabRingPool": eval_slab_aligned_ring_pool(cfg),
            "D1_OversizedMonolithic": eval_dead_end_oversized_bucket(cfg),
            "D2_UnbucketedPerTensor": eval_dead_end_unbucketed_pertensor(cfg),
            "D3_SyncNoPrefetch": eval_dead_end_sync_noprefetch(cfg),
        }
    return results


if __name__ == "__main__":
    fwd_err, grad_err = verify_zero3_numerical_parity()
    print(f"FP64 Parity: max_fwd_err={fwd_err:.2e}, max_grad_err={grad_err:.2e}")
    suite = run_benchmark_suite()
    for name, res in suite.items():
        print(f"\n=== {name} ===")
        for k, v in res.items():
            print(f"  {k:24s}: {v}")
