"""Deterministic simulator & exact FP64 gradient-averaging reference for
`hierarchical-fsdp-hybrid-shard-opt/`.

Models a 1024-GPU cluster with 3 hierarchical bandwidth tiers (intra-node NVLink,
intra-rack NVSwitch/ToR IB, and an 8x cross-rack WAN/spine cliff) training a 70B model
(4096 tokens/GPU micro-step -> 4915.2 ms fwd+bwd compute at 350 sustained TFLOP/s):
  - Novel Algorithm 1: Exact-HSDP-Cliff-Optimizer (Exact Divisor DP Finding Rack-Aligned S*=64, R*=16)
  - Novel Algorithm 2: Overlapped-HSDP-Bucket-AR (Rack-Aligned HSDP + 16-Bucket Async WAN AllReduce Overlap)
  - Falsified Baseline F1: Flat-Global-FSDP (S=1024, R=1 Sharding Across the Cross-Rack WAN Cliff)
  - Falsified Baseline F2: Pure-DDP-and-NodeOnly-HSDP (S=1 Pure DDP / S=8 Node-Only OOM & WAN Blowup)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class HSDPClusterConfig:
    """1024-GPU hierarchical cluster with rack-scale bandwidth cliffs."""

    total_gpus: int = 1024
    gpus_per_node: int = 8
    gpus_per_rack: int = 64
    bw_node_gbps: float = 900.0      # Intra-node NVLink-5 (GB/s)
    bw_rack_gbps: float = 100.0      # Intra-rack ToR/NVSwitch IB (GB/s)
    bw_wan_gbps: float = 12.5        # Cross-rack spine / WAN cliff (8x cliff vs rack)
    model_params_b: float = 70.0     # 70B parameter model
    bytes_per_param_state: int = 16  # 2B BF16 param + 2B grad + 12B FP32 Adam states
    comm_dtype_bytes: int = 2        # BF16 AllGather / ReduceScatter / AllReduce
    hbm_capacity_gb: float = 80.0    # 80 GB HBM per GPU
    activation_mem_gb: float = 24.0  # Reserved for activations/workspace -> 56 GB for model states
    compute_step_ms: float = 4915.2  # 6 * 70B * 4096 tokens / 350 TFLOP/s = 4915.2 ms
    num_buckets: int = 16            # Gradient buckets for overlapped WAN AllReduce


def tier_bandwidth_gbps(group_size: int, cfg: HSDPClusterConfig) -> float:
    """Effective ring bandwidth for a collective spanning `group_size` GPUs."""
    if group_size <= 1:
        return float("inf")
    if group_size <= cfg.gpus_per_node:
        return cfg.bw_node_gbps
    if group_size <= cfg.gpus_per_rack:
        return cfg.bw_rack_gbps
    return cfg.bw_wan_gbps


def evaluate_hsdp_factorization(
    shard_size: int, cfg: HSDPClusterConfig, overlapped_buckets: int = 1
) -> Dict[str, float]:
    """Evaluate memory feasibility, WAN traffic, and step time for HSDP (S, R = N/S)."""
    assert cfg.total_gpus % shard_size == 0
    replica_count = cfg.total_gpus // shard_size
    param_bytes = cfg.model_params_b * 1e9 * cfg.comm_dtype_bytes
    state_bytes_per_gpu = (cfg.model_params_b * 1e9 * cfg.bytes_per_param_state) / shard_size
    state_gb = state_bytes_per_gpu / 1e9
    avail_gb = cfg.hbm_capacity_gb - cfg.activation_mem_gb
    feasible = state_gb <= avail_gb

    # Intra-shard FSDP: 2x AllGather (fwd + bwd) + 1x ReduceScatter (bwd) = 3x ((S-1)/S) * param_bytes
    if shard_size > 1:
        bw_shard = tier_bandwidth_gbps(shard_size, cfg)
        fsdp_vol_bytes = 3.0 * ((shard_size - 1.0) / shard_size) * param_bytes
        t_fsdp_ms = (fsdp_vol_bytes / (bw_shard * 1e9)) * 1e3
    else:
        fsdp_vol_bytes = 0.0
        t_fsdp_ms = 0.0

    # Inter-replica AllReduce: each GPU only AllReduces its (1/S) shard across R replicas!
    # Ring AllReduce moves 2 * ((R-1)/R) * (param_bytes / S) per GPU.
    if replica_count > 1:
        bw_replica = cfg.bw_wan_gbps if cfg.total_gpus > cfg.gpus_per_rack else cfg.bw_rack_gbps
        ar_vol_bytes = 2.0 * ((replica_count - 1.0) / replica_count) * (param_bytes / shard_size)
        t_ar_ms = (ar_vol_bytes / (bw_replica * 1e9)) * 1e3
    else:
        ar_vol_bytes = 0.0
        t_ar_ms = 0.0

    # Total cross-rack WAN bytes per GPU
    wan_bytes = 0.0
    if shard_size > cfg.gpus_per_rack:
        wan_bytes += fsdp_vol_bytes
    if replica_count > 1 and cfg.total_gpus > cfg.gpus_per_rack:
        wan_bytes += ar_vol_bytes

    # Step time model:
    # Intra-shard FSDP prefetches/reduces layer-by-layer across 90% of compute window.
    # Without bucketing (overlapped_buckets=1), inter-replica WAN AR runs synchronously at step end.
    # With B buckets (overlapped_buckets > 1), (B-1)/B of WAN AR overlaps with backward compute,
    # leaving only the final 1/B tail bucket drain.
    t_fsdp_exposed = max(0.0, t_fsdp_ms - 0.90 * cfg.compute_step_ms)
    if overlapped_buckets <= 1:
        t_ar_exposed = t_ar_ms
    else:
        b = float(overlapped_buckets)
        bwd_overlap_window = max(0.0, 0.60 * cfg.compute_step_ms - t_fsdp_exposed)
        t_ar_overlapped = ((b - 1.0) / b) * t_ar_ms
        t_ar_drain = (1.0 / b) * t_ar_ms
        t_ar_exposed = max(0.0, t_ar_overlapped - bwd_overlap_window) + t_ar_drain

    step_ms = cfg.compute_step_ms + t_fsdp_exposed + t_ar_exposed
    return {
        "shard_size": float(shard_size),
        "replica_count": float(replica_count),
        "feasible": 1.0 if feasible else 0.0,
        "state_gb": state_gb,
        "avail_gb": avail_gb,
        "t_fsdp_ms": t_fsdp_ms,
        "t_ar_ms": t_ar_ms,
        "total_comm_ms": t_fsdp_ms + t_ar_ms,
        "wan_gb_per_gpu": wan_bytes / 1e9,
        "exposed_comm_ms": t_fsdp_exposed + t_ar_exposed,
        "step_ms": step_ms,
    }


def optimize_exact_hsdp(
    cfg: HSDPClusterConfig, overlapped_buckets: int = 1
) -> Tuple[int, Dict[str, float], List[Dict[str, float]]]:
    """Novel Algorithm 1 & 2: Exact Divisor Optimizer for HSDP under rack-scale bandwidth cliffs."""
    divisors = [s for s in range(1, cfg.total_gpus + 1) if cfg.total_gpus % s == 0]
    all_evals = [evaluate_hsdp_factorization(s, cfg, overlapped_buckets=overlapped_buckets) for s in divisors]
    feasible_evals = [e for e in all_evals if e["feasible"] > 0.5]
    best = min(feasible_evals, key=lambda e: (e["step_ms"], e["wan_gb_per_gpu"]))
    return int(best["shard_size"]), best, all_evals


def exact_hsdp_gradient_parity_fp64(
    num_gpus: int = 16, shard_size: int = 4, param_dim: int = 256, seed: int = 42
) -> float:
    """Verify exact FP64 gradient-averaging equivalence between global DDP/FSDP and HSDP (S, R)."""
    assert num_gpus % shard_size == 0
    assert param_dim % shard_size == 0
    r_count = num_gpus // shard_size
    rng = np.random.default_rng(seed)
    grads = rng.standard_normal((num_gpus, param_dim))

    ref_mean = np.mean(grads, axis=0)
    g_rs = grads.reshape(r_count, shard_size, param_dim)
    shard_len = param_dim // shard_size

    rs_out = np.zeros((r_count, shard_size, shard_len), dtype=np.float64)
    for r in range(r_count):
        for s in range(shard_size):
            c0, c1 = s * shard_len, (s + 1) * shard_len
            rs_out[r, s, :] = np.sum(g_rs[r, :, c0:c1], axis=0)

    ar_out = np.sum(rs_out, axis=0) / float(num_gpus)
    hsdp_mean = ar_out.reshape(param_dim)
    return float(np.linalg.norm(hsdp_mean - ref_mean) / np.linalg.norm(ref_mean))


def run_benchmark_suite(seed: int = 42) -> Dict[str, object]:
    cfg = HSDPClusterConfig()
    s_opt_c1, c1, _ = optimize_exact_hsdp(cfg, overlapped_buckets=1)
    s_opt_c2, c2, _ = optimize_exact_hsdp(cfg, overlapped_buckets=cfg.num_buckets)
    f1_flat = evaluate_hsdp_factorization(cfg.total_gpus, cfg, overlapped_buckets=1)
    f2_ddp = evaluate_hsdp_factorization(1, cfg, overlapped_buckets=1)
    f2_node = evaluate_hsdp_factorization(cfg.gpus_per_node, cfg, overlapped_buckets=1)
    rel_l2 = exact_hsdp_gradient_parity_fp64(seed=seed)

    return {
        "config": cfg,
        "s_opt_c1": s_opt_c1,
        "s_opt_c2": s_opt_c2,
        "c1_exact_hsdp": c1,
        "c2_bucket_hsdp": c2,
        "f1_flat_fsdp": f1_flat,
        "f2_pure_ddp": f2_ddp,
        "f2_node_only": f2_node,
        "rel_l2_grad": rel_l2,
    }


if __name__ == "__main__":
    res = run_benchmark_suite()
    print(f"F1 Flat-FSDP (S=1024):   step={res['f1_flat_fsdp']['step_ms']:.2f} ms, comm={res['f1_flat_fsdp']['total_comm_ms']:.2f} ms, WAN={res['f1_flat_fsdp']['wan_gb_per_gpu']:.2f} GB")
    print(f"F2 Pure-DDP (S=1):       feasible={bool(res['f2_pure_ddp']['feasible'])}, state={res['f2_pure_ddp']['state_gb']:.1f} GB / {res['f2_pure_ddp']['avail_gb']:.1f} GB")
    print(f"F2 Node-Only (S=8):      feasible={bool(res['f2_node_only']['feasible'])}, state={res['f2_node_only']['state_gb']:.1f} GB / {res['f2_node_only']['avail_gb']:.1f} GB, WAN={res['f2_node_only']['wan_gb_per_gpu']:.2f} GB")
    print(f"C1 Exact-HSDP (S*={res['s_opt_c1']}):   step={res['c1_exact_hsdp']['step_ms']:.2f} ms, exposed={res['c1_exact_hsdp']['exposed_comm_ms']:.2f} ms, WAN={res['c1_exact_hsdp']['wan_gb_per_gpu']:.2f} GB")
    print(f"C2 Bucket-HSDP (S*={res['s_opt_c2']}):  step={res['c2_bucket_hsdp']['step_ms']:.2f} ms, exposed={res['c2_bucket_hsdp']['exposed_comm_ms']:.2f} ms, WAN={res['c2_bucket_hsdp']['wan_gb_per_gpu']:.2f} GB")
    print(f"FP64 Gradient Parity:    relL2={res['rel_l2_grad']:.3e}")
