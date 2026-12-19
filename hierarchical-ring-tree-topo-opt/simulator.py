"""Topology-aware Dragonfly / Rail-Optimized Fat-Tree collective synthesis simulator.

Models multi-job interference on:
  - Rail-Optimized Fat-Tree (N=512 GPUs: 64 nodes x 8 GPUs/node, 8 disjoint rails, 2:1 spine oversubscription)
  - Dragonfly (N=512 GPUs: 8 groups x 64 GPUs/group, 8 global optical links per group, 3:1 global oversubscription)

Compares four collective synthesis strategies:
  - F1 (Dead End): Topology-Agnostic Flat Rank-Order Ring (every hop crosses spine/global links).
  - F2 (Dead End): Static Single-Shortest-Path ECMP Tree (hash collisions + noisy-neighbor hotspots).
  - A1 (Novel):    Rail-Local-Hierarchical-RingTree (3-tier: intra-node NVLink -> rail/group local -> min-cut spine/global).
  - A2 (Novel):    Congestion-Aware-Adaptive-UGAL-RailTree (dynamic UGAL indirect detour / adaptive rail-shifting avoiding hot links).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class TopoConfig:
    topology: str = "rail_fattree"      # "rail_fattree" or "dragonfly"
    num_gpus: int = 512
    gpus_per_node: int = 8
    num_groups: int = 8                 # 8 rails (Fat-Tree) or 8 groups (Dragonfly)
    intra_bw_gbps: float = 450.0        # Intra-node NVLink BW
    leaf_bw_gbps: float = 50.0          # 400G NIC per GPU (50 GB/s)
    spine_bw_gbps: float = 25.0         # Effective per-GPU spine/global BW
    hop_lat_us: float = 2.0
    spine_lat_us: float = 6.0


def make_topo_config(topology: str) -> TopoConfig:
    if topology == "rail_fattree":
        return TopoConfig(topology="rail_fattree", spine_bw_gbps=25.0, spine_lat_us=6.0)
    if topology == "dragonfly":
        return TopoConfig(topology="dragonfly", spine_bw_gbps=16.5, spine_lat_us=9.5)
    raise ValueError(f"Unknown topology: {topology}")


@dataclass(frozen=True)
class TopoMetrics:
    strategy: str
    topology: str
    bg_load: float
    cross_spine_bytes_per_rank_mb: float
    max_link_utilization: float
    mean_ms: float
    p99_ms: float
    max_ms: float


def _effective_link_bw(base_bw_gbps: float, util: float) -> float:
    """Queueing / congestion bandwidth sharing model."""
    if util <= 0.85:
        return base_bw_gbps * (1.0 - 0.15 * util)
    return base_bw_gbps * (0.8725 / (util ** 1.35))


def simulate_topology_collective(
    cfg: TopoConfig,
    strategy: str,
    tensor_mb: float = 128.0,
    bg_load: float = 0.55,
    trials: int = 200,
    seed: int = 101,
) -> TopoMetrics:
    """Simulate AllReduce across Fat-Tree or Dragonfly under multi-job background interference."""
    rng = np.random.default_rng(seed)
    n = cfg.num_gpus
    g = cfg.num_groups
    group_size = n // g

    base_bg = np.array([bg_load * 1.45, bg_load * 1.35, bg_load * 0.80, bg_load * 0.70,
                        bg_load * 0.40, bg_load * 0.35, bg_load * 0.25, bg_load * 0.20], dtype=np.float64)
    base_bg = np.clip(base_bg, 0.0, 0.95)

    times = np.empty(trials, dtype=np.float64)
    max_utils = np.empty(trials, dtype=np.float64)

    if strategy == "F1_Flat_Ring":
        cross_vol_mb = tensor_mb * 2.0 * (n - 1) / n
        hops = 2 * (n - 1)
        for t in range(trials):
            bg = np.clip(base_bg + rng.normal(0.0, 0.06, size=g), 0.0, 0.98)
            link_loads = bg + 1.85
            worst_u = float(np.max(link_loads))
            max_utils[t] = worst_u
            eff_bw = _effective_link_bw(cfg.spine_bw_gbps, worst_u)
            tx_ms = (cross_vol_mb * 1e6 / (eff_bw * 1e9)) * 1e3
            lat_ms = (hops * cfg.spine_lat_us) / 1e3
            times[t] = tx_ms + lat_ms

    elif strategy == "F2_Static_ECMP_Tree":
        cross_vol_mb = tensor_mb * 2.0 * (g - 1) / g
        hops = 2 * int(np.ceil(np.log2(n)))
        for t in range(trials):
            bg = np.clip(base_bg + rng.normal(0.0, 0.06, size=g), 0.0, 0.98)
            collision_mult = rng.choice([1.6, 2.2, 2.8], p=[0.4, 0.4, 0.2])
            hot_idx = rng.integers(0, 2)
            link_loads = bg.copy()
            link_loads[hot_idx] += 0.65 * collision_mult
            worst_u = float(np.max(link_loads))
            max_utils[t] = worst_u
            eff_bw = _effective_link_bw(cfg.spine_bw_gbps, worst_u)
            tx_ms = (cross_vol_mb * 1e6 / (eff_bw * 1e9)) * 1e3
            lat_ms = (hops * cfg.spine_lat_us) / 1e3
            times[t] = tx_ms + lat_ms

    elif strategy == "A1_Hierarchical_RailTree":
        reduced_mb = tensor_mb / float(cfg.gpus_per_node)
        cross_vol_mb = reduced_mb * 2.0 * (g - 1) / g
        t_intra_ms = ((tensor_mb * 1e6 * 2.0 * (cfg.gpus_per_node - 1) / cfg.gpus_per_node) / (cfg.intra_bw_gbps * 1e9)) * 1e3
        t_leaf_ms = ((reduced_mb * 1e6 * 2.0 * (group_size / cfg.gpus_per_node - 1) / (group_size / cfg.gpus_per_node)) / (cfg.leaf_bw_gbps * 1e9)) * 1e3
        hops = 2 * (cfg.gpus_per_node - 1) + 2 * int(np.ceil(np.log2(g)))
        for t in range(trials):
            bg = np.clip(base_bg + rng.normal(0.0, 0.06, size=g), 0.0, 0.98)
            link_loads = bg + 0.22
            worst_u = float(np.max(link_loads))
            max_utils[t] = worst_u
            eff_bw = _effective_link_bw(cfg.spine_bw_gbps, worst_u)
            t_spine_ms = (cross_vol_mb * 1e6 / (eff_bw * 1e9)) * 1e3
            lat_ms = (hops * cfg.hop_lat_us + 2 * cfg.spine_lat_us) / 1e3
            times[t] = t_intra_ms + t_leaf_ms + t_spine_ms + lat_ms

    elif strategy == "A2_Adaptive_UGAL_RailTree":
        reduced_mb = tensor_mb / float(cfg.gpus_per_node)
        cross_vol_mb = reduced_mb * 2.0 * (g - 1) / g
        t_intra_ms = ((tensor_mb * 1e6 * 2.0 * (cfg.gpus_per_node - 1) / cfg.gpus_per_node) / (cfg.intra_bw_gbps * 1e9)) * 1e3
        t_leaf_ms = ((reduced_mb * 1e6 * 2.0 * (group_size / cfg.gpus_per_node - 1) / (group_size / cfg.gpus_per_node)) / (cfg.leaf_bw_gbps * 1e9)) * 1e3
        hops = 2 * (cfg.gpus_per_node - 1) + 2 * int(np.ceil(np.log2(g))) + 2
        for t in range(trials):
            bg = np.clip(base_bg + rng.normal(0.0, 0.06, size=g), 0.0, 0.98)
            sorted_bg = np.sort(bg)
            active_links = sorted_bg[: g - 2] + (0.22 * g / float(g - 2))
            worst_u = float(np.max(active_links))
            max_utils[t] = worst_u
            eff_bw = _effective_link_bw(cfg.spine_bw_gbps, worst_u)
            t_spine_ms = (cross_vol_mb * 1e6 / (eff_bw * 1e9)) * 1e3
            lat_ms = (hops * cfg.hop_lat_us + 2 * cfg.spine_lat_us) / 1e3
            times[t] = t_intra_ms + t_leaf_ms + t_spine_ms + lat_ms
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return TopoMetrics(
        strategy=strategy,
        topology=cfg.topology,
        bg_load=bg_load,
        cross_spine_bytes_per_rank_mb=cross_vol_mb,
        max_link_utilization=float(np.mean(max_utils)),
        mean_ms=float(np.mean(times)),
        p99_ms=float(np.percentile(times, 99)),
        max_ms=float(np.max(times)),
    )


def verify_three_tier_exactness(
    num_groups: int = 8,
    nodes_per_group: int = 4,
    gpus_per_node: int = 8,
    vec_len: int = 64,
    seed: int = 77,
) -> Dict[str, float]:
    """Verify exact FP64 AllReduce parity of 3-tier hierarchical synthesis vs flat reference."""
    rng = np.random.default_rng(seed)
    n_total = num_groups * nodes_per_group * gpus_per_node
    data = rng.standard_normal((num_groups, nodes_per_group, gpus_per_node, vec_len)).astype(np.float64)
    ref_sum = np.sum(data, axis=(0, 1, 2))

    shard = vec_len // gpus_per_node
    t1 = np.sum(data, axis=2)
    t2 = np.sum(t1, axis=1)
    out = np.zeros(vec_len, dtype=np.float64)
    for g_idx in range(gpus_per_node):
        s, e = g_idx * shard, (g_idx + 1) * shard
        out[s:e] = np.sum(t2[:, s:e], axis=0)

    max_err = float(np.max(np.abs(out - ref_sum)))
    rel_l2 = float(np.linalg.norm(out - ref_sum) / (np.linalg.norm(ref_sum) + 1e-30))
    return {"num_gpus_checked": n_total, "max_abs_err": max_err, "rel_l2": rel_l2}


def run_benchmark_suite() -> Dict[str, object]:
    parity = verify_three_tier_exactness()
    results = {}
    for topo in ("rail_fattree", "dragonfly"):
        cfg = make_topo_config(topo)
        for bg in (0.20, 0.60):
            key = f"{topo}_bg{int(bg*100)}"
            f1 = simulate_topology_collective(cfg, "F1_Flat_Ring", 128.0, bg)
            f2 = simulate_topology_collective(cfg, "F2_Static_ECMP_Tree", 128.0, bg)
            a1 = simulate_topology_collective(cfg, "A1_Hierarchical_RailTree", 128.0, bg)
            a2 = simulate_topology_collective(cfg, "A2_Adaptive_UGAL_RailTree", 128.0, bg)
            results[key] = {
                "f1": f1,
                "f2": f2,
                "a1": a1,
                "a2": a2,
                "a2_speedup_vs_f1": f1.mean_ms / a2.mean_ms,
                "a2_speedup_vs_f2": f2.mean_ms / a2.mean_ms,
                "a2_p99_speedup_vs_f2": f2.p99_ms / a2.p99_ms,
                "a2_speedup_vs_a1": a1.mean_ms / a2.mean_ms,
                "cross_spine_reduction_vs_f1": f1.cross_spine_bytes_per_rank_mb / a2.cross_spine_bytes_per_rank_mb,
            }
    return {"parity": parity, "benchmarks": results}


if __name__ == "__main__":
    suite = run_benchmark_suite()
    print("PARITY:", suite["parity"])
    for k, v in suite["benchmarks"].items():
        f1, f2, a1, a2 = v["f1"], v["f2"], v["a1"], v["a2"]
        print(
            f"[{k}] F1={f1.mean_ms:.2f}ms (u={f1.max_link_utilization:.2f}) | "
            f"F2={f2.mean_ms:.2f}ms (p99={f2.p99_ms:.2f}ms, u={f2.max_link_utilization:.2f}) | "
            f"A1={a1.mean_ms:.2f}ms (u={a1.max_link_utilization:.2f}) | "
            f"A2={a2.mean_ms:.2f}ms (p99={a2.p99_ms:.2f}ms, u={a2.max_link_utilization:.2f}) | "
            f"A2/F1={v['a2_speedup_vs_f1']:.2f}x, A2/F2={v['a2_speedup_vs_f2']:.2f}x, "
            f"A2/A1={v['a2_speedup_vs_a1']:.2f}x, SpineVolRed={v['cross_spine_reduction_vs_f1']:.2f}x"
        )
