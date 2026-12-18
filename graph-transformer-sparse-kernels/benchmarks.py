"""Reproducible benchmark runner for graph-transformer-sparse-kernels."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
import sys
import numpy as np

# Ensure local imports work regardless of CWD
_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from graphs import (
    GraphSpec,
    make_citation_sbm_graph,
    make_molecular_3d_graph,
    make_powerlaw_community_graph,
    make_random_er_graph,
)
from hardware_model import (
    B200_SXM,
    H100_SXM5,
    dense_vs_sparse_memory_scaling,
    million_node_hub_imbalance_scaling,
    roofline_fused_attention_hbm,
    roofline_spmm_comparison,
    simulate_coo_atomic_contention,
    simulate_l2_gather_cache,
    simulate_warp_balance_hubsplit,
    simulate_warp_balance_raw_csr,
)
from kernels import (
    FusedGraphTCAttn,
    HubSplitBSRGraphTC,
    csr_sddmm_softmax_spmm_ref,
    csr_spmm_ref,
)
from reordering import analyze_bsr_blocks


def benchmark_single_graph(
    spec: GraphSpec,
    feature_dim: int = 32,
    roofline_feature_dim: int = 128,
    density_gate_min_nnz: int = 16,
    hub_threshold: int = 128,
    split_chunk_size: int = 64,
    seed: int = 1234,
) -> dict:
    """Run full exactness parity, BSR density, L2 cache, warp balance, and H100/B200 roofline."""
    rng = np.random.default_rng(seed)
    n = spec.num_nodes

    # 1. Naive Random-Order 16x8 BSR analysis (Dead End 1)
    raw_bsr_stats = analyze_bsr_blocks(
        spec.csr, block_r=16, block_c=8, density_gate_min_nnz=density_gate_min_nnz
    )

    # 2. Build HubSplit-BSR-GraphTC (Algorithm 1)
    kernel = HubSplitBSRGraphTC.build(
        spec.csr,
        block_r=16,
        block_c=8,
        density_gate_min_nnz=density_gate_min_nnz,
        hub_threshold=hub_threshold,
        split_chunk_size=split_chunk_size,
    )

    # 3. Exact FP64 SpMM parity test
    x = rng.standard_normal((n, feature_dim), dtype=np.float64)
    y_ref = csr_spmm_ref(spec.csr, x)
    y_hs = kernel.spmm(x)
    spmm_max_abs_err = float(np.max(np.abs(y_ref - y_hs)))
    spmm_rel_l2_err = float(np.linalg.norm(y_ref - y_hs) / max(np.linalg.norm(y_ref), 1e-15))

    # 4. Exact FP64 Fused SDDMM-Softmax-SpMM parity test (Algorithm 2)
    q = rng.standard_normal((n, feature_dim), dtype=np.float64)
    k = rng.standard_normal((n, feature_dim), dtype=np.float64)
    v = rng.standard_normal((n, feature_dim), dtype=np.float64)
    attn_ref = csr_sddmm_softmax_spmm_ref(spec.csr, q, k, v)
    fused_attn = FusedGraphTCAttn(kernel)
    attn_fused = fused_attn.forward(q, k, v)
    attn_max_abs_err = float(np.max(np.abs(attn_ref - attn_fused)))
    attn_rel_l2_err = float(
        np.linalg.norm(attn_ref - attn_fused) / max(np.linalg.norm(attn_ref), 1e-15)
    )

    # 5. Empirical LRU L2 cache hit-rate simulation (raw order vs Hub-Aware RCM order)
    cache_raw = simulate_l2_gather_cache(spec.csr, cache_capacity_nodes=128)
    cache_reordered = simulate_l2_gather_cache(kernel.a_perm, cache_capacity_nodes=128)

    # 6. Warp load balance & COO atomic contention
    warp_raw = simulate_warp_balance_raw_csr(spec.csr, num_warps=1024)
    warp_hs = simulate_warp_balance_hubsplit(
        kernel.a_perm, split_chunk_size=split_chunk_size, num_warps=1024
    )
    coo_contention = simulate_coo_atomic_contention(spec.csr, warps_in_flight=1024)

    # 7. H100-SXM5 & B200-SXM Roofline SpMM comparison
    roof_h100 = roofline_spmm_comparison(
        spec.csr,
        raw_bsr_stats,
        kernel.stats,
        cache_raw,
        cache_reordered,
        warp_raw,
        warp_hs,
        feature_dim=roofline_feature_dim,
        gpu=H100_SXM5,
    )
    roof_b200 = roofline_spmm_comparison(
        spec.csr,
        raw_bsr_stats,
        kernel.stats,
        cache_raw,
        cache_reordered,
        warp_raw,
        warp_hs,
        feature_dim=roofline_feature_dim,
        gpu=B200_SXM,
    )

    # 8. Fused attention HBM traffic reduction
    fused_hbm = roofline_fused_attention_hbm(
        num_nodes=n,
        num_edges=spec.num_edges,
        bsr_stats=kernel.stats,
        feature_dim=roofline_feature_dim,
        num_heads=8,
        gpu=H100_SXM5,
    )

    return {
        "graph": {
            "name": spec.name,
            "num_nodes": spec.num_nodes,
            "num_edges": spec.num_edges,
            "avg_degree": spec.avg_degree,
            "max_degree": spec.max_degree,
            "degree_p99": spec.degree_p99,
        },
        "parity": {
            "spmm_max_abs_err": spmm_max_abs_err,
            "spmm_rel_l2_err": spmm_rel_l2_err,
            "fused_attn_max_abs_err": attn_max_abs_err,
            "fused_attn_rel_l2_err": attn_rel_l2_err,
        },
        "raw_bsr_stats": asdict(raw_bsr_stats),
        "hubsplit_bsr_stats": asdict(kernel.stats),
        "l2_cache": {
            "raw": asdict(cache_raw),
            "reordered": asdict(cache_reordered),
            "hbm_gather_reduction_x": cache_raw.hbm_traffic_factor
            / max(cache_reordered.hbm_traffic_factor, 1e-9),
        },
        "warp_balance": {
            "raw_csr": asdict(warp_raw),
            "hubsplit": asdict(warp_hs),
            "coo_atomic_contention": coo_contention,
        },
        "roofline_h100": {k: asdict(v) for k, v in roof_h100.items()},
        "roofline_b200": {k: asdict(v) for k, v in roof_b200.items()},
        "fused_attention_hbm": fused_hbm,
    }


def run_all_benchmarks() -> dict:
    specs = [
        make_powerlaw_community_graph(seed=42),
        make_citation_sbm_graph(seed=101),
        make_molecular_3d_graph(seed=202),
        make_random_er_graph(seed=303),
    ]
    graph_results = {s.name: benchmark_single_graph(s) for s in specs}
    memory_scaling = dense_vs_sparse_memory_scaling()
    million_node_hubs = million_node_hub_imbalance_scaling()
    return {
        "hardware": {
            "h100_bsr_compute_crossover_density": H100_SXM5.bsr_compute_crossover_density,
            "b200_bsr_compute_crossover_density": B200_SXM.bsr_compute_crossover_density,
            "h100_tc_to_simt_ratio": H100_SXM5.tc_to_simt_ratio,
            "b200_tc_to_simt_ratio": B200_SXM.tc_to_simt_ratio,
        },
        "graphs": graph_results,
        "memory_scaling": memory_scaling,
        "million_node_hub_scaling": million_node_hubs,
    }


if __name__ == "__main__":
    res = run_all_benchmarks()
    out_path = os.path.join(_DIR, "benchmark_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=== Graph Transformer Sparse Kernels Benchmark Summary ===")
    for name, g in res["graphs"].items():
        raw = g["raw_bsr_stats"]
        hs = g["hubsplit_bsr_stats"]
        h100 = g["roofline_h100"]
        b200 = g["roofline_b200"]
        l2 = g["l2_cache"]
        wb = g["warp_balance"]
        print(
            f"\n[{name}] N={g['graph']['num_nodes']}, E={g['graph']['num_edges']}, "
            f"avg_d={g['graph']['avg_degree']:.1f}, max_d={g['graph']['max_degree']}"
        )
        print(
            f"  Parity: SpMM max_err={g['parity']['spmm_max_abs_err']:.2e}, "
            f"FusedAttn max_err={g['parity']['fused_attn_max_abs_err']:.2e}"
        )
        print(
            f"  Naive BSR (random): density={raw['mean_block_density']*100:.2f}%, "
            f"zero_fill_inflation={raw['zero_fill_inflation']:.2f}x"
        )
        print(
            f"  HubSplit-BSR-GraphTC: kept_density={hs['bsr_kept_density']*100:.2f}%, "
            f"bsr_edge_cov={hs['bsr_edge_coverage']*100:.1f}%, "
            f"bw_p95: {raw['bandwidth_p95']:.0f} -> {hs['bandwidth_p95']:.0f}"
        )
        print(
            f"  L2 hit rate: {l2['raw']['hit_rate']*100:.1f}% -> {l2['reordered']['hit_rate']*100:.1f}% "
            f"(HBM gather reduction {l2['hbm_gather_reduction_x']:.2f}x)"
        )
        print(
            f"  Warp efficiency: raw_csr={wb['raw_csr']['warp_efficiency']*100:.1f}% -> "
            f"hubsplit={wb['hubsplit']['warp_efficiency']*100:.1f}%"
        )
        print(
            f"  H100 SpMM speedup vs raw CSR: HubSplit={h100['hubsplit_bsr_graphtc']['speedup_vs_raw_csr']:.2f}x, "
            f"NaiveBSR={h100['naive_bsr_random']['speedup_vs_raw_csr']:.2f}x, "
            f"COO={h100['unsorted_coo_atomics']['speedup_vs_raw_csr']:.2f}x"
        )
        print(
            f"  B200 SpMM speedup vs raw CSR: HubSplit={b200['hubsplit_bsr_graphtc']['speedup_vs_raw_csr']:.2f}x"
        )
        print(
            f"  FusedAttn HBM reduction: {g['fused_attention_hbm']['total_hbm_reduction_x']:.2f}x "
            f"(edge HBM eliminated: {g['fused_attention_hbm']['edge_hbm_eliminated_pct']:.0f}%)"
        )
    print("\n[Million-Node Hub Scaling] N=1M, avg_d=16, d_max=10000:")
    m = res["million_node_hub_scaling"]
    print(
        f"  Raw CSR warp_eff={m['raw_csr_warp_efficiency']*100:.1f}% vs "
        f"HubSplit warp_eff={m['hubsplit_warp_efficiency']*100:.1f}% "
        f"(makespan reduction {m['makespan_reduction_x']:.2f}x)"
    )
    print("\n[Dense O(N^2) vs Sparse O(E) Memory Wall (H=8, D=128, avg_d=24)]")
    for row in res["memory_scaling"]:
        print(
            f"  N={row['num_nodes']:>10,d}: dense={row['dense_attn_gb']:>10.2f} GB, "
            f"sparse={row['sparse_graphtc_gb']:>6.3f} GB, "
            f"ratio={row['memory_reduction_x']:>9.1f}x, OOM_H100={row['oom_h100_80gb']}"
        )
