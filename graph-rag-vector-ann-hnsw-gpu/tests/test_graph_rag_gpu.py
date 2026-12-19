"""Unit and parity tests for graph-rag-vector-ann-hnsw-gpu."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    build_zipfian_csr_graph,
    exact_2hop_bfs,
    functional_ivf_pq_recall_check,
    run_benchmark_suite,
    warp_cooperative_bitset_2hop,
)


def test_warp_bitset_2hop_matches_exact_bfs_with_zero_missed_nodes() -> None:
    g = build_zipfian_csr_graph(num_nodes=1024, seed=7)
    for seeds in ([0, 1, 50], [100, 250, 500], [50, 150, 300, 750]):
        ref = exact_2hop_bfs(g, seeds)
        gpu = warp_cooperative_bitset_2hop(g, seeds)
        assert ref == gpu


def test_functional_ivf_pq_rescore_achieves_high_recall() -> None:
    r10 = functional_ivf_pq_recall_check(seed=42)
    assert r10 >= 0.90


def test_fused_graphrag_fits_single_h100_and_meets_2ms_sla() -> None:
    res = run_benchmark_suite(seed=42)
    r = res["Fused-Warp-CSR-2Hop-GraphRAG"]
    assert r.fits_single_h100 is True
    assert r.hbm_gb_at_1b <= 80.0
    assert r.p99_total_ms < 2.0
    assert r.meets_2ms_sla is True


def test_fp16_uncompressed_hnsw_ooms_single_h100() -> None:
    res = run_benchmark_suite(seed=42)
    d1 = res["FP16-Uncompressed-HNSW-GPU"]
    assert d1.fits_single_h100 is False
    assert d1.hbm_gb_at_1b > 1500.0


def test_cpu_and_divergent_gpu_baselines_violate_2ms_sla() -> None:
    res = run_benchmark_suite(seed=42)
    assert res["CPU-HNSW-Plus-PCIe-GraphDB"].p99_total_ms > 20.0
    assert res["Unfused-Warp-Divergent-2Hop-BFS"].p99_total_ms > 6.0
