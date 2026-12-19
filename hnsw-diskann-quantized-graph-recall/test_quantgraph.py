"""Pytest test suite for QuantGraph-DiskANN (efSearch vs SSD I/O Pareto)."""

from __future__ import annotations

import sim


def test_determinism_identical_runs() -> None:
    """Repeated benchmark runs with the same seed must produce bit-identical metrics."""
    assert sim.run_benchmark_suite(seed=42) == sim.run_benchmark_suite(seed=42)


def test_100m_ram_feasibility_vs_fp32_hnsw_oom() -> None:
    """At 100M 1024-dim vectors, FP32 HNSW OOMs (>256 GB) while QuantGraph-DiskANN fits in 25.6 GB."""
    res = sim.run_benchmark_suite(seed=42)
    assert not res["full_fp32_hnsw"].ram_feasible_100m
    assert res["full_fp32_hnsw"].ram_gb_at_100m > 400.0
    assert res["quantgraph_diskann"].ram_feasible_100m
    assert res["quantgraph_diskann"].ram_gb_at_100m <= 30.0
    assert res["full_fp32_hnsw"].ram_gb_at_100m / res["quantgraph_diskann"].ram_gb_at_100m >= 16.0


def test_quantgraph_meets_sla_and_crushes_sync_diskann() -> None:
    """QuantGraph-DiskANN must hit >=0.90 Recall@10 with >14x lower latency and >18x fewer I/O rounds."""
    res = sim.run_benchmark_suite(seed=42)
    qg = res["quantgraph_diskann"]
    sync = res["naive_sync_diskann"]

    assert qg.recall_at_10 >= 0.90
    assert qg.mean_latency_ms < 0.70
    assert sync.mean_latency_ms / qg.mean_latency_ms > 14.0
    assert sync.mean_io_rounds / qg.mean_io_rounds > 18.0


def test_recall_per_ms_pareto_dominance_over_feasible_high_recall() -> None:
    """Among memory-feasible methods meeting Recall@10 >= 0.90, QuantGraph-DiskANN maximizes Recall@10/ms."""
    res = sim.run_benchmark_suite(seed=42)
    qg = res["quantgraph_diskann"]
    sync = res["naive_sync_diskann"]
    wide = res["overwide_beam_diskann"]

    assert qg.recall_per_ms > sync.recall_per_ms * 14.0
    assert qg.recall_per_ms > wide.recall_per_ms * 1.8


def test_rerank_shortlist_recall_monotonicity() -> None:
    """Increasing exact-rerank shortlist L_rerank in [0, 16, 32, 48, 80] must monotonically raise Recall@10."""
    sweep = sim.run_rerank_monotonicity_sweep(seed=42)
    recalls = [m.recall_at_10 for m in sweep]
    for i in range(len(recalls) - 1):
        assert recalls[i] <= recalls[i + 1], f"Non-monotone recall at idx {i}: {recalls}"
    assert recalls[-1] - recalls[0] > 0.35


def test_no_rerank_pq_graveyard_recall_collapse() -> None:
    """No-Rerank PQ fails production Recall@10 SLA (<0.60) due to 2-bit quantization distortion."""
    res = sim.run_benchmark_suite(seed=42)
    pq = res["no_rerank_pq"]
    assert pq.mean_io_rounds == 0.0
    assert pq.recall_at_10 < 0.60


def test_overwide_beam_nvme_queue_contention_degrades_efficiency() -> None:
    """Over-wide beam (W=64, L=256) reads >5x more SSD pages and loses >45% Recall@10/ms vs QuantGraph."""
    res = sim.run_benchmark_suite(seed=42)
    wide = res["overwide_beam_diskann"]
    qg = res["quantgraph_diskann"]
    assert wide.mean_pages_read > qg.mean_pages_read * 5.0
    assert wide.mean_latency_ms > qg.mean_latency_ms * 2.0
    assert wide.recall_per_ms < qg.recall_per_ms * 0.55
