"""Pytest suite for `alltoall-nvlink-ib-hierarchical-ep`."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    ClusterConfig,
    WorkloadConfig,
    sample_routing_stats,
    simulate_ep_point,
    run_ep_sweep,
    probe_graveyard_failures,
)


@pytest.mark.parametrize("ep_size", [64, 128, 256, 512, 1024])
def test_dedup_bound_le_min_k_m_nodes(ep_size: int) -> None:
    cluster = ClusterConfig(ep_size=ep_size)
    workload = WorkloadConfig(top_k=8, node_limit_m=4)
    stats_lim = sample_routing_stats(cluster, workload, node_limited=True)
    stats_unc = sample_routing_stats(cluster, workload, node_limited=False)
    assert stats_lim["max_unique_nodes"] <= min(workload.top_k, workload.node_limit_m, cluster.num_nodes)
    assert stats_unc["max_unique_nodes"] <= min(workload.top_k, cluster.num_nodes)
    assert stats_lim["dedup_reduction_factor"] >= 2.0


def test_ep_sweep_hierep_beats_flat_and_naive() -> None:
    rows = run_ep_sweep()
    assert len(rows) == 5
    for r in rows:
        assert r["ib_traffic_reduction"] >= 2.1
        assert r["speedup_vs_flat"] >= 2.05
        assert r["speedup_vs_naive"] >= 2.30
        assert r["hierep_total_us"] < r["flat_total_us"] < r["naive_twohop_total_us"]


def test_pipeline_chunk_monotonicity() -> None:
    cluster = ClusterConfig(ep_size=256)
    t_c1 = simulate_ep_point(cluster, WorkloadConfig(pipeline_chunks=1))["hierep_total_us"]
    t_c2 = simulate_ep_point(cluster, WorkloadConfig(pipeline_chunks=2))["hierep_total_us"]
    t_c4 = simulate_ep_point(cluster, WorkloadConfig(pipeline_chunks=4))["hierep_total_us"]
    t_c8 = simulate_ep_point(cluster, WorkloadConfig(pipeline_chunks=8))["hierep_total_us"]
    assert t_c1 > t_c2 > t_c4 > t_c8


def test_small_batch_latency_crossover() -> None:
    gv = probe_graveyard_failures()["G1_small_batch_inversion"]
    assert gv["flat_faster_at_T1"] is True
    assert gv["decode_T1_flat_us"] < gv["decode_T1_hierep_us"]
    assert gv["crossover_tokens_per_gpu"] == 2
    # Verify HierEP wins at crossover and large batch
    r_cross = simulate_ep_point(ClusterConfig(ep_size=256), WorkloadConfig(tokens_per_gpu=2))
    assert r_cross["hierep_total_us"] < r_cross["flat_total_us"]


def test_unconstrained_dedup_collapses_at_large_ep() -> None:
    gv = probe_graveyard_failures()["G2_unconstrained_dedup_collapse"]
    assert gv["unconstrained_dedup_factor"] < 1.05
    assert gv["unconstrained_speedup_vs_flat"] < 1.02
    assert gv["limited_M4_dedup_factor"] > 2.1
    assert gv["limited_M4_speedup_vs_flat"] > 2.05


def test_single_leader_8x_bottleneck_and_naive_twohop_regression() -> None:
    gv = probe_graveyard_failures()
    g3 = gv["G3_single_leader_bottleneck"]
    g4 = gv["G4_naive_twohop_regression"]
    assert g3["serialization_factor"] == pytest.approx(8.0)
    assert g3["leader_slowdown_vs_flat"] > 3.5
    assert g4["naive_overhead_vs_flat_pct"] > 11.0


def test_determinism_fixed_seed() -> None:
    r1 = run_ep_sweep(seed=20261218)
    r2 = run_ep_sweep(seed=20261218)
    assert r1 == r2
