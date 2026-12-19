"""Unit and parity tests for `hierarchical-ring-tree-topo-opt/`."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulator import make_topo_config, simulate_topology_collective, verify_three_tier_exactness


def test_three_tier_allreduce_fp64_parity():
    p = verify_three_tier_exactness(num_groups=8, nodes_per_group=4, gpus_per_node=8, vec_len=64, seed=11)
    assert p["num_gpus_checked"] == 256
    assert p["max_abs_err"] < 1e-12
    assert p["rel_l2"] < 1e-13


def test_hierarchical_reduces_cross_spine_volume_over_9x():
    cfg = make_topo_config("rail_fattree")
    f1 = simulate_topology_collective(cfg, "F1_Flat_Ring", 128.0, 0.60)
    a1 = simulate_topology_collective(cfg, "A1_Hierarchical_RailTree", 128.0, 0.60)
    assert f1.cross_spine_bytes_per_rank_mb / a1.cross_spine_bytes_per_rank_mb > 9.0


def test_adaptive_ugal_keeps_utilization_below_saturation():
    cfg = make_topo_config("dragonfly")
    f2 = simulate_topology_collective(cfg, "F2_Static_ECMP_Tree", 128.0, 0.60)
    a1 = simulate_topology_collective(cfg, "A1_Hierarchical_RailTree", 128.0, 0.60)
    a2 = simulate_topology_collective(cfg, "A2_Adaptive_UGAL_RailTree", 128.0, 0.60)
    assert f2.max_link_utilization > 2.0
    assert a1.max_link_utilization > 1.0
    assert a2.max_link_utilization < 0.85


def test_dragonfly_p99_speedup_over_ecmp():
    cfg = make_topo_config("dragonfly")
    f2 = simulate_topology_collective(cfg, "F2_Static_ECMP_Tree", 128.0, 0.60)
    a2 = simulate_topology_collective(cfg, "A2_Adaptive_UGAL_RailTree", 128.0, 0.60)
    assert f2.p99_ms / a2.p99_ms > 18.0


def test_fattree_and_dragonfly_differentiated():
    ft = simulate_topology_collective(make_topo_config("rail_fattree"), "A2_Adaptive_UGAL_RailTree", 128.0, 0.60)
    df = simulate_topology_collective(make_topo_config("dragonfly"), "A2_Adaptive_UGAL_RailTree", 128.0, 0.60)
    assert df.mean_ms > ft.mean_ms


def test_deterministic_seed():
    cfg = make_topo_config("rail_fattree")
    r1 = simulate_topology_collective(cfg, "A2_Adaptive_UGAL_RailTree", 128.0, 0.50, seed=5)
    r2 = simulate_topology_collective(cfg, "A2_Adaptive_UGAL_RailTree", 128.0, 0.50, seed=5)
    assert r1 == r2
