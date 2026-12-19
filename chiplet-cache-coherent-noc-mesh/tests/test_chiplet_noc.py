"""Unit and parity tests for `chiplet-cache-coherent-noc-mesh`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    DEFAULT_TOPOLOGIES,
    BloomSnoopFilter,
    check_cdg_deadlock_free,
    evaluate_noc_policy,
    run_all_benchmarks,
    verify_coherence_and_bloom_safety,
)


def test_bloom_filter_zero_false_negatives() -> None:
    bf = BloomSnoopFilter(num_bits=32)
    sharers = [0, 7, 19, 63]
    for s in sharers:
        bf.insert(s)
    for s in sharers:
        assert bf.might_contain(s) is True


def test_cdg_deadlock_detection() -> None:
    # Single VC torus MUST deadlock
    assert check_cdg_deadlock_free(dim=4, torus=True, dateline_vcs=1, protocol_vcs=1) is False
    assert check_cdg_deadlock_free(dim=8, torus=True, dateline_vcs=1, protocol_vcs=3) is False
    assert check_cdg_deadlock_free(dim=8, torus=True, dateline_vcs=2, protocol_vcs=1) is False
    # 2 dateline VCs + 3 protocol VCs on torus MUST be deadlock-free
    assert check_cdg_deadlock_free(dim=4, torus=True, dateline_vcs=2, protocol_vcs=3) is True
    assert check_cdg_deadlock_free(dim=8, torus=True, dateline_vcs=2, protocol_vcs=3) is True


def test_coherence_safety_and_fp64_parity() -> None:
    res = verify_coherence_and_bloom_safety(num_chiplets=64, num_lines=128, seed=99)
    assert res["false_negatives"] == 0.0
    assert res["fp64_parity_err"] < 1e-13
    assert res["avg_snoops"] < 12.0


def test_torus_dateline_beats_mesh_on_hops_and_latency() -> None:
    topo = DEFAULT_TOPOLOGIES[-1]  # 8x8 = 64 chiplets
    a1 = evaluate_noc_policy(topo, "Bloom-CoarseDir-SnoopFilter")
    a2 = evaluate_noc_policy(topo, "Dally-Dateline-ProtocolVC-Alloc")
    assert a2.avg_hops < a1.avg_hops
    assert a2.miss_latency_ns < a1.miss_latency_ns
    assert a2.deadlock_free and a1.deadlock_free


def test_snoop_filter_cuts_broadcast_flits_massively() -> None:
    topo = DEFAULT_TOPOLOGIES[-1]  # 8x8
    a2 = evaluate_noc_policy(topo, "Dally-Dateline-ProtocolVC-Alloc")
    d1 = evaluate_noc_policy(topo, "Broadcast-AllChiplet-Snoop")
    d3 = evaluate_noc_policy(topo, "NonTorus-Mesh-XY-NoFilter")
    assert d1.total_flits_per_miss / a2.total_flits_per_miss > 5.0
    assert d3.total_flits_per_miss / a2.total_flits_per_miss > 7.0


def test_all_topologies_benchmark_completeness() -> None:
    rows = run_all_benchmarks()
    assert len(rows) == 3
    for r in rows:
        assert r["alg2"].deadlock_free is True
        assert r["d2"].deadlock_free is False
