"""Unit and parity tests for `l3-vcache-3d-stack-moe-lookup`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    DEFAULT_WORKLOADS,
    VCache3DSpec,
    evaluate_policy,
    run_all_benchmarks,
    top_m_hit_mass,
    verify_exact_moe_forward_parity,
    zipf_probabilities,
)


def test_vcache_3d_geometry() -> None:
    spec = VCache3DSpec()
    assert spec.l3_mib_per_ccd == 96
    assert spec.total_l3_mib == 768
    assert spec.l3_bw_gb_s == 8.0 * spec.dram_bw_gb_s


def test_zipf_distribution_normalized_and_concentrated() -> None:
    probs = zipf_probabilities(64, 1.3)
    assert abs(sum(probs) - 1.0) < 1e-12
    assert top_m_hit_mass(probs, 24) > 0.85


def test_exact_moe_forward_parity() -> None:
    res = verify_exact_moe_forward_parity(num_experts=16, top_k=2, hidden_dim=32, num_tokens=20, seed=55)
    assert res["alg1_max_err"] < 1e-12
    assert res["alg2_max_err"] < 1e-12


def test_alg2_beats_alg1_and_dead_ends() -> None:
    wl = DEFAULT_WORKLOADS[0]
    a1 = evaluate_policy(wl, "WayPartition-ZipfHot-Pin")
    a2 = evaluate_policy(wl, "TSV-Aware-Hysteresis-SplitPin-Prefetch")
    d1 = evaluate_policy(wl, "Unpartitioned-LRU-CacheThrash")
    d2 = evaluate_policy(wl, "OverPin-AllWays-ActivationStarve")
    d3 = evaluate_policy(wl, "CrossCCD-Random-ExpertPlacement")
    assert a2.total_time_ms * 1.30 <= a1.total_time_ms
    assert a2.total_time_ms * 4.2 <= d1.total_time_ms
    assert a2.total_time_ms * 3.5 <= d2.total_time_ms
    assert a2.total_time_ms * 2.2 <= d3.total_time_ms


def test_nt_loads_eliminate_activation_spill() -> None:
    for r in run_all_benchmarks():
        assert r["alg2"].activation_spill_frac == 0.0
        assert r["d2"].activation_spill_frac == 1.0


def test_ccd_affinity_eliminates_remote_hops() -> None:
    for r in run_all_benchmarks():
        assert r["alg2"].cross_ccd_hop_frac == 0.0
        assert r["d3"].cross_ccd_hop_frac > 0.65
