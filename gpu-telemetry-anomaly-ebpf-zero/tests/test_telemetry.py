"""Unit and parity tests for gpu-telemetry-anomaly-ebpf-zero."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulator import FabricSpec, compute_telemetry_overhead, run_all, simulate_straggler_localization


def test_deterministic_reproducibility():
    r1 = run_all()
    r2 = run_all()
    assert r1 == r2


def test_ebpf_sketch_stays_under_budget_at_100k_gpus():
    oh = compute_telemetry_overhead(FabricSpec(num_gpus=100_000))
    a1 = oh["algo1_ebpf_sketch"]
    assert a1.step_overhead_pct < 0.25
    assert a1.control_plane_gbps < 1.0
    assert not a1.exceeds_ingest_cap


def test_f1_full_cupti_saturates_ingest_and_violates_overhead():
    oh = compute_telemetry_overhead(FabricSpec(num_gpus=100_000))
    f1 = oh["f1_full_cupti"]
    assert f1.step_overhead_pct > 10.0
    assert f1.exceeds_ingest_cap
    assert f1.control_plane_gbps > 3_000.0


def test_causal_dag_eliminates_victim_blaming():
    loc = simulate_straggler_localization(num_episodes=240, group_size=16, seed=20261218)
    a2 = loc["algo2_causal_dag"]
    f2 = loc["f2_naive_steptime"]
    assert a2.top1_precision_pct >= 99.0
    assert a2.victim_false_positive_rate_pct < 1.0
    assert f2.top1_precision_pct < 5.0
    assert f2.victim_false_positive_rate_pct > 40.0


def test_rail_fault_correlation_voting():
    loc = simulate_straggler_localization(num_episodes=120, group_size=16, seed=42)
    assert loc["algo2_causal_dag"].rail_fault_accuracy_pct >= 98.0
    assert loc["f2_naive_steptime"].rail_fault_accuracy_pct == 0.0


def test_scaling_linearity_and_bw_ratio():
    r = run_all()
    assert r["bw_reduction_x"] > 5000.0
    assert r["overhead_reduction_x"] > 100.0
