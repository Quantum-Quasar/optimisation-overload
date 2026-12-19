"""Unit and parity tests for open-weights-serving-slo-autoscale."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulator import ServingSpec, compute_cold_start_times, simulate_all


def test_deterministic_reproducibility():
    assert simulate_all(3600, 20261218) == simulate_all(3600, 20261218)


def test_cold_start_speedup_exceeds_25x():
    ct = compute_cold_start_times(ServingSpec())
    assert ct["s3_blocking_sec"] == 48.0
    assert ct["rdma_pipelined_sec"] < 2.0
    assert ct["s3_blocking_sec"] / ct["rdma_pipelined_sec"] > 25.0


def test_layerstream_rdma_slashes_slo_violations_vs_f1():
    res = simulate_all()
    a1 = res["algo1_layerstream_rdma"]
    f1 = res["f1_reactive_s3"]
    assert a1.slo_violation_pct < 0.5
    assert f1.slo_violation_pct > 10.0


def test_predictive_mpc_achieves_zero_slo_violations():
    res = simulate_all()
    a2 = res["algo2_predictive_mpc"]
    assert a2.slo_violations == 0
    assert a2.slo_violation_pct == 0.0


def test_predictive_mpc_saves_over_55_pct_gpus_vs_static_hotpool():
    res = simulate_all()
    a2 = res["algo2_predictive_mpc"]
    f2 = res["f2_static_peak_hotpool"]
    assert a2.gpu_hours_consumed < 0.45 * f2.gpu_hours_consumed
    assert f2.idle_gpu_waste_pct > 70.0


def test_f1_reactive_s3_suffers_severe_cold_start_cliff():
    res = simulate_all()
    f1 = res["f1_reactive_s3"]
    assert f1.cold_start_sec == 48.0
    assert f1.slo_violations > 50_000
