"""Unit and invariant tests for Lab 1: prefill-decode-autoscaler-queue."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    ClusterConfig,
    erlang_c_approx,
    generate_diurnal_workload,
    mgc_decode_itl_ms,
    mgc_prefill_ttft_ms,
    optimal_mgc_np,
    run_benchmark,
)


def test_gpu_conservation_all_policies():
    results = run_benchmark(seed=42)
    for m in results.values():
        assert m.gpu_conservation_exact
        assert 1.0 <= m.mean_np <= 31.0


def test_cusum_dominates_baselines():
    r = run_benchmark(seed=42)
    cusum = r["MGc-CUSUM-Hysteresis-Autoscaler"]
    assert cusum.slo_attainment_pct > 96.0
    assert cusum.goodput_rps > r["Static-50-50-Split"].goodput_rps * 1.6
    assert cusum.goodput_rps > r["Colocated-Uniform-NoDisagg"].goodput_rps * 1.5
    assert cusum.goodput_rps > r["Reactive-QueueDepth-NoHysteresis"].goodput_rps


def test_reactive_thrashing_vs_hysteresis():
    r = run_benchmark(seed=42)
    assert r["Reactive-QueueDepth-NoHysteresis"].total_gpu_migrations > 400
    assert r["MGc-CUSUM-Hysteresis-Autoscaler"].total_gpu_migrations < 70
    assert r["Predictive-Fluid-Proactive-Scaler"].total_gpu_migrations < 80


def test_mgc_monotonicity_in_servers():
    cfg = ClusterConfig()
    m1, _, _ = mgc_prefill_ttft_ms(8.0, 40.0, 8192.0, 1.0, cfg)
    m2, _, _ = mgc_prefill_ttft_ms(16.0, 40.0, 8192.0, 1.0, cfg)
    assert m2 < m1
    i1, _, _ = mgc_decode_itl_ms(8.0, 60.0, 300.0, 0.6, cfg)
    i2, _, _ = mgc_decode_itl_ms(16.0, 60.0, 300.0, 0.6, cfg)
    assert i2 < i1


def test_optimal_np_shifts_with_prompt_length():
    cfg = ClusterConfig()
    np_short, _ = optimal_mgc_np(90.0, 512.0, 0.5, 520.0, 0.6, cfg)
    np_long, _ = optimal_mgc_np(36.0, 15500.0, 1.1, 120.0, 0.5, cfg)
    assert np_long > np_short + 10


def test_erlang_c_bounds_and_determinism():
    assert 0.0 <= erlang_c_approx(16.0, 0.5) <= 1.0
    assert erlang_c_approx(16.0, 0.8) > erlang_c_approx(16.0, 0.4)
    w1 = generate_diurnal_workload(ClusterConfig(), seed=7)
    w2 = generate_diurnal_workload(ClusterConfig(), seed=7)
    assert w1 == w2
