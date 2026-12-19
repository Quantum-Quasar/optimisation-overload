"""Unit and parity tests for gpu-power-capping-dvfs-energy-opt."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import GPUHardwareConfig, gpu_power_w, run_full_benchmark


def test_deterministic_reproducibility():
    cfg = GPUHardwareConfig(num_requests=60)
    r1 = run_full_benchmark(cfg)
    r2 = run_full_benchmark(cfg)
    assert r1["algo2"].energy_per_token_j == r2["algo2"].energy_per_token_j
    assert r1["algo2"].mean_latency_ms == r2["algo2"].mean_latency_ms


def test_power_monotone_in_frequency():
    cfg = GPUHardwareConfig()
    assert gpu_power_w(1000.0, cfg) < gpu_power_w(1500.0, cfg) < gpu_power_w(1980.0, cfg)
    assert abs(gpu_power_w(cfg.f_max_mhz, cfg) - 700.0) < 1e-6


def test_phase_aware_dvfs_hits_energy_and_latency_targets():
    res = run_full_benchmark()
    for key in ("algo1", "algo2"):
        m = res[key]
        assert m.energy_savings_pct >= 25.0
        assert m.latency_overhead_pct < 3.0
        assert m.ttft_slo_violations == 0


def test_static_powercap_violates_ttft_slo():
    res = run_full_benchmark()
    f2 = res["f2"]
    assert f2.ttft_overhead_pct >= 50.0
    assert f2.ttft_slo_violations >= 300


def test_pertoken_dvfs_thrashing_exceeds_latency_budget():
    res = run_full_benchmark()
    f3 = res["f3"]
    assert f3.latency_overhead_pct >= 8.0
    assert f3.dvfs_switches > res["algo2"].dvfs_switches * 50
