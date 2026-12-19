"""Unit and physics-parity tests for `datacenter-cdu-coolant-flow-opt`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    chiller_power_kw,
    generate_transient_trace,
    get_workloads,
    pump_power_kw,
    run_all_benchmarks,
    run_policy,
    verify_ode_energy_parity,
)


def test_ode_analytical_matches_rk4() -> None:
    res = verify_ode_energy_parity()
    assert res["ode_max_err_c"] < 1e-10


def test_pump_cubic_affinity_law() -> None:
    cfg = get_workloads()[0]
    p1 = pump_power_kw(1.2, cfg)
    p2 = pump_power_kw(2.4, cfg)
    assert abs(p2 - 8.0 * p1) < 1e-12


def test_free_cooling_activates_above_approach() -> None:
    cfg = get_workloads()[0]
    p_cold, free_cold = chiller_power_kw(100.0, 20.0, cfg)
    p_warm, free_warm = chiller_power_kw(100.0, 35.0, cfg)
    assert not free_cold
    assert free_warm
    assert p_warm < p_cold * 0.45


def test_novel_algorithms_zero_violations_and_beat_baselines() -> None:
    for row in run_all_benchmarks():
        assert row["alg1"].violation_steps == 0
        assert row["alg2"].violation_steps == 0
        assert row["alg2"].pue < row["alg1"].pue < row["d2"].pue < row["d1"].pue


def test_dead_end_d3_suffers_thermal_violations() -> None:
    cfg = get_workloads()[0]
    trace = generate_transient_trace(cfg, steps=120, seed=42)
    d3 = run_policy("D3: Naive-HotSupply-Underflow", cfg, trace)
    assert d3.violation_steps >= 20
    assert d3.peak_tj_c > cfg.t_max_c


def test_deterministic_trace_reproducibility() -> None:
    cfg = get_workloads()[1]
    t1 = generate_transient_trace(cfg, steps=60, seed=7)
    t2 = generate_transient_trace(cfg, steps=60, seed=7)
    assert t1 == t2
