"""Unit and Pareto tests for `datacenter-ups-power-capping-sla`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    RackConfig,
    decode_tok_s,
    gpu_power_w,
    run_all_benchmarks,
    verify_dvfs_inverse_parity,
)


def test_dvfs_inverse_exact() -> None:
    assert verify_dvfs_inverse_parity()["dvfs_inv_max_err"] < 1e-12


def test_decode_memory_wall_zero_gain_above_knee() -> None:
    cfg = RackConfig(name="test")
    assert decode_tok_s(cfg, cfg.f_decode_knee, 1.0) == decode_tok_s(cfg, 1.0, 1.0)
    assert gpu_power_w(cfg, cfg.f_decode_knee) < 0.55 * gpu_power_w(cfg, 1.0)


def test_novel_algorithms_zero_trips_and_zero_sla_violations() -> None:
    for r in run_all_benchmarks():
        assert r["alg1"].breaker_trip_steps == 0
        assert r["alg2"].breaker_trip_steps == 0
        assert r["alg1"].sla_violation_steps == 0
        assert r["alg2"].sla_violation_steps == 0


def test_phase_aware_beats_uniform_and_uncapped_tpw() -> None:
    for r in run_all_benchmarks():
        assert r["alg1"].total_tokens > r["d1"].total_tokens
        assert r["alg1"].tokens_per_joule >= 1.20 * r["d2"].tokens_per_joule


def test_ups_shaved_mpc_strictly_boosts_throughput_safely() -> None:
    for r in run_all_benchmarks():
        assert r["alg2"].total_tokens > r["alg1"].total_tokens
        assert r["alg2"].min_ups_soc_pct >= 14.9


def test_dead_ends_d2_and_d3_falsified() -> None:
    for r in run_all_benchmarks():
        assert r["d2"].breaker_trip_steps == r["d2"].total_steps
        assert r["d3"].sla_violation_steps == r["d3"].total_steps
