"""Unit and parity tests for `robot-diffusion-policy-ddim-100hz`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    run_all_benchmarks,
    verify_deterministic_ddim_parity,
)


def test_deterministic_ddim_and_consistency_parity() -> None:
    p = verify_deterministic_ddim_parity(seed=42)
    assert p["ddim4_det_diff"] < 1e-13
    assert p["cons2_det_diff"] < 1e-13


def test_100hz_deadline_and_sub_ms_jitter() -> None:
    for r in run_all_benchmarks():
        assert r["alg1"].p999_latency_ms < 10.0
        assert r["alg2"].p999_latency_ms < 10.0
        assert r["alg1"].deadline_miss_pct == 0.0
        assert r["alg2"].deadline_miss_pct == 0.0
        assert r["alg1"].jitter_bound_ms < 0.50
        assert r["alg2"].jitter_bound_ms < 0.50


def test_consistency_beats_ddim4_latency_and_preserves_safety() -> None:
    for r in run_all_benchmarks():
        assert r["alg2"].mean_latency_ms < r["alg1"].mean_latency_ms
        assert r["alg1"].collision_rate == 0.0
        assert r["alg2"].collision_rate == 0.0
        assert r["alg1"].tracking_mse < 0.025
        assert r["alg2"].tracking_mse < 0.025


def test_ddpm100_deadline_violation_falsified() -> None:
    for r in run_all_benchmarks():
        assert r["d1"].deadline_miss_pct == 100.0
        assert r["d1"].p999_latency_ms > 20.0


def test_uncompiled_dynamic_jitter_falsified() -> None:
    for r in run_all_benchmarks():
        assert r["d2"].jitter_bound_ms > 4.0
        assert r["d2"].deadline_miss_pct >= 2.0


def test_naive_1step_undistilled_mode_averaging_falsified() -> None:
    for r in run_all_benchmarks():
        assert r["d3"].collision_rate >= 0.80
        assert r["d3"].tracking_mse > 0.25
