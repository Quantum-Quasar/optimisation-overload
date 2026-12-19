"""Unit and parity tests for cuda-graph-dynamic-shape-bucketing."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    build_workloads,
    run_dead_end_eager_nograph,
    run_dead_end_power_of_two,
    run_dead_end_uniform_linear,
    solve_exact_dp_buckets,
    solve_monotone_dc_buckets,
    verify_quadrangle_inequality,
)


def test_quadrangle_inequality_holds_all_workloads() -> None:
    for wl in build_workloads():
        assert verify_quadrangle_inequality(wl)


def test_monotone_dc_exact_zero_gap_and_faster_transitions() -> None:
    for wl in build_workloads():
        dp = solve_exact_dp_buckets(wl)
        dc = solve_monotone_dc_buckets(wl)
        assert abs(dc.expected_step_us - dp.expected_step_us) < 1e-9
        assert dc.dp_transitions < dp.dp_transitions / 8.0


def test_dp_beats_power_of_two_on_cliff_traffic() -> None:
    wl = build_workloads()[0]  # PostPow2-Cliff-129to164
    dp = solve_exact_dp_buckets(wl)
    d1 = run_dead_end_power_of_two(wl)
    assert dp.expected_pad_waste_us < 0.25 * d1.expected_pad_waste_us
    assert dp.expected_step_us < d1.expected_step_us * 0.70


def test_dp_beats_uniform_linear_on_small_batch_decode() -> None:
    wl = build_workloads()[2]  # SmallBatch-Zipf-Decode
    dp = solve_exact_dp_buckets(wl)
    d2 = run_dead_end_uniform_linear(wl)
    assert dp.expected_pad_waste_us < 0.25 * d2.expected_pad_waste_us
    assert dp.expected_step_us < d2.expected_step_us * 0.65


def test_dp_beats_eager_nograph_across_all_workloads() -> None:
    for wl in build_workloads():
        dp = solve_exact_dp_buckets(wl)
        d3 = run_dead_end_eager_nograph(wl)
        assert dp.expected_step_us < d3.expected_step_us


def test_vram_budget_strictly_respected() -> None:
    for wl in build_workloads():
        dp = solve_exact_dp_buckets(wl)
        dc = solve_monotone_dc_buckets(wl)
        assert dp.within_vram_budget
        assert dc.within_vram_budget
        assert len(dp.buckets) <= wl.max_buckets
        assert dp.buckets[-1] == wl.shapes[-1]
