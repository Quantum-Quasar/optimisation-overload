"""Unit and numerical-parity tests for `moe-aux-loss-free-capacity-ctrl`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    run_all_benchmarks,
    verify_zero_aux_grad_and_gating_parity,
)


def test_exact_gating_parity_and_zero_aux_grad():
    p = verify_zero_aux_grad_and_gating_parity(seed=42)
    assert p["gating_parity_max_err"] < 1e-13
    assert p["load_conservation_err"] == 0.0
    assert p["aux_grad_interference"] == 0.0


def test_pi_controllers_guarantee_bounded_steady_state_overload():
    for row in run_all_benchmarks():
        assert row["alg1"].steady_state_overload <= 1.30
        assert row["alg2"].steady_state_overload <= 1.30
        assert row["alg2"].steady_state_dead_experts == 0


def test_antiwindup_pid_settles_at_least_as_fast_as_plain_pi():
    for row in run_all_benchmarks():
        assert row["alg2"].settling_steps <= row["alg1"].settling_steps
        assert row["alg2"].settling_steps <= 15


def test_d1_static_aux_loss_has_gradient_interference_and_high_overload():
    for row in run_all_benchmarks():
        assert row["d1"].aux_grad_interference > 0.05
        assert row["d1"].steady_state_overload >= 1.50


def test_d2_proportional_only_suffers_permanent_steady_state_offset():
    for row in run_all_benchmarks():
        assert row["d2"].steady_state_overload >= 2.20
        assert row["d2"].steady_state_overload > row["alg2"].steady_state_overload * 1.8


def test_d3_uncontrolled_greedy_collapses_under_shift():
    for row in run_all_benchmarks():
        assert row["d3"].steady_state_overload >= 3.50
