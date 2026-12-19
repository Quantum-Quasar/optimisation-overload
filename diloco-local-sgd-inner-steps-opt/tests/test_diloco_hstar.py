"""Unit and parity tests for `diloco-local-sgd-inner-steps-opt`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    DEFAULT_SCENARIOS,
    compute_optimal_h_star,
    eval_adaptive_nesterov_outer,
    eval_closed_form_hstar,
    eval_excessive_h_drift,
    eval_sync_ddp_h1,
    eval_zero_outer_momentum,
    verify_exact_pseudo_grad_parity,
)


def test_exact_pseudo_gradient_conservation() -> None:
    for seed in (11, 42, 101):
        p = verify_exact_pseudo_grad_parity(seed=seed, num_islands=8, dim=64)
        assert p["max_abs_err"] < 1e-13


def test_h_star_in_sensible_interior_regime() -> None:
    for sc in DEFAULT_SCENARIOS:
        h = compute_optimal_h_star(sc)
        assert 50 <= h <= 600


def test_adaptive_nesterov_beats_closed_form_and_fedavg() -> None:
    for sc in DEFAULT_SCENARIOS:
        a1 = eval_closed_form_hstar(sc)
        a2 = eval_adaptive_nesterov_outer(sc)
        d3 = eval_zero_outer_momentum(sc)
        assert a1.converged and a2.converged
        assert a2.wall_time_s < a1.wall_time_s < d3.wall_time_s
        assert d3.wall_time_s / a2.wall_time_s >= 1.5


def test_h_star_massively_beats_sync_wan_h1() -> None:
    for sc in DEFAULT_SCENARIOS:
        a2 = eval_adaptive_nesterov_outer(sc)
        d1 = eval_sync_ddp_h1(sc)
        assert d1.comm_fraction > 0.90
        assert d1.wall_time_s / a2.wall_time_s >= 5.0


def test_excessive_h_drift_is_falsified() -> None:
    for sc in DEFAULT_SCENARIOS:
        a2 = eval_adaptive_nesterov_outer(sc)
        d2 = eval_excessive_h_drift(sc)
        assert d2.wall_time_s / a2.wall_time_s >= 2.0


def test_comm_fraction_strictly_drops_from_h1_to_hstar() -> None:
    for sc in DEFAULT_SCENARIOS:
        a1 = eval_closed_form_hstar(sc)
        d1 = eval_sync_ddp_h1(sc)
        assert a1.comm_fraction < d1.comm_fraction * 0.5
