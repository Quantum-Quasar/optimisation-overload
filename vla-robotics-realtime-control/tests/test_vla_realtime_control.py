"""Unit, mathematical-property, and regression tests for `vla-robotics-realtime-control`."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import METHODS, run_all_benchmarks
from simulator import (
    SCENARIOS,
    FastFlowResidualHead,
    raised_cosine_weight,
    run_horizon_starvation_ablation,
    simulate_method,
)


def test_raised_cosine_weight_endpoints_and_monotonicity() -> None:
    W = 8
    weights = [raised_cosine_weight(s, W) for s in range(W + 1)]
    assert weights[0] == 0.0
    assert weights[-1] == 1.0
    for i in range(W):
        assert 0.0 <= weights[i] <= weights[i + 1] <= 1.0


def test_convex_blend_preserves_box_bounds() -> None:
    u_min, u_max = -1.5, 1.5
    a1 = np.array([-1.4, 0.2, 1.5, -0.8, 0.9, -1.5])
    a2 = np.array([1.3, -1.5, -0.4, 1.2, -1.1, 1.4])
    for s in range(9):
        w = raised_cosine_weight(s, 8)
        blended = (1.0 - w) * a1 + w * a2
        assert np.all(blended >= u_min - 1e-12)
        assert np.all(blended <= u_max + 1e-12)


def test_fast_flow_residual_respects_torque_clip_and_contracts_error() -> None:
    head = FastFlowResidualHead(dof=6, dt=0.005, torque_limit=60.0)
    e_q = np.array([0.2, -0.3, 0.15, -0.1, 0.05, -0.25])
    e_dq = np.array([0.5, -0.4, 0.2, -0.2, 0.1, -0.3])
    tau_c = np.zeros(6)
    u = head.compute_residual(e_q, e_dq, tau_c)
    assert u.shape == (6,)
    assert np.all(np.abs(u) <= 0.75 * 60.0 + 1e-9)
    # Residual torque must oppose error (positive alignment with e_q = q_ref - q)
    assert float(np.dot(u, e_q)) > 0.0


def test_determinism_across_repeated_runs() -> None:
    cfg = SCENARIOS["6dof_contact_tracking_disturbance"]
    r1 = simulate_method(cfg, method="async_rtc_flow_vla", seed=2026)
    r2 = simulate_method(cfg, method="async_rtc_flow_vla", seed=2026)
    assert r1 == r2


@pytest.mark.parametrize("sc_name", list(SCENARIOS.keys()))
def test_async_rtc_flow_vla_meets_sla_and_beats_baselines(sc_name: str) -> None:
    cfg = SCENARIOS[sc_name]
    ours = simulate_method(cfg, method="async_rtc_flow_vla", seed=2026)
    sync = simulate_method(cfg, method="sync_vlm_7b", seed=2026)
    ol = simulate_method(cfg, method="open_loop_chunk_k64", seed=2026)
    ema = simulate_method(cfg, method="naive_ema_unaligned", seed=2026)

    assert ours["stability_pass"] is True
    assert ours["deadline_miss_rate_pct"] == 0.0
    assert ours["jerk_limit_violations"] == 0
    assert ours["buffer_starvation_ticks"] == 0
    assert sync["deadline_miss_rate_pct"] == 100.0
    assert ours["tracking_rmse_rad"] < 0.5 * sync["tracking_rmse_rad"]
    assert ours["tracking_rmse_rad"] < 0.35 * ol["tracking_rmse_rad"]
    assert ours["tracking_rmse_rad"] < 0.35 * ema["tracking_rmse_rad"]


def test_horizon_starvation_bound_empirical() -> None:
    ablation = run_horizon_starvation_ablation(seed=2026)
    assert ablation["H_18"]["buffer_starvation_ticks"] > 0
    assert ablation["H_24"]["buffer_starvation_ticks"] > 0
    assert ablation["H_56"]["buffer_starvation_ticks"] == 0
    assert ablation["H_56"]["tracking_rmse_rad"] < 0.5 * ablation["H_18"]["tracking_rmse_rad"]


def test_all_methods_present_in_benchmark() -> None:
    res = run_all_benchmarks(seed=2026)
    assert set(res.keys()) == set(SCENARIOS.keys())
    for sc_res in res.values():
        assert set(sc_res.keys()) == set(METHODS)
