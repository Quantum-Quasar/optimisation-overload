"""Unit and parity tests for `tactile-visuomotor-sensor-fusion/`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

import simulator as sim


def test_delay_replay_exact_fp64_parity() -> None:
    p = sim.verify_delay_replay_exact_parity(delay_steps=33, seed=99)
    assert p["state_max_abs_diff"] < 1e-13
    assert p["cov_max_abs_diff"] < 1e-13
    assert p["min_eig"] > 0.0


def test_delaycomp_eskf_beats_naive_async_on_rmse() -> None:
    res = sim.run_all_policies(n_episodes=3, seed=7)
    assert res["f2_naive_async_nodelay"].pose_rmse_mm / res["algo1_delaycomp_eskf"].pose_rmse_mm > 3.5


def test_slipinfo_adaptive_fast_slip_detection_and_zero_drops() -> None:
    res = sim.run_all_policies(n_episodes=3, seed=7)
    a2 = res["algo2_slipinfo_adaptive"]
    assert a2.slip_detect_latency_ms <= 1.5
    assert a2.grasp_drop_rate == 0.0
    assert a2.min_cov_eig > 0.0


def test_f1_sync_60hz_misses_slip_and_drops_objects() -> None:
    res = sim.run_all_policies(n_episodes=3, seed=7)
    f1 = res["f1_sync_60hz"]
    assert f1.slip_detect_latency_ms > 6.0
    assert f1.grasp_drop_rate >= 0.30


def test_f3_tactile_only_accumulates_massive_global_drift() -> None:
    res = sim.run_all_policies(n_episodes=3, seed=7)
    f3 = res["f3_tactile_only"]
    a2 = res["algo2_slipinfo_adaptive"]
    assert f3.pose_rmse_mm / a2.pose_rmse_mm > 10.0


def test_joseph_covariance_stays_strictly_spd() -> None:
    res = sim.run_all_policies(n_episodes=2, seed=11)
    for r in res.values():
        assert r.min_cov_eig > 0.0
