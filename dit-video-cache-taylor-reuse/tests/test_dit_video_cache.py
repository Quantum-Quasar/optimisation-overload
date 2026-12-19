"""Unit and numerical-parity tests for `dit-video-cache-taylor-reuse/`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from taylor_dit_sim import (  # noqa: E402
    generate_synthetic_dit_trajectory,
    newton_d3_norm,
    newton_taylor_order2_predict,
    run_blind_fixed_stride_no_reset,
    run_full_benchmark,
    run_naive_zero_order_cache,
    run_spatiotemporal_blockskip_scheduler,
    run_taylor_cache_drift_guard,
    run_uniform_all_layer_skip,
    verify_order2_polynomial_exactness,
)


def test_order2_newton_exactness_fp64():
    res = verify_order2_polynomial_exactness(seed=123, dim=128)
    assert res["order2_max_rel_l2"] < 1e-13
    assert res["order1_max_rel_l2"] > 1e-3
    assert res["order0_max_rel_l2"] > 1e-2


def test_d3_vanishes_on_quadratic():
    rng = np.random.default_rng(7)
    a, b, c = rng.standard_normal(32), rng.standard_normal(32), rng.standard_normal(32)
    ts = [0.0, 0.13, 0.41, 0.89]
    fs = [a * (t ** 2) + b * t + c for t in ts]
    d3 = newton_d3_norm(fs[0], fs[1], fs[2], fs[3], ts[0], ts[1], ts[2], ts[3])
    assert d3 < 1e-12


def test_taylor_cache_drift_guard_beats_all_dead_ends():
    residuals, layer_gains, ts = generate_synthetic_dit_trajectory(seed=42)
    tc = run_taylor_cache_drift_guard(residuals, layer_gains, ts)
    zo = run_naive_zero_order_cache(residuals, layer_gains, ts, stride=5)
    bl = run_blind_fixed_stride_no_reset(residuals, layer_gains, ts, stride=10)
    ul = run_uniform_all_layer_skip(residuals, layer_gains, ts, stride=6)

    assert tc["traj_rel_l2"] < zo["traj_rel_l2"] / 15.0
    assert tc["traj_rel_l2"] < bl["traj_rel_l2"] / 100.0
    assert tc["traj_rel_l2"] < ul["traj_rel_l2"] / 20.0
    assert tc["psnr_db"] > 45.0


def test_spatiotemporal_scheduler_meets_realtime_60fps_budget():
    bench = run_full_benchmark(seed=42)
    st = bench["SpatioTemporal-BlockSkip-Scheduler"]
    base = bench["baseline_full_dit"]

    assert base["est_latency_s"] > 3.0
    assert st["est_latency_s"] < 1.0
    assert st["flop_reduction"] > 3.4
    assert st["psnr_db"] > 55.0


def test_determinism_across_repeated_runs():
    b1 = run_full_benchmark(seed=99)
    b2 = run_full_benchmark(seed=99)
    for k in b1:
        for mk, mv in b1[k].items():
            assert np.isclose(mv, b2[k][mk], rtol=0.0, atol=0.0)
