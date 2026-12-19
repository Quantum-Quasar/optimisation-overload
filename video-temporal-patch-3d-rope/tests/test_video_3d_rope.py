"""Unit and parity tests for `video-temporal-patch-3d-rope`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    HBM_BUDGET_GB,
    run_all_benchmarks,
    verify_3d_rope_exact_invariance,
)


def test_3d_rope_exact_norm_and_relative_invariance() -> None:
    p = verify_3d_rope_exact_invariance(seed=42)
    assert p["norm_err"] < 1e-12
    assert p["rel_inner_prod_err"] < 1e-12


def test_1hr_video_fits_within_80gb_hbm() -> None:
    for r in run_all_benchmarks():
        assert r["alg1"].fits_80gb and r["alg1"].hbm_gb <= HBM_BUDGET_GB
        assert r["alg2"].fits_80gb and r["alg2"].hbm_gb <= HBM_BUDGET_GB


def test_adaptive_tubelet_preserves_burst_events_and_physical_time() -> None:
    for r in run_all_benchmarks():
        assert r["alg2"].event_recall >= 0.95
        assert r["alg2"].temporal_mae_sec == 0.0


def test_naive_per_frame_2d_oom_falsified() -> None:
    for r in run_all_benchmarks():
        assert not r["d1"].fits_80gb
        assert r["d1"].hbm_gb > 200.0


def test_uniform_coarse_12s_subsample_falsified() -> None:
    for r in run_all_benchmarks():
        assert r["d2"].event_recall < 0.40


def test_1d_index_adaptive_time_distortion_falsified() -> None:
    for r in run_all_benchmarks():
        assert r["d3"].temporal_mae_sec > 30.0
