"""Unit and parity tests for `spatial-3d-gaussian-slam-realtime/`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

import simulator as sim


def test_moment_matched_merge_exact_fp64_parity() -> None:
    p = sim.verify_moment_matched_merge_parity(n_cluster=10, seed=77)
    assert p["weight_err"] < 1e-13
    assert p["m1_max_abs_diff"] < 1e-13
    assert p["m2_max_abs_diff"] < 1e-13
    assert p["min_cov_eig"] > 0.0


def test_covis_submap_beats_realtime_30hz_budget() -> None:
    res = sim.run_all_policies(seed=7)
    a1 = res["algo1_covis_submap"]
    f1 = res["f1_unbounded_monolithic"]
    assert a1.p99_frame_ms < sim.RT_BUDGET_MS
    assert f1.mean_frame_ms / a1.mean_frame_ms > 3.5
    assert a1.loop_closure_recall == 1.0


def test_boundmem_prunemerge_enforces_cap_and_preserves_loop_closure() -> None:
    res = sim.run_all_policies(seed=7)
    a2 = res["algo2_boundmem_prunemerge"]
    assert a2.within_vram_cap
    assert a2.peak_gaussians <= sim.M_MAX
    assert a2.p99_frame_ms < sim.RT_BUDGET_MS
    assert a2.loop_closure_recall == 1.0
    assert a2.revisit_psnr_db > 30.5


def test_f1_monolithic_exceeds_vram_cap_and_realtime_budget() -> None:
    res = sim.run_all_policies(seed=7)
    f1 = res["f1_unbounded_monolithic"]
    assert not f1.within_vram_cap
    assert f1.peak_gaussians >= 3 * sim.M_MAX
    assert f1.p99_frame_ms > 90.0


def test_f2_fifo_eviction_destroys_loop_closure() -> None:
    res = sim.run_all_policies(seed=7)
    f2 = res["f2_naive_fifo_window"]
    assert f2.loop_closure_recall == 0.0
    assert f2.ate_rmse_cm > 18.0
    assert f2.revisit_psnr_db < 20.0


def test_f3_random_subsampling_degrades_ate_and_psnr() -> None:
    res = sim.run_all_policies(seed=7)
    f3 = res["f3_uniform_random_prune"]
    a2 = res["algo2_boundmem_prunemerge"]
    assert f3.loop_closure_recall < 0.40
    assert f3.ate_rmse_cm > a2.ate_rmse_cm * 3.0
    assert a2.revisit_psnr_db - f3.revisit_psnr_db > 7.0
