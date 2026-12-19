"""Unit and numerical-parity tests for `dynamic-token-merging-vit-video/`."""

import os
import sys
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from tome_video_kernels import (
    evaluate_mass_preservation_vs_unweighted,
    evaluate_motion_gated_router,
    evaluate_ragged_hardware_efficiency,
)


@pytest.mark.parametrize("seed", [42, 101, 202])
def test_exact_log_size_mass_preservation(seed: int):
    res = evaluate_mass_preservation_vs_unweighted(
        num_frames=16, patches_per_frame=32, fg_fraction=0.25, d_head=32, eps_bg_noise=0.0, seed=seed
    )
    assert res["mass_conserved"] == 1.0
    assert res["prop_max_out_err"] < 1e-13
    assert res["prop_max_tvd"] < 1e-13
    assert res["unw_max_tvd"] > 0.35
    assert res["unw_rel_l2"] > 0.35


def test_near_duplicate_lipschitz_stability():
    res = evaluate_mass_preservation_vs_unweighted(
        num_frames=16, patches_per_frame=32, fg_fraction=0.25, d_head=32, eps_bg_noise=0.01, seed=42
    )
    assert res["prop_rel_l2"] < 0.01
    assert res["prop_max_tvd"] < 0.01
    assert res["unw_rel_l2"] > 0.35


@pytest.mark.parametrize("tile_size", [32, 64])
def test_motion_gated_router_preserves_foreground_and_alignment(tile_size: int):
    mg = evaluate_motion_gated_router(
        num_frames=32, patches_per_frame=64, fg_patches=12, d_head=32, tile_size=tile_size, seed=42
    )
    assert mg["tile_aligned"] == 1.0
    assert mg["fg_recall"] == 1.0
    assert mg["mg_fg_rel_l2"] < 0.005
    assert mg["uniform_fg_rel_l2"] > 0.25
    assert mg["error_improvement_x"] > 50.0


def test_ragged_hardware_beats_padded_and_scatter_gather():
    hw = evaluate_ragged_hardware_efficiency(clip_raw_tokens=32_768, tile_size=64, warp_size=32)
    assert hw["all_tile_aligned"] == 1.0
    assert hw["padded_flop_waste_pct"] > 65.0
    assert hw["ragged_vs_padded_speedup_x"] > 3.0
    assert hw["ragged_vs_scatter_speedup_x"] > 2.0
    assert hw["aligned_warp_eff_pct"] == 100.0
    assert hw["scatter_warp_eff_pct"] < 50.0
