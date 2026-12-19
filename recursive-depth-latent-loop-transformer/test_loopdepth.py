"""Thorough pytest suite for `recursive-depth-latent-loop-transformer` (`LoopDepth-AdaptiveRec`)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    ModelHardwareConfig,
    run_benchmark,
    simulate_model,
)


def test_parameter_reduction_and_l2_residency() -> None:
    res = run_benchmark()
    un = res["untied_deep"]
    ad = res["loopdepth_adaptive"]
    fx = res["fixed_max_loop"]
    assert math.isclose(un.params_m / ad.params_m, 16.0, rel_tol=1e-12)
    assert math.isclose(ad.param_reduction_vs_untied, 16.0, rel_tol=1e-12)
    assert ad.l2_resident and fx.l2_resident and not un.l2_resident
    assert math.isclose(un.hbm_weight_mb_per_token / ad.hbm_weight_mb_per_token, 16.0, rel_tol=1e-12)


def test_adaptive_halting_matches_deep_accuracy_with_large_compute_savings() -> None:
    res = run_benchmark()
    un = res["untied_deep"]
    fx = res["fixed_max_loop"]
    ad = res["loopdepth_adaptive"]
    assert ad.acc_overall == un.acc_overall == fx.acc_overall == 1.0
    assert ad.acc_easy == 1.0 and ad.acc_hard == 1.0
    assert ad.mean_loops_easy < 4.5
    assert ad.mean_loops_hard > 14.0
    assert ad.mean_loops_all < 0.5 * fx.mean_loops_all
    assert ad.compute_savings_vs_fixed_pct > 55.0


def test_adaptive_decode_latency_dominates_untied_and_fixed() -> None:
    res = run_benchmark()
    un = res["untied_deep"]
    fx = res["fixed_max_loop"]
    ad = res["loopdepth_adaptive"]
    assert ad.mean_latency_us < fx.mean_latency_us < un.mean_latency_us
    assert ad.speedup_vs_untied > 5.0
    assert fx.mean_latency_us / ad.mean_latency_us > 1.95


def test_shallow_non_looped_collapses_on_hard_multihop() -> None:
    res = run_benchmark()
    sh = res["shallow_non_looped"]
    assert sh.acc_hard == 0.0
    assert sh.acc_overall < 0.25


@pytest.mark.parametrize("r_max", [8, 12, 16])
def test_scaling_across_max_loop_depths(r_max: int) -> None:
    cfg = ModelHardwareConfig(r_max=r_max)
    res = run_benchmark(cfg)
    ad = res["loopdepth_adaptive"]
    assert math.isclose(ad.param_reduction_vs_untied, float(r_max), rel_tol=1e-12)
    assert ad.mean_loops_all < float(r_max)
    assert ad.speedup_vs_untied > 2.5


def test_graveyard_non_contractive_loop_diverges() -> None:
    g1 = simulate_model("loopdepth_adaptive", ModelHardwareConfig(), spectral_override=1.15)
    assert g1.acc_overall == 0.0
    assert math.isclose(g1.mean_loops_all, 16.0, abs_tol=1e-6)


def test_graveyard_oversized_core_block_loses_l2_reuse() -> None:
    cfg_big = ModelHardwareConfig(core_params_m=40.0)  # 80 MB > 50 MB L2
    un = simulate_model("untied_deep", cfg_big)
    fx = simulate_model("fixed_max_loop", cfg_big, untied_latency_us=un.mean_latency_us)
    assert not fx.l2_resident
    assert math.isclose(fx.weight_reuse_factor, 1.0, rel_tol=1e-12)
    assert math.isclose(fx.speedup_vs_untied, 1.0, abs_tol=1e-2)


def test_graveyard_aggressive_halting_collapses_hard_accuracy() -> None:
    g3 = simulate_model("loopdepth_adaptive", ModelHardwareConfig(halt_tol=0.25))
    assert g3.acc_hard == 0.0
    assert g3.acc_overall < 0.60


def test_deterministic_reproducibility() -> None:
    r1 = run_benchmark()
    r2 = run_benchmark()
    assert r1 == r2
