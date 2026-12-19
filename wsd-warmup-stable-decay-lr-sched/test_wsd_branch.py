"""Thorough pytest suite for `wsd-warmup-stable-decay-lr-sched` (`WSD-BranchOpt`)."""

from __future__ import annotations

import numpy as np
import pytest

from sim import (
    DEFAULT_PARAMS,
    make_lr_schedule,
    run_continual_extension_benchmark,
    simulate_trajectory,
)


def test_wsd_plateau_exact_horizon_independence():
    # Plateau prefix up to min(T1*(1-rho), T2*(1-rho)) must be identical for T1=1000 vs T2=2000
    lr1 = make_lr_schedule("wsd_1sqrt", steps=1000, warmup_frac=0.02, rho_decay=0.10)
    lr2 = make_lr_schedule("wsd_1sqrt", steps=2000, warmup_frac=0.01, rho_decay=0.10)
    # Warmup steps = 20 for both; stable plateau up to step 900 must match bit-for-bit
    np.testing.assert_array_equal(lr1[:900], lr2[:900])


def test_continual_1t_2t_4t_compute_savings_exact():
    out = run_continual_extension_benchmark()
    wsd = out["methods"]["wsd_branch_opt"]
    cos = out["methods"]["fixed_horizon_cosine"]
    assert wsd["total_tokens_T"] == 4.30
    assert cos["total_tokens_T"] == 7.00
    assert wsd["savings_vs_cosine_pct"] == 38.57


@pytest.mark.parametrize("milestone", ["loss_1T", "loss_2T", "loss_4T"])
def test_wsd_beats_all_baselines_at_every_milestone(milestone: str):
    out = run_continual_extension_benchmark()
    m = out["methods"]
    assert m["wsd_branch_opt"][milestone] < m["fixed_horizon_cosine"][milestone]
    assert m["wsd_branch_opt"][milestone] < m["cyclic_restart"][milestone]
    assert m["wsd_branch_opt"][milestone] < m["too_short_1pct_decay"][milestone]


def test_1sqrt_cooldown_beats_cosine_and_linear():
    out = run_continual_extension_benchmark()
    sh = out["shape_ablation_4T"]
    assert sh["wsd_1sqrt"] < sh["wsd_cosine"]
    assert sh["wsd_cosine"] < sh["wsd_linear"]


def test_decay_fraction_u_shaped_optimum_at_10pct():
    out = run_continual_extension_benchmark()
    sw = out["rho_sweep_4T"]
    best_rho = min(sw.keys(), key=lambda r: sw[r]["final_loss"])
    assert best_rho == 0.10
    assert sw[0.01]["valley_loss"] > 2.5 * sw[0.10]["valley_loss"]
    assert sw[0.50]["river_loss"] > sw[0.10]["river_loss"]


def test_cyclic_restart_suffers_reheat_loss_penalty():
    out = run_continual_extension_benchmark()
    m = out["methods"]
    assert m["cyclic_restart"]["loss_2T"] > m["fixed_horizon_cosine"]["loss_2T"]
    assert m["cyclic_restart"]["loss_4T"] > m["fixed_horizon_cosine"]["loss_4T"]


def test_lr_schedule_bounds():
    for kind in ("cosine", "wsd_1sqrt", "wsd_cosine", "wsd_linear"):
        lr = make_lr_schedule(kind, steps=1000)
        assert float(np.min(lr)) >= DEFAULT_PARAMS.eta_min - 1e-12
        assert float(np.max(lr)) <= DEFAULT_PARAMS.eta_max + 1e-12


def test_simulation_determinism():
    o1 = run_continual_extension_benchmark()
    o2 = run_continual_extension_benchmark()
    assert o1 == o2
