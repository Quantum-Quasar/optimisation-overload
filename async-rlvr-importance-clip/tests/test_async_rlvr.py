"""Unit, parity, determinism, and graveyard-boundary tests for async-rlvr-importance-clip."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import SimScenario, run_simulation  # noqa: E402
from theory import (  # noqa: E402
    ClipISConfig,
    clip_is_ratio,
    clipped_is_popoviciu_bound,
    compute_ess,
    draft_acceptance_rate,
    dual_clip_surrogate,
    ess_adaptive_staleness_gate,
    speculative_speedup_factor,
    unclipped_ess_norm_theory,
    unclipped_is_variance,
    update_kl_beta,
)


def test_clip_is_ratio_bounds() -> None:
    rho = np.array([0.0, 0.1, 0.8, 1.0, 1.28, 10.0, 100.0])
    clipped = clip_is_ratio(rho, eps_lo=0.20, eps_hi=0.28)
    assert np.all(clipped >= 0.80)
    assert np.all(clipped <= 1.28)
    assert np.isclose(np.var(clipped), np.var(np.clip(rho, 0.80, 1.28)))
    assert np.var(clipped) <= clipped_is_popoviciu_bound(0.80, 1.28) + 1e-12


def test_popoviciu_and_unclipped_variance_formulas() -> None:
    assert math.isclose(clipped_is_popoviciu_bound(0.80, 1.28), 0.0576, abs_tol=1e-12)
    v6 = unclipped_is_variance(6.0, 0.24)
    assert math.isclose(v6, math.expm1(2.88), rel_tol=1e-12)
    assert math.isclose(unclipped_ess_norm_theory(6.0, 0.24), math.exp(-2.88), rel_tol=1e-12)
    with pytest.raises(ValueError):
        clipped_is_popoviciu_bound(1.5, 1.0)


def test_dual_clip_surrogate_caps_negative_tail() -> None:
    rho = np.array([0.5, 1.0, 2.0, 50.0])
    adv_pos = np.array([1.0, 1.0, 1.0, 1.0])
    obj_pos, w_pos = dual_clip_surrogate(rho, adv_pos, eps_lo=0.20, eps_hi=0.28, dual_clip_c=3.0)
    assert np.allclose(obj_pos, [0.5, 1.0, 1.28, 1.28])
    assert np.all(w_pos <= 1.28 + 1e-12)

    adv_neg = np.array([-1.0, -1.0, -1.0, -1.0])
    obj_neg, w_neg = dual_clip_surrogate(rho, adv_neg, eps_lo=0.20, eps_hi=0.28, dual_clip_c=3.0)
    # Negative advantage capped below at -c = -3.0 (Ye et al. 2020)
    assert np.all(obj_neg >= -3.0 - 1e-12)
    assert np.all(w_neg <= 3.0 + 1e-12)


def test_ess_bounds_and_skew_monotonicity() -> None:
    equal = np.ones(16)
    ess_eq, norm_eq = compute_ess(equal)
    assert math.isclose(ess_eq, 16.0, rel_tol=1e-12)
    assert math.isclose(norm_eq, 1.0, rel_tol=1e-12)

    skewed = np.array([100.0] + [1.0] * 15)
    ess_sk, norm_sk = compute_ess(skewed)
    assert 1.0 <= ess_sk < 2.0
    assert norm_sk < norm_eq

    degenerate = np.array([50.0, 0.0, 0.0, 0.0])
    ess_deg, norm_deg = compute_ess(degenerate)
    assert math.isclose(ess_deg, 1.0, rel_tol=1e-12)
    assert math.isclose(norm_deg, 0.25, rel_tol=1e-12)


def test_ess_gate_and_kl_beta_controllers() -> None:
    cfg = ClipISConfig(tau_min=1, tau_max=8, ess_low=0.35, ess_high=0.60, kl_target=0.04)
    assert ess_adaptive_staleness_gate(6, ess_norm=0.80, kl_div=0.02, cfg=cfg) == 7
    assert ess_adaptive_staleness_gate(6, ess_norm=0.45, kl_div=0.04, cfg=cfg) == 6
    assert ess_adaptive_staleness_gate(6, ess_norm=0.25, kl_div=0.04, cfg=cfg) == 5
    assert ess_adaptive_staleness_gate(6, ess_norm=0.10, kl_div=0.04, cfg=cfg) == 4
    assert ess_adaptive_staleness_gate(1, ess_norm=0.05, kl_div=0.50, cfg=cfg) == 1

    b_up = update_kl_beta(0.04, kl_div=0.08, cfg=cfg)
    b_dn = update_kl_beta(0.04, kl_div=0.01, cfg=cfg)
    assert b_up > 0.04 > b_dn


def test_draft_sync_decay_monotonicity() -> None:
    a1 = draft_acceptance_rate(1, 0.24)
    a2 = draft_acceptance_rate(2, 0.24)
    a8 = draft_acceptance_rate(8, 0.24)
    a16 = draft_acceptance_rate(16, 0.24)
    assert a1 > a2 > a8 > a16
    spd2, _, ovhd2 = speculative_speedup_factor(2, 0.24)
    spd16, _, ovhd16 = speculative_speedup_factor(16, 0.24)
    assert spd2 > spd16
    assert ovhd2 > ovhd16


def test_simulation_determinism_and_core_claims() -> None:
    scen = SimScenario(name="t6", tau=6, cot_pareto_alpha=1.65, reward_noise_eta=0.0)
    r1 = run_simulation("clipis_async_rlvr", scen)
    r2 = run_simulation("clipis_async_rlvr", scen)
    assert r1.final_pass_at_1 == r2.final_pass_at_1
    assert r1.mean_is_variance == r2.mean_is_variance
    assert r1.pass_curve == r2.pass_curve
    assert not r1.collapsed and r1.final_pass_at_1 >= 0.88

    unbounded = run_simulation("unbounded_async", scen)
    unclipped = run_simulation("unclipped_is_async", scen)
    staleguard = run_simulation("staleguard_streamrl", scen)
    sync = run_simulation("sync_grpo", scen)

    assert unbounded.collapsed
    assert unclipped.collapsed and unclipped.mean_is_variance > 10.0
    assert r1.ttt_s is not None and staleguard.ttt_s is not None and sync.ttt_s is not None
    assert r1.ttt_s < staleguard.ttt_s < sync.ttt_s


def test_no_relative_imports_in_init() -> None:
    init_text = (LAB_DIR / "__init__.py").read_text(encoding="utf-8")
    assert "from ." not in init_text
