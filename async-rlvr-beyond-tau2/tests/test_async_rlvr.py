"""Unit & Numerical-Parity Tests for `async-rlvr-beyond-tau2`."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from algorithms import (
    DraftCoEvolutionState,
    eagle3_latency_crossover_alpha,
    eagle3_speedup_from_alpha,
    evaluate_is_estimators_monte_carlo,
    exact_raw_is_variance,
    exact_rejection_sampling_marginal,
    kantorovich_ess_lower_bound,
    kish_ess_fraction,
    lossy_unverified_draft_tvd,
    vtrace_kltrust_step_gate,
)
from cluster_sim import (
    B200_64,
    H100_64,
    MODEL_32B,
    MODEL_70B,
    AsyncRLVRConfig,
    run_async_rlvr_simulation,
)


def test_kantorovich_ess_lower_bound_exact():
    floor = kantorovich_ess_lower_bound(0.45, 1.35)
    assert math.isclose(floor, 0.75, rel_tol=1e-12)
    # Worst-case two-point distribution placing weights at endpoints a=0.45, b=1.35
    # achieves exact equality when fraction p = b/(a+b) is at a and 1-p is at b
    w = np.array([0.45] * 300 + [1.35] * 100, dtype=np.float64)
    ess = kish_ess_fraction(w)
    assert math.isclose(ess, 0.75, abs_tol=1e-12)


def test_kish_ess_scale_invariance():
    rng = np.random.default_rng(7)
    w = rng.uniform(0.45, 1.35, size=500)
    assert math.isclose(kish_ess_fraction(w), kish_ess_fraction(17.3 * w), rel_tol=1e-12)


def test_exact_rejection_sampling_tvd_zero():
    rng = np.random.default_rng(99)
    for _ in range(50):
        p = rng.dirichlet(np.ones(64))
        q = rng.dirichlet(np.ones(64))
        out, tvd, alpha = exact_rejection_sampling_marginal(p, q)
        assert tvd < 1e-14
        assert np.allclose(out, p, atol=1e-14)
        assert 0.0 <= alpha <= 1.0
        assert lossy_unverified_draft_tvd(p, q) > 0.05


def test_coevolve_vs_frozen_draft_alpha():
    coev = DraftCoEvolutionState(mode="coevolve_exact")
    froz = DraftCoEvolutionState(mode="frozen_exact")
    alpha_lat = eagle3_latency_crossover_alpha(batch_size=64.0)

    for _ in range(60):
        a_c, tvd_c = coev.step_update(step_policy_kl=0.14, tau_draft=6.0)
        a_f, tvd_f = froz.step_update(step_policy_kl=0.14, tau_draft=6.0)
        assert tvd_c == 0.0
        assert tvd_f == 0.0

    assert coev.alpha >= 0.75
    assert coev.alpha > alpha_lat + 0.25
    assert froz.alpha < alpha_lat


def test_monte_carlo_vtrace_beats_raw_and_seq_trunc():
    res = evaluate_is_estimators_monte_carlo(tau=6.0, kl_per_step=0.24, seq_len=4096, seed=42)
    raw = res["raw_unclipped_is"]
    tr = res["naive_seq_hard_truncation"]
    vt = res["vtrace_kltrust_rlvr"]

    assert vt.ess_fraction >= vt.kantorovich_ess_floor
    assert vt.kept_trajectory_fraction == 1.0
    assert vt.is_variance < 0.10
    assert raw.is_variance > 5.0
    assert tr.kept_trajectory_fraction < 0.05


def test_raw_is_variance_matches_tau6_cliff():
    var6 = exact_raw_is_variance(tau=6.0, kl_per_step=0.24)
    assert 16.5 <= var6 <= 17.5


def test_kl_trust_step_gate_monotonic():
    g2 = vtrace_kltrust_step_gate(tau=2.0, kl_per_step=0.24)
    g6 = vtrace_kltrust_step_gate(tau=6.0, kl_per_step=0.24)
    g16 = vtrace_kltrust_step_gate(tau=16.0, kl_per_step=0.24)
    assert g2 == 1.0
    assert g6 >= g16
    assert 0.25 <= g16 < 1.0


@pytest.mark.parametrize("tau", [4, 6, 8])
def test_vtrace_coevolve_stable_across_tau_4_6_8(tau: int):
    cfg = AsyncRLVRConfig(
        name=f"test_tau_{tau}",
        cluster=H100_64,
        model=MODEL_70B,
        target_tau=tau,
        is_mode="vtrace_kltrust",
        draft_mode="coevolve_exact",
    )
    res = run_async_rlvr_simulation(cfg)
    assert not res.collapsed
    assert res.reached_target
    assert res.final_pass1 >= 0.94
    assert res.min_ess_frac >= 0.75
    assert res.final_alpha >= 0.75
    assert res.max_emitted_tvd == 0.0


def test_dead_ends_falsified_on_b200_32b():
    d1 = run_async_rlvr_simulation(
        AsyncRLVRConfig(name="d1", cluster=B200_64, model=MODEL_32B, target_tau=6, is_mode="raw_unclipped")
    )
    d2 = run_async_rlvr_simulation(
        AsyncRLVRConfig(name="d2", cluster=B200_64, model=MODEL_32B, target_tau=6, is_mode="naive_seq_trunc")
    )
    d4 = run_async_rlvr_simulation(
        AsyncRLVRConfig(name="d4", cluster=B200_64, model=MODEL_32B, target_tau=6, draft_mode="lossy_unverified")
    )
    assert d1.collapsed and d1.final_pass1 <= 0.05
    assert not d2.reached_target and d2.mean_kept_traj_frac < 0.05
    assert d4.collapsed and d4.final_pass1 <= 0.05


def test_eagle3_speedup_monotonic_in_alpha():
    s_hi = eagle3_speedup_from_alpha(batch_size=32.0, alpha=0.78)
    s_lo = eagle3_speedup_from_alpha(batch_size=32.0, alpha=0.30)
    assert s_hi > 2.5
    assert s_hi > 2.0 * s_lo
