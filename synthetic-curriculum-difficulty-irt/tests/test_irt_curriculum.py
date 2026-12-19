"""Unit and numerical-parity tests for `synthetic-curriculum-difficulty-irt/`."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    eap_update_theta,
    irt_2pl_fisher_info,
    irt_2pl_prob,
    run_full_benchmark,
    select_flop_optimal_difficulty,
    synthesis_and_verify_flops,
)


def test_irt_2pl_peak_fisher_at_matched_difficulty():
    theta, a = 0.75, 1.8
    peak = irt_2pl_fisher_info(theta, a, theta)
    assert abs(peak - (a * a) / 4.0) < 1e-14
    for offset in (-2.0, -0.5, 0.5, 2.0):
        assert irt_2pl_fisher_info(theta, a, theta + offset) < peak


def test_irt_2pl_prob_symmetry():
    p_pos = irt_2pl_prob(1.0, 1.5, 0.0)
    p_neg = irt_2pl_prob(-1.0, 1.5, 0.0)
    assert abs((p_pos + p_neg) - 1.0) < 1e-14


def test_eap_update_moves_toward_observations():
    obs_pass = [(1.5, 0.0, 1)] * 8
    obs_fail = [(1.5, 0.0, 0)] * 8
    m_pass, sd_pass = eap_update_theta(0.0, 1.0, obs_pass)
    m_fail, sd_fail = eap_update_theta(0.0, 1.0, obs_fail)
    assert m_pass > 0.5
    assert m_fail < -0.5
    assert sd_pass < 1.0 and sd_fail < 1.0


def test_flop_aware_router_shifts_below_high_theta():
    b_opt, eff_opt = select_flop_optimal_difficulty(2.0, 1.5)
    eff_matched = irt_2pl_fisher_info(2.0, 1.5, 2.0) / synthesis_and_verify_flops(2.0)
    assert b_opt < 2.0
    assert eff_opt > eff_matched * 1.20


def test_curriculum_algorithms_beat_all_falsified_baselines():
    res = run_full_benchmark()
    assert res["algo1_vs_f1_info_per_flop_x"] > 6.0
    assert res["algo1_vs_f2_info_per_flop_x"] > 25.0
    assert res["algo1_vs_f3_info_per_flop_x"] > 2.5
    assert res["algo2_vs_f1_info_per_flop_x"] > 6.0
