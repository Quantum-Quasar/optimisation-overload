"""Unit, mathematical-invariant, and falsification tests for online-conformal-agent-ood."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from algorithms import (  # noqa: E402
    calibrate_static_split_crc,
    run_discounted_adacrc_kkt,
    run_online_crc_kkt,
    run_static_thresholds,
    run_uncoupled_per_stage_aci,
    solve_kkt_closed_form_beta1,
    solve_kkt_stage_budgets,
)
from simulator import STREAM_NAMES, generate_stream  # noqa: E402


def test_kkt_exactness_and_cauchy_schwarz_dominance() -> None:
    alpha = 0.05
    sensitivities = [0.120, 1.100, 8.4256]
    eps_cf = solve_kkt_closed_form_beta1(alpha, sensitivities)
    eps_bis, _, kkt_res = solve_kkt_stage_budgets(alpha, sensitivities, betas=[1.0, 1.0, 1.0])

    assert kkt_res <= 1e-12
    assert float(np.max(np.abs(eps_cf - eps_bis))) <= 1e-12
    assert abs(float(np.sum(eps_cf)) - alpha) <= 1e-14

    cost_kkt = float(np.sum(np.asarray(sensitivities) / eps_cf))
    cost_eq = float(np.sum(np.asarray(sensitivities) / (alpha / 3.0)))
    assert cost_kkt < 0.65 * cost_eq  # -36.16% strictly below equal split


def test_kkt_general_beta_and_box_constraints() -> None:
    eps, _, kkt_res = solve_kkt_stage_budgets(
        0.05,
        [0.12, 1.10, 8.42],
        betas=[1.2, 1.0, 0.8],
        eps_min=[0.002, 0.005, 0.010],
        eps_max=[0.020, 0.030, 0.045],
    )
    assert kkt_res <= 1e-12
    assert abs(float(np.sum(eps)) - 0.05) <= 1e-12
    assert np.all(eps >= np.array([0.002, 0.005, 0.010]) - 1e-12)
    assert np.all(eps <= np.array([0.020, 0.030, 0.045]) + 1e-12)


def test_telescoping_bound_and_threshold_invariance_adversarial() -> None:
    """Verify Theorem 1b, Theorem 2, and Theorem 3a on an extreme 100% OOD adversarial stream."""
    stream = generate_stream("abrupt_shift", T=1000, seed=42, fixed_ood_prob=1.0)
    alpha = 0.05
    gamma = 0.04
    lam_init = 0.35
    lam_safe = 1.0

    res = run_online_crc_kkt(
        stream, alpha=alpha, gamma=gamma, lambda_init=lam_init, lambda_safe=lam_safe
    )
    assert float(res.lambdas.min()) >= 0.0
    assert float(res.lambdas.max()) <= lam_safe + gamma * (1.0 - alpha) + 1e-12

    theo_bound = alpha + (lam_safe + gamma * (1.0 - alpha) - lam_init) / (gamma * len(stream))
    assert res.mean_risk <= theo_bound + 1e-12


def test_determinism_across_repeated_runs() -> None:
    s1 = generate_stream("bursty_ood", T=400, seed=20261218)
    s2 = generate_stream("bursty_ood", T=400, seed=20261218)
    r1 = run_online_crc_kkt(s1, alpha=0.05, gamma=0.035)
    r2 = run_online_crc_kkt(s2, alpha=0.05, gamma=0.035)
    assert np.array_equal(r1.losses_e2e, r2.losses_e2e)
    assert np.array_equal(r1.costs_per_1k, r2.costs_per_1k)
    assert np.array_equal(r1.lambdas, r2.lambdas)


def test_algorithms_and_dead_ends_on_abrupt_shift() -> None:
    cal = generate_stream("abrupt_shift", T=500, seed=20262217, fixed_ood_prob=0.05)
    tau_r, tau_c, tau_m = calibrate_static_split_crc(cal, alpha=0.05)

    stream = generate_stream("abrupt_shift", T=1500, seed=20261218)
    alg1 = run_online_crc_kkt(stream, alpha=0.05, gamma=0.035, use_kkt=True)
    alg2 = run_discounted_adacrc_kkt(stream, alpha=0.05, gamma_base=0.030, gamma_max=0.120)
    naive = run_online_crc_kkt(stream, alpha=0.05, gamma=0.035, use_kkt=False)
    static = run_static_thresholds(stream, tau_r, tau_c, tau_m, alpha=0.05)
    tiny = run_online_crc_kkt(stream, alpha=0.05, gamma=0.0005, use_kkt=True)
    huge = run_online_crc_kkt(stream, alpha=0.05, gamma=0.35, use_kkt=True)
    uncoupled = run_uncoupled_per_stage_aci(stream, alpha=0.05, gamma=0.035)

    # Alg 1 beats Naive ACI on cost while holding risk
    assert alg1.mean_cost_per_1k < 0.88 * naive.mean_cost_per_1k
    # Alg 2 beats Alg 1 on peak rolling risk
    assert alg2.peak_rolling_risk_200 < alg1.peak_rolling_risk_200
    # Dead ends cleanly fail
    assert static.mean_risk > 0.085
    assert tiny.mean_risk > 0.085
    assert huge.threshold_oscillation > 7.0 * alg1.threshold_oscillation
    assert huge.mean_cost_per_1k > 1.35 * alg1.mean_cost_per_1k
    assert uncoupled.mean_risk > 0.120


def test_all_four_streams_exist_and_stay_valid() -> None:
    assert len(STREAM_NAMES) == 4
    for sname in STREAM_NAMES:
        stream = generate_stream(sname, T=200, seed=123)
        assert len(stream) == 200
        assert all(0.0 <= q.ood_prob <= 1.0 for q in stream)
