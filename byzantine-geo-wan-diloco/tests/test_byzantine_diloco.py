"""Unit and numerical-parity tests for `byzantine-geo-wan-diloco`."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from algorithms import (  # noqa: E402
    SimConfig,
    build_problem,
    cosine_similarity,
    geometric_median,
    global_loss,
    run_simulation,
    simulate_wan_wallclock,
    staleness_damped_lr,
    trimmed_mean,
)


def test_staleness_damped_lr_monotonicity_and_validation() -> None:
    lrs = [staleness_damped_lr(0.9, 0.65, float(t)) for t in [0, 1, 2, 4, 8]]
    for i in range(len(lrs) - 1):
        assert lrs[i] > lrs[i + 1] > 0.0
    assert abs(staleness_damped_lr(1.0, 0.5, 2.0) - 0.5) < 1e-15
    with pytest.raises(ValueError):
        staleness_damped_lr(0.9, 0.65, -1.0)


def test_trimmed_mean_exact_breakdown() -> None:
    honest = np.full((8, 6), 3.25, dtype=np.float64)
    corrupt = np.array([[1e7, -1e7, 5e6, -5e6, 1e8, -1e8], [9e6, -9e6, 4e6, -4e6, 8e7, -8e7]])
    combined = np.vstack([honest, corrupt])
    out = trimmed_mean(combined, trim_k=2)
    assert np.max(np.abs(out - 3.25)) < 1e-13


def test_geometric_median_symmetric_and_outlier_robust() -> None:
    pts = np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]], dtype=np.float64)
    gm = geometric_median(pts)
    assert np.linalg.norm(gm) < 1e-10
    # Single extreme outlier shifts geometric median minimally vs. arithmetic mean
    pts_out = np.vstack([pts, np.array([[1e5, 0.0]])])
    gm_out = geometric_median(pts_out)
    assert np.linalg.norm(gm_out) < 2.0


def test_cosine_similarity_identities() -> None:
    v = np.array([1.0, -2.0, 3.0])
    assert abs(cosine_similarity(v, v) - 1.0) < 1e-12
    assert abs(cosine_similarity(v, -v) + 1.0) < 1e-12
    assert abs(cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0]))) < 1e-12
    assert cosine_similarity(np.zeros(3), v) == 0.0


def test_problem_zero_mean_drift_and_exact_optimum() -> None:
    prob = build_problem(n_workers=20, byz_frac=0.25, dim=48, skew=0.7, seed=123)
    assert prob.n_byzantine == 5
    assert len(prob.honest_indices) == 15
    assert np.max(np.abs(np.mean(prob.drift_bias[prob.honest_indices], axis=0))) < 1e-13
    assert global_loss(prob, prob.theta_star) < 1e-14


def test_byzantine_51pct_strictly_crosses_half() -> None:
    prob = build_problem(n_workers=20, byz_frac=0.51, dim=32, skew=0.4, seed=42)
    assert 2 * prob.n_byzantine > prob.n_workers


def test_bit_exact_determinism() -> None:
    cfg = SimConfig(
        method="byzguard_delay_diloco",
        tau=4,
        skew=0.6,
        byz_frac=0.25,
        disconnect_prob=0.20,
        n_rounds=20,
        seed=99,
    )
    r1 = run_simulation(cfg)
    r2 = run_simulation(cfg)
    assert r1.final_loss == r2.final_loss
    assert r1.loss_history == r2.loss_history


def test_staleness_tau4_convergence_vs_baselines() -> None:
    r_bg = run_simulation(SimConfig(method="byzguard_delay_diloco", tau=4, skew=0.0, byz_frac=0.0))
    r_dc = run_simulation(SimConfig(method="dc_stream_diloco", tau=4, skew=0.0, byz_frac=0.0))
    r_uw = run_simulation(SimConfig(method="unweighted_async", tau=4, skew=0.0, byz_frac=0.0))
    assert not r_bg.diverged and r_bg.final_loss < 0.01
    assert r_dc.final_loss > 20.0
    assert r_uw.diverged


def test_noniid_skew07_beats_coord_median_on_minority_domain() -> None:
    r_bg = run_simulation(SimConfig(method="byzguard_delay_diloco", tau=1, skew=0.7, byz_frac=0.0))
    r_cm = run_simulation(SimConfig(method="coord_median", tau=1, skew=0.7, byz_frac=0.0))
    assert r_bg.final_loss < 0.01
    assert r_bg.minority_final_err < 0.05 * r_cm.minority_final_err


@pytest.mark.parametrize("attack", ["sign_flip", "scaled_attack", "label_flip"])
def test_combined_stress_all_attacks(attack: str) -> None:
    r_bg = run_simulation(
        SimConfig(
            method="byzguard_delay_diloco",
            tau=4,
            skew=0.6,
            byz_frac=0.25,
            attack=attack,
            disconnect_prob=0.20,
            seed=42,
        )
    )
    assert not r_bg.diverged
    assert r_bg.final_loss < 0.50
    assert r_bg.loss_ratio < 0.01
    assert r_bg.mean_byz_reputation < 0.35
    assert r_bg.mean_honest_reputation >= 0.90


def test_byzantine_impossibility_cliff_51pct() -> None:
    r_bg = run_simulation(
        SimConfig(method="byzguard_delay_diloco", tau=2, skew=0.4, byz_frac=0.51, attack="sign_flip")
    )
    assert r_bg.diverged


def test_wan_wallclock_multiround_hiding() -> None:
    wan_int8 = simulate_wan_wallclock(bytes_per_param=1.0)
    wan_int4 = simulate_wan_wallclock(bytes_per_param=0.5)
    assert wan_int8["byzguard_delay_diloco"].wan_hiding_pct > 85.0
    assert wan_int4["byzguard_delay_diloco"].wan_hiding_pct >= 99.9
    assert wan_int8["byzguard_delay_diloco"].speedup_vs_sync_ddp > 500.0
    assert (
        wan_int8["dc_stream_diloco"].total_wall_s
        / wan_int8["byzguard_delay_diloco"].total_wall_s
        > 3.0
    )
