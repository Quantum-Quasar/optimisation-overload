"""Unit and parity tests for byzantine-geo-wan-diloco."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from algorithms import (  # noqa: E402
    SimConfig,
    cosine_similarity,
    geometric_median,
    run_simulation,
    simulate_wan_wallclock,
    staleness_damped_lr,
    trimmed_mean,
)


def test_staleness_damped_lr_monotone():
    lrs = [staleness_damped_lr(0.9, 0.65, float(t)) for t in (0, 1, 2, 4, 8)]
    assert all(lrs[i] > lrs[i + 1] > 0.0 for i in range(len(lrs) - 1))


def test_trimmed_mean_ignores_outliers():
    x = np.array([[1.0, 2.0], [1.1, 1.9], [0.9, 2.1], [1.0, 2.0], [1e6, -1e6]])
    tm = trimmed_mean(x, trim_k=1)
    assert np.allclose(tm, [1.0, 2.0], atol=0.1)


def test_geometric_median_robust():
    x = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [100.0, 100.0]])
    gm = geometric_median(x)
    assert np.linalg.norm(gm) < 0.1


def test_cosine_similarity_bounds():
    a = np.array([1.0, 2.0, 3.0])
    assert abs(cosine_similarity(a, a) - 1.0) < 1e-12
    assert abs(cosine_similarity(a, -a) + 1.0) < 1e-12


def test_combined_stress_resilience():
    r = run_simulation(SimConfig(method="byzguard_delay_diloco", tau=4, skew=0.6, byz_frac=0.25, attack="sign_flip"))
    assert not r.diverged
    assert r.final_loss < 0.20
    assert r.mean_byz_reputation < 0.10


def test_minority_domain_preservation():
    bg = run_simulation(SimConfig(method="byzguard_delay_diloco", tau=2, skew=0.7, byz_frac=0.0))
    cm = run_simulation(SimConfig(method="coord_median", tau=2, skew=0.7, byz_frac=0.0))
    assert bg.minority_final_err < 0.05
    assert bg.minority_final_err < cm.minority_final_err / 10.0


def test_byzantine_scaled_attack_and_cliff():
    r40 = run_simulation(SimConfig(method="byzguard_delay_diloco", tau=2, skew=0.4, byz_frac=0.40, attack="scaled_attack"))
    r51 = run_simulation(SimConfig(method="byzguard_delay_diloco", tau=2, skew=0.4, byz_frac=0.51, attack="scaled_attack"))
    assert not r40.diverged and r40.final_loss < 0.50
    assert r51.diverged


def test_wan_hiding_speedup():
    wan = simulate_wan_wallclock()
    assert wan["byzguard_delay_diloco"].wan_hiding_pct > 80.0
    assert wan["byzguard_delay_diloco"].speedup_vs_sync_ddp > 400.0
