"""Pytest unit & numerical parity tests for `dp-sgd-microbatch-clipping-accounting/`."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    compare_composition_accountants,
    rdp_subsampled_gaussian_single_step,
    rdp_to_dp_epsilon,
    run_dpsgd_privacy_utility,
    verify_ghost_vs_naive_parity,
)


def test_ghost_clipping_exact_fp64_parity_2d_and_3d() -> None:
    p = verify_ghost_vs_naive_parity(batch_size=64, seed=2026)
    assert p["norm_max_abs_err"] < 1e-12
    assert p["grad_w1_max_abs_err"] < 1e-13
    assert p["grad_w2_max_abs_err"] < 1e-13
    assert p["mb1_grad_w1_max_abs_err"] < 1e-13
    assert p["seq3d_norm_max_abs_err"] < 1e-12


def test_clipping_enforces_strict_l2_sensitivity_cap() -> None:
    for c_val in (0.5, 1.0, 2.5):
        p = verify_ghost_vs_naive_parity(batch_size=32, clip_c=c_val, seed=99)
        assert p["max_clipped_example_norm"] <= c_val + 1e-6


def test_ghost_clipping_memory_reduction_and_speedup_vs_microbatch1() -> None:
    p = verify_ghost_vs_naive_parity(batch_size=64, seed=2026)
    assert p["llm_4096_b256_naive_gib"] == pytest.approx(16.0)
    assert p["llm_4096_b256_ghost_gib"] == pytest.approx(0.0625)
    assert p["llm_4096_b256_mem_reduction_x"] == pytest.approx(256.0)
    assert p["ghost_vs_mb1_cpu_speedup_x"] > 3.0


def test_rdp_monotone_in_sigma_and_additive_in_steps() -> None:
    q = 0.01
    r_low_noise = rdp_subsampled_gaussian_single_step(q, sigma=0.8, alpha=16)
    r_high_noise = rdp_subsampled_gaussian_single_step(q, sigma=1.6, alpha=16)
    assert r_high_noise < r_low_noise

    eps_100, _ = rdp_to_dp_epsilon(q, sigma=1.1, steps=100, delta=1e-5)
    eps_500, _ = rdp_to_dp_epsilon(q, sigma=1.1, steps=500, delta=1e-5)
    assert eps_100 < eps_500


def test_rdp_tightly_dominates_basic_and_advanced_composition() -> None:
    rows = compare_composition_accountants(q=256.0 / 50000.0, sigma=1.1, delta=1e-5)
    by_t = {r["steps"]: r for r in rows}
    assert by_t[1000]["rdp_eps"] < 1.5
    assert by_t[1000]["rdp_tighter_vs_basic_x"] > 1000.0
    assert by_t[5000]["rdp_eps"] < 2.5
    assert by_t[5000]["rdp_tighter_vs_adv_x"] > 10000.0


def test_privacy_utility_tradeoff_and_sub_1_eps_accuracy() -> None:
    pu = run_dpsgd_privacy_utility(seed=2026)
    assert pu["ghost_sigma_1.1"]["val_acc_pct"] > 85.0
    assert pu["ghost_sigma_1.1"]["rdp_eps_delta_1e5"] < 1.0
    assert pu["ghost_sigma_2.0"]["val_acc_pct"] > 84.0
    assert pu["ghost_sigma_2.0"]["rdp_eps_delta_1e5"] < 0.30


def test_graveyard_overclipping_collapses_utility() -> None:
    pu = run_dpsgd_privacy_utility(seed=2026)
    assert pu["overclipped_c0.01"]["val_acc_pct"] < 55.0


def test_graveyard_batch_clipping_has_invalid_dp_guarantee() -> None:
    pu = run_dpsgd_privacy_utility(seed=2026)
    assert not math.isfinite(pu["batch_clip_invalid_dp"]["rdp_eps_delta_1e5"])
