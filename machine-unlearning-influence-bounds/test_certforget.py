"""Thorough pytest suite for `machine-unlearning-influence-bounds` (`CertForget-NPO`)."""

from __future__ import annotations

import pytest

from sim import run_ridge_certified_unlearning, run_unlearning_benchmark


def test_ridge_sherman_morrison_fp64_exact_parity():
    res = run_ridge_certified_unlearning(N=1000, N_forget=50, d=32, lam=5.0, seed=2026)
    assert res["sherman_morrison_rel_l2"] < 1e-13
    assert res["first_order_inf_rel_l2"] > 1e-2


def test_certforget_npo_matches_retrain_pareto_at_low_compute():
    out = run_unlearning_benchmark(seed=2026)
    npo = out["methods"]["certforget_npo"]
    assert npo["retain_test_acc"] == 1.0
    assert npo["forget_acc"] == 0.0
    assert npo["forget_quality"] == 1.0
    assert npo["rel_compute_vs_retrain"] < 0.05


def test_influence_newton_closely_tracks_retrain_weights():
    out = run_unlearning_benchmark(seed=2026)
    newt = out["methods"]["influence_newton"]
    assert newt["retain_test_acc"] == 1.0
    assert newt["forget_quality"] == 1.0
    assert newt["param_rel_l2_vs_retrain"] < 0.20
    assert newt["rel_compute_vs_retrain"] < 0.01


def test_naive_ga_catastrophic_divergence_and_retain_collapse():
    out = run_unlearning_benchmark(seed=2026)
    ga = out["methods"]["naive_ga"]
    orig = out["methods"]["full_original"]
    assert ga["weight_norm"] > 8.0 * orig["weight_norm"]
    assert ga["retain_test_acc"] < 0.65
    assert ga["param_rel_l2_vs_retrain"] > 10.0


def test_random_label_ft_corrupts_retain_accuracy():
    out = run_unlearning_benchmark(seed=2026)
    rl = out["methods"]["random_label_ft"]
    assert rl["retain_test_acc"] < 0.40


def test_kl_anchor_strictly_reduces_npo_parameter_drift():
    out = run_unlearning_benchmark(seed=2026)
    npo = out["methods"]["certforget_npo"]
    unanc = out["methods"]["unanchored_npo"]
    assert npo["param_rel_l2_vs_retrain"] < unanc["param_rel_l2_vs_retrain"]
    assert npo["weight_norm"] < unanc["weight_norm"]


def test_full_original_memorizes_forget_set():
    out = run_unlearning_benchmark(seed=2026)
    orig = out["methods"]["full_original"]
    ret = out["methods"]["full_retrain"]
    assert orig["forget_acc"] > 0.95
    assert ret["forget_acc"] == 0.0


def test_benchmark_determinism():
    o1 = run_unlearning_benchmark(seed=2026)
    o2 = run_unlearning_benchmark(seed=2026)
    assert o1 == o2
