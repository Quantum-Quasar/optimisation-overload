"""Unit and parity tests for reward-model-ensemble-disagree-al."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import ActiveLearningConfig, run_al_strategy, run_full_benchmark


def test_deterministic_reproducibility():
    cfg = ActiveLearningConfig(max_labels=160)
    r1 = run_al_strategy("A2", "diverse_bald_dpp", cfg)
    r2 = run_al_strategy("A2", "diverse_bald_dpp", cfg)
    assert r1.labels_to_target == r2.labels_to_target
    assert r1.final_acc_at_120 == r2.final_acc_at_120


def test_five_x_label_compute_reduction():
    cfg = ActiveLearningConfig()
    res = run_full_benchmark(cfg)
    assert res["algo2"].reached_target
    assert res["f1"].labels_to_target >= 5 * res["algo2"].labels_to_target


def test_epistemic_avoids_aleatoric_noise_trap():
    cfg = ActiveLearningConfig()
    res = run_full_benchmark(cfg)
    assert res["f2"].aleatoric_query_frac_120 >= 0.70
    assert res["algo1"].aleatoric_query_frac_120 <= 0.05
    assert res["algo2"].aleatoric_query_frac_120 <= 0.05


def test_diverse_bald_eliminates_clone_redundancy():
    cfg = ActiveLearningConfig()
    res = run_full_benchmark(cfg)
    assert res["algo2"].mean_batch_redundancy_120 < res["f3"].mean_batch_redundancy_120 - 0.15
    assert res["algo2"].labels_to_target < res["f3"].labels_to_target


def test_algo2_accuracy_at_120_beats_all_baselines():
    cfg = ActiveLearningConfig()
    res = run_full_benchmark(cfg)
    a2_acc = res["algo2"].final_acc_at_120
    assert a2_acc > res["f1"].final_acc_at_120 + 0.20
    assert a2_acc > res["f2"].final_acc_at_120 + 0.20
