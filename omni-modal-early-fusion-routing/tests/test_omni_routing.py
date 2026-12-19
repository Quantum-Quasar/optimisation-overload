"""Unit and parity tests for `omni-modal-early-fusion-routing/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

import simulator as sim


def test_sinkhorn_fp64_marginal_conservation() -> None:
    p = sim.verify_sinkhorn_marginal_parity(n_tokens=128, n_experts=8, seed=123)
    assert p["max_row_err"] < 1e-11
    assert p["max_col_err"] < 1e-11
    assert p["total_mass_err"] < 1e-11


def test_mod_sinkhorn_zero_minority_drop_and_full_fusion() -> None:
    res = sim.run_all_policies(n_batches=4, n_experts=16, seed=7)
    a1 = res["algo1_mod_sinkhorn"]
    assert a1.minority_drop_rate == 0.0
    assert a1.overall_drop_rate == 0.0
    assert a1.cross_modal_fusion_score == 1.0
    assert a1.expert_load_cv < 0.02


def test_infobudget_cuts_flops_over_2x_without_minority_drop() -> None:
    res = sim.run_all_policies(n_batches=4, n_experts=16, seed=7)
    a2 = res["algo2_infobudget_omni"]
    assert a2.minority_drop_rate == 0.0
    assert a2.effective_flops_ratio < 0.48
    assert a2.cross_modal_fusion_score == 1.0


def test_f1_global_topk_suffers_minority_collapse() -> None:
    res = sim.run_all_policies(n_batches=4, n_experts=16, seed=7)
    f1 = res["f1_global_topk"]
    a1 = res["algo1_mod_sinkhorn"]
    assert f1.minority_drop_rate > 0.35
    assert f1.semantic_loss > a1.semantic_loss * 1.8


def test_f2_hard_siloed_zero_fusion_and_high_imbalance() -> None:
    res = sim.run_all_policies(n_batches=4, n_experts=16, seed=7)
    f2 = res["f2_hard_siloed"]
    assert f2.cross_modal_fusion_score == 0.0
    assert f2.expert_load_cv > 0.90


def test_f3_uniform_random_pruning_destroys_text_audio() -> None:
    res = sim.run_all_policies(n_batches=4, n_experts=16, seed=7)
    f3 = res["f3_uniform_random_prune"]
    a2 = res["algo2_infobudget_omni"]
    assert f3.minority_drop_rate > 0.40
    assert f3.semantic_loss > a2.semantic_loss * 1.8
