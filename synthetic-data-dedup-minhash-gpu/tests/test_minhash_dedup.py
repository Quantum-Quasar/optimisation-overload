"""Unit and parity tests for `synthetic-data-dedup-minhash-gpu/`."""

import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    minhash_collision_prob,
    model_10t_token_scale,
    optimize_minhash_bands,
    simhash_collision_prob,
    simulate_hybrid_cascade_corpus,
    verify_pivot_chaining_exact_parity,
)


def test_minhash_collision_boundary_values():
    assert minhash_collision_prob(0.0, 10, 8) == pytest.approx(0.0)
    assert minhash_collision_prob(1.0, 10, 8) == pytest.approx(1.0)
    assert minhash_collision_prob(0.5, 1, 1) == pytest.approx(0.5)


def test_simhash_collision_monotonicity():
    p_low = simhash_collision_prob(0.25, 32, 16)
    p_mid = simhash_collision_prob(0.75, 32, 16)
    p_hi = simhash_collision_prob(0.94, 32, 16)
    assert 0.0 <= p_low < p_mid < p_hi <= 1.0


def test_band_optimizer_respects_budget_and_beats_f2():
    opt = optimize_minhash_bands(k_max=128, s_dup=0.85, s_bg=0.30, min_recall=0.95)
    assert opt["k_used"] <= 128.0
    assert opt["dup_recall"] >= 0.95
    f2_fp = minhash_collision_prob(0.30, 20, 5)
    assert opt["bg_fp_rate"] < f2_fp / 100.0


def test_pivot_chaining_zero_mismatches():
    piv = verify_pivot_chaining_exact_parity(bucket_sizes=(4, 16, 40))
    assert piv["component_mismatches"] == 0.0
    assert piv["mega_bucket_work_reduction_x"] == pytest.approx(5000.0)


def test_10t_scale_work_reduction():
    sc = model_10t_token_scale(b_opt=12, r_opt=10)
    assert sc["n_docs_10t"] == pytest.approx(1e10)
    assert sc["algo1_vs_f1_work_reduction_x"] > 1e8


def test_hybrid_cascade_beats_lexical_only():
    hyb = simulate_hybrid_cascade_corpus(n_pairs=1500, b_opt=12, r_opt=10, seed=99)
    assert hyb["algo2_hybrid_semantic_recall_exact"] > 0.85
    assert hyb["f3_lexical_only_semantic_recall_exact"] < 0.01


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        minhash_collision_prob(1.2, 8, 8)
    with pytest.raises(ValueError):
        minhash_collision_prob(0.5, 0, 8)
