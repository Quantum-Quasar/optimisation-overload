"""Unit and parity tests for `cryptographic-watermark-detect-opt/`."""

from __future__ import annotations

import os
import random
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from simulator import (
    _erlang_upper_tail,
    apply_paraphrase_edits,
    detect_edit_resilient_gumbel,
    exact_exp_min_marginal,
    make_synthetic_token_distributions,
    run_full_benchmark,
    sample_exp_min_token,
    simulate_context_hash_baseline,
    simulate_kgw_baseline,
)


def test_exact_distortion_free_marginal():
    dists, _ = make_synthetic_token_distributions(20, vocab_size=16, seed=42)
    for p in dists:
        q = exact_exp_min_marginal(p)
        assert max(abs(a - b) for a, b in zip(p, q)) < 1e-14


def test_erlang_tail_monotonicity_and_bounds():
    p_low = _erlang_upper_tail(20, 10.0)
    p_mid = _erlang_upper_tail(20, 20.0)
    p_high = _erlang_upper_tail(20, 45.0)
    assert 0.0 <= p_high < p_mid < p_low <= 1.0
    assert p_high < 1e-4


def test_algo1_detects_paraphrased_and_rejects_null():
    dists, _ = make_synthetic_token_distributions(100, vocab_size=32, low_entropy_frac=0.3, seed=7)
    key, key_len = 12345, 16
    wm = [sample_exp_min_token(dists[t], key, (5 + t) % key_len) for t in range(100)]
    para = apply_paraphrase_edits(wm, 32, sub_rate=0.20, del_rate=0.04, ins_rate=0.04, rng=random.Random(99))
    p_wm, _, _ = detect_edit_resilient_gumbel(para, key, key_len, n_blocks=4, step_band=2)
    assert p_wm < 1e-4

    rng = random.Random(101)
    null_toks = [rng.randrange(32) for _ in range(100)]
    p_null, _, _ = detect_edit_resilient_gumbel(null_toks, key, key_len, n_blocks=4, step_band=2)
    assert p_null > 1e-2


def test_algo2_entropy_gating_improves_sample_efficiency():
    res = run_full_benchmark(seed=20261218)
    assert res.algo2_min_tokens_at_1e6 < res.algo1_min_tokens_at_1e6
    assert res.algo2_tpr_para_30pct >= res.algo1_tpr_para_30pct


def test_f1_kgw_logit_bias_distorts_perplexity():
    dists, _ = make_synthetic_token_distributions(80, vocab_size=32, low_entropy_frac=0.35, seed=11)
    f1 = simulate_kgw_baseline(dists, delta=4.0, gamma=0.25)
    assert f1["mean_tvd"] > 0.25
    assert f1["ppl_inflation_pct"] > 50.0


def test_f2_context_hash_collapses_under_paraphrasing():
    dists, _ = make_synthetic_token_distributions(120, vocab_size=32, low_entropy_frac=0.45, seed=20261218)
    f2 = simulate_context_hash_baseline(dists, context_k=4, sub_rate=0.25, n_trials=40, seed=20261221)
    assert f2["tpr_clean_at_1e4"] >= 0.85
    assert f2["tpr_paraphrased_at_1e4"] <= 0.35
