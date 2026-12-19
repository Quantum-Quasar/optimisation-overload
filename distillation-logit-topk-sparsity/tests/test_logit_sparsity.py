"""Unit and parity tests for `distillation-logit-topk-sparsity/`."""

import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    VOCAB_SIZE_DEFAULT,
    adaptive_topk_select,
    bytes_per_token_model,
    dual_tail_bucket_kl,
    renormalized_zero_tail_eval,
    topk_tail_bucket_kl,
    zipf_teacher_probs,
)


def test_mass_conservation_exact():
    p = zipf_teacher_probs(4096, alpha=1.5)
    m1 = topk_tail_bucket_kl(p, k=64)
    m2 = dual_tail_bucket_kl(p, k=64, k2=512)
    assert m1["mass_err"] < 1e-14
    assert m2["mass_err"] < 1e-14


def test_kl_exact_respects_tight_and_loose_bounds():
    for alpha in (1.25, 1.6, 2.2):
        p = zipf_teacher_probs(8192, alpha=alpha)
        m = topk_tail_bucket_kl(p, k=32)
        assert 0.0 <= m["kl_exact"] <= m["kl_tight_bound"] + 1e-12
        assert m["kl_tight_bound"] <= m["kl_loose_bound"] + 1e-12


def test_dual_tail_strictly_improves_over_single_tail():
    p = zipf_teacher_probs(8192, alpha=1.3)
    m_single = topk_tail_bucket_kl(p, k=64)
    m_dual = dual_tail_bucket_kl(p, k=64, k2=512)
    assert m_dual["kl_dual_exact"] < m_single["kl_exact"]


def test_adaptive_k_grows_for_higher_entropy():
    p_peaked = zipf_teacher_probs(4096, alpha=2.2)
    p_flat = zipf_teacher_probs(4096, alpha=1.25)
    k_peaked = adaptive_topk_select(p_peaked, tau_tail=0.05, k_min=8, k_max=256)
    k_flat = adaptive_topk_select(p_flat, tau_tail=0.05, k_min=8, k_max=256)
    assert k_flat > k_peaked


def test_bandwidth_compression_over_100x():
    bw6 = bytes_per_token_model(VOCAB_SIZE_DEFAULT, k_avg=64.0, bytes_per_entry=6, tail_header_bytes=4)
    bw4 = bytes_per_token_model(VOCAB_SIZE_DEFAULT, k_avg=64.0, bytes_per_entry=4, tail_header_bytes=8)
    assert bw6["bandwidth_compression_x"] > 600.0
    assert bw4["bandwidth_compression_x"] > 900.0


def test_f2_zero_tail_infinite_kl_and_inflation():
    p = zipf_teacher_probs(4096, alpha=1.4)
    f2 = renormalized_zero_tail_eval(p, k=32)
    assert f2["kl_is_infinite"] == 1.0
    assert f2["top_prob_inflation_x"] > 1.0


def test_invalid_k_raises():
    p = zipf_teacher_probs(128, alpha=1.5)
    with pytest.raises(ValueError):
        topk_tail_bucket_kl(p, k=128)
    with pytest.raises(ValueError):
        dual_tail_bucket_kl(p, k=64, k2=64)
