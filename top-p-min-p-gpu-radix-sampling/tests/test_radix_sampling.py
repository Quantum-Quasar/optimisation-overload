"""Unit and parity tests for top-p-min-p-gpu-radix-sampling."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulator import (
    evaluate_sampling,
    float32_to_sortable_uint32,
    fused_radix_topp_minp,
    make_high_entropy_logits,
    make_peaked_llm_logits,
)


def test_ieee754_sortable_uint32_order_preserving():
    vals = [-1000.0, -12.5, -1e-6, -0.0, 0.0, 1e-6, 0.5, 12.5, 1000.0]
    keys = [float32_to_sortable_uint32(v) for v in vals]
    assert keys == sorted(keys)
    # Strictly increasing for strictly distinct non-zero floats
    assert float32_to_sortable_uint32(-1.0) < float32_to_sortable_uint32(0.0) < float32_to_sortable_uint32(1.0)


def test_exact_parity_peaked_and_flat_distributions():
    for logits, min_p in [
        (make_peaked_llm_logits(32000, seed=1), 0.05),
        (make_high_entropy_logits(32000, seed=2), 0.0),
    ]:
        res = evaluate_sampling(logits, top_p=0.9, min_p=min_p)
        assert res["fused_radix"].token_set_mismatches == 0
        assert res["fused_radix"].tvd_vs_exact < 1e-12
        assert res["dual_pivot"].token_set_mismatches == 0
        assert res["dual_pivot"].tvd_vs_exact < 1e-12


def test_fused_radix_beats_full_sort_by_over_4x():
    res = evaluate_sampling(make_peaked_llm_logits(128256, seed=42), top_p=0.9, min_p=0.05)
    assert res["d1_full_sort"].latency_us / res["fused_radix"].latency_us >= 4.0
    assert res["d1_full_sort"].hbm_bytes / res["fused_radix"].hbm_bytes >= 8.0


def test_dual_pivot_single_pass_beats_two_pass_radix():
    res = evaluate_sampling(make_peaked_llm_logits(128256, seed=42), top_p=0.9, min_p=0.05)
    assert res["dual_pivot"].hbm_bytes < res["fused_radix"].hbm_bytes * 0.60
    assert res["dual_pivot"].latency_us < res["fused_radix"].latency_us


def test_d2_fixed_top64_fails_on_flat_logits():
    res = evaluate_sampling(make_high_entropy_logits(32000, seed=7), top_p=0.9, min_p=0.0)
    assert res["d2_fixed_top64"].tvd_vs_exact > 0.50
    assert res["d2_fixed_top64"].token_set_mismatches > 100


def test_min_p_always_preserves_argmax():
    logits = [-10.0] * 1000
    logits[333] = 5.0
    dist, _, _ = fused_radix_topp_minp(logits, top_p=0.9, min_p=0.99)
    assert 333 in dist and abs(dist[333] - 1.0) < 1e-12
