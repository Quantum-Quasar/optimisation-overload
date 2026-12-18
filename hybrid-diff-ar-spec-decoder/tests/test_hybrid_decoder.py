"""Unit and numerical-parity tests for `hybrid-diff-ar-spec-decoder/`."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from diff_spec_exact import (
    benchmark_asymmetric_syntax_pairs,
    benchmark_coupled_carry_chain,
    exact_block_joint_verification_audit,
    exact_single_step_verified_dist,
    total_variation_distance,
    verify_prefix_kv_freezing_parity,
)
from roofline import (
    B200_TP2,
    H100_TP4,
    ar_step_ms,
    artree_round_ms,
    diffspec_round_ms,
    dual_head_round_ms,
    is_verify_compute_bound,
)
from span_router import (
    build_mixed_stream,
    diffspec_expected_tokens,
    entropy_morph_tree_stats,
    roofline_crossover_inversion_audit,
    simulate_stream,
)


def test_prefix_kv_freezing_exact_parity() -> None:
    res = verify_prefix_kv_freezing_parity(prefix_len=128, block_size=16, d_head=64, seed=42)
    assert res["max_abs_err"] < 1e-14
    assert res["flop_reduction_ratio"] == pytest.approx(9.0)


def test_exact_single_step_rejection_sampling_tvd_zero() -> None:
    rng = np.random.default_rng(123)
    for _ in range(50):
        p = rng.dirichlet(np.ones(16))
        q = rng.dirichlet(np.ones(16) * 0.3)
        out = exact_single_step_verified_dist(p, q)
        assert total_variation_distance(p, out) < 1e-15


def test_exact_block_joint_verification_tvd_and_mc() -> None:
    ex = exact_block_joint_verification_audit(block_size=3, vocab_size=4, coupling_strength=2.8, seed=202805)
    assert ex["max_single_step_tvd"] < 1e-15
    assert ex["joint_tvd_verified"] < 1e-15
    assert ex["joint_tvd_unverified"] > 0.40
    assert ex["mc_chi2_pval"] > 0.01


def test_dead_end_1_unverified_carry_chain_and_syntax_pairs() -> None:
    cc = benchmark_coupled_carry_chain(chain_len=8, n_trials=1000, seed=7)
    assert cc.unverified_exact_match < 0.05
    assert cc.verified_exact_match == 1.0
    assert cc.verified_tvd == 0.0
    assert cc.unverified_tvd > 0.95

    sp = benchmark_asymmetric_syntax_pairs(n_pairs=8, p_hi=0.80)
    assert sp["seq_exact_match_unverified"] == pytest.approx(0.68 ** 8, rel=1e-9)
    assert sp["seq_exact_match_verified"] == 1.0
    assert sp["seq_tvd_verified"] == 0.0


def test_diffspec_expected_tokens_geometric_formula() -> None:
    assert diffspec_expected_tokens(0, 0.9) == pytest.approx(1.0)
    assert diffspec_expected_tokens(8, 1.0) == pytest.approx(9.0)
    # Sum_{k=0}^{4} 0.5^k = 1 + 0.5 + 0.25 + 0.125 + 0.0625 = 1.9375
    assert diffspec_expected_tokens(4, 0.5) == pytest.approx(1.9375, rel=1e-12)


def test_entropy_morph_tree_stats_monotone() -> None:
    e4, _ = entropy_morph_tree_stats(4, (0.8, 0.12, 0.05))
    e8, _ = entropy_morph_tree_stats(8, (0.8, 0.12, 0.05))
    e16, _ = entropy_morph_tree_stats(16, (0.8, 0.12, 0.05))
    assert 1.0 < e4 < e8 < e16


def test_roofline_compute_cliff_and_dual_head_penalty() -> None:
    # Wide block B_d=16 hits compute-bound at B=32 while B=1 is memory-bound
    cb_b1, ai_b1 = is_verify_compute_bound(H100_TP4, B=1, L=2048, n_verify_tokens=16)
    cb_b32, ai_b32 = is_verify_compute_bound(H100_TP4, B=32, L=2048, n_verify_tokens=16)
    assert not cb_b1
    assert cb_b32
    assert ai_b32 > ai_b1

    # Dual-head latency strictly exceeds both single-head latencies
    d_ms = diffspec_round_ms(H100_TP4, B=8, L=2048, block_size=12, denoise_steps=2)
    a_ms = artree_round_ms(H100_TP4, B=8, L=2048, tree_nodes=8, tree_depth=5)
    dual_d = dual_head_round_ms(H100_TP4, B=8, L=2048, block_size=12, denoise_steps=2, tree_nodes=8, tree_depth=5, chosen_verify_tokens=12)
    dual_a = dual_head_round_ms(H100_TP4, B=8, L=2048, block_size=12, denoise_steps=2, tree_nodes=8, tree_depth=5, chosen_verify_tokens=8)
    assert dual_d > d_ms
    assert dual_a > a_ms
    assert ar_step_ms(H100_TP4, B=8, L=2048) > 0.0


def test_dead_end_4_roofline_inversion_h100_and_b200() -> None:
    for hw in (H100_TP4, B200_TP2):
        inv = roofline_crossover_inversion_audit(hw, L=2048)
        assert inv["b1_diff16_speedup"] > inv["b1_ar16_speedup"]
        assert inv["b32_ar8_speedup"] > inv["b32_diff16_speedup"]


def test_hybrid_span_router_dominance_h100_and_b200() -> None:
    stream = build_mixed_stream(total_steps=360, span_len=18, seed=202805)
    for hw in (H100_TP4, B200_TP2):
        for B in (1, 8, 32):
            row = simulate_stream(hw, B=B, L=2048, stream=stream, seed=202805)
            hy = row["hybrid_diff_ar_router"].speedup_vs_ar
            assert hy > row["pure_entropy_morph_tree"].speedup_vs_ar * 1.30
            assert hy > row["pure_diffspec_no_ar"].speedup_vs_ar * 1.12
            assert hy > row["dual_head_parallel"].speedup_vs_ar
            assert hy >= row["oracle_span_router"].speedup_vs_ar * 0.95
            if B == 32:
                assert hy > row["static_threshold_no_roofline"].speedup_vs_ar * 1.25
