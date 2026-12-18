"""Unit, parity, mathematical-identity, and roofline tests for
`diffusion-llm-parallel-decode/`."""

from __future__ import annotations

import math
import os
import sys
import numpy as np
import pytest

_LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from models import (
    decode_aggressive_parallel,
    decode_autoregressive,
    decode_hybrid_diff_ar,
    decode_kvblock_confdiff,
    decode_naive_confidence_no_mi,
    estimate_block_coupling_density,
    exact_pair_factorized_kl_and_error,
    is_carry_chain_valid,
    is_syntax_pairs_valid,
    make_asymmetric_syntax_pairs_model,
    make_carry_chain_model,
    make_prose_block_model,
    verify_prefix_kv_freezing_parity,
)
from roofline import (
    B200_TP2,
    H100_TP4,
    LLAMA70B,
    ar_tpot_ms,
    eagle3_tpot_ms,
    fixed_s64_diffusion_tpot_ms,
    flop_reduction_ratio,
    full_bidirectional_diffusion_tpot_ms,
    hybrid_diff_ar_tpot_ms,
    kvblock_confdiff_tpot_ms,
)


def test_prefix_kv_freezing_fp64_exact_parity():
    for L, W in [(64, 16), (128, 16), (256, 32)]:
        err = verify_prefix_kv_freezing_parity(seq_len=L, block_size=W, d_head=32, seed=42 + L)
        assert err < 1e-13, f"Expected <1e-13 FP64 parity for L={L}, W={W}, got {err}"


def test_chain_model_exact_belief_propagation_matches_bruteforce():
    """Verify exact forward-backward marginals and log_Z against brute-force enumeration."""
    model = make_asymmetric_syntax_pairs_model(W=6, prior_high=0.80, eps_noise=1e-3)
    log_Z = model.log_partition()

    # Enumerate all 2^6 = 64 assignments
    probs = []
    for mask in range(1 << 6):
        seq = [(mask >> i) & 1 for i in range(6)]
        probs.append(math.exp(model.log_prob(seq)))
    assert abs(sum(probs) - 1.0) < 1e-13

    # Compare position-0 marginal
    marg = model.conditional_marginals({})
    bf_p0_1 = sum(
        probs[mask] for mask in range(1 << 6) if ((mask >> 0) & 1) == 1
    )
    assert abs(marg[0, 1] - bf_p0_1) < 1e-13
    assert math.isfinite(log_Z)


def test_analytic_coupled_binary_pair_identity():
    p80 = exact_pair_factorized_kl_and_error(0.80)
    assert abs(p80["marginal_confidence"] - 0.80) < 1e-14
    assert abs(p80["off_diagonal_error_prob"] - 0.32) < 1e-14
    assert abs(p80["legal_exact_match_prob"] - 0.68) < 1e-14
    # Pinsker's inequality: D_KL >= 2 * TVD^2
    assert p80["factorized_kl_nats"] >= 2.0 * (p80["exact_tvd"] ** 2) - 1e-12

    p50 = exact_pair_factorized_kl_and_error(0.50)
    assert abs(p50["off_diagonal_error_prob"] - 0.50) < 1e-14
    assert abs(p50["factorized_kl_nats"] - math.log(2.0)) < 1e-14


def test_kvblock_confdiff_discovers_independent_set_on_syntax_pairs():
    model = make_asymmetric_syntax_pairs_model(W=16, prior_high=0.80, eps_noise=1e-6)
    rng = np.random.default_rng(7)
    for _ in range(25):
        tr = decode_kvblock_confdiff(model, rng, tau_conf=0.70, eps_mi=0.05, max_k=8, validity_fn=is_syntax_pairs_valid)
        assert tr.exact_match is True
        assert tr.steps <= 2
        assert tr.mean_step_mi_sum <= 0.05 + 1e-12


def test_dead_end_naive_confidence_fails_asymmetric_syntax_pairs():
    model = make_asymmetric_syntax_pairs_model(W=16, prior_high=0.80, eps_noise=1e-6)
    rng = np.random.default_rng(11)
    ems = [
        decode_naive_confidence_no_mi(model, rng, tau_conf=0.75, validity_fn=is_syntax_pairs_valid).exact_match
        for _ in range(40)
    ]
    assert sum(ems) / len(ems) < 0.20


def test_dead_end_aggressive_parallel_fails_carry_chain():
    model = make_carry_chain_model(W=16, V=2, eps_noise=1e-6, prior_skew=0.5)
    rng = np.random.default_rng(13)
    ems = [
        decode_aggressive_parallel(model, rng, k_parallel=4, validity_fn=is_carry_chain_valid).exact_match
        for _ in range(40)
    ]
    assert sum(ems) / len(ems) < 0.35


def test_hybrid_diff_ar_routing_decisions():
    prose = make_prose_block_model(W=16, V=4, seed=101)
    carry = make_carry_chain_model(W=16, V=2, eps_noise=1e-6, prior_skew=0.5)
    assert estimate_block_coupling_density(prose) < 0.05
    assert estimate_block_coupling_density(carry) > 0.60

    rng = np.random.default_rng(19)
    tr_prose = decode_hybrid_diff_ar(prose, rng, rho_crit=0.15)
    tr_carry = decode_hybrid_diff_ar(carry, rng, rho_crit=0.15, validity_fn=is_carry_chain_valid)
    assert tr_prose.used_ar_fallback is False
    assert tr_prose.tokens_per_step >= 6.0
    assert tr_carry.used_ar_fallback is True
    assert tr_carry.exact_match is True


@pytest.mark.parametrize("hw", [H100_TP4, B200_TP2])
def test_roofline_pareto_and_dead_ends(hw):
    # Exact FLOP reduction factor L / W
    assert abs(flop_reduction_ratio(LLAMA70B, L=8192, W=32)["total_step_reduction_x"] - 256.0) < 1e-9
    assert abs(flop_reduction_ratio(LLAMA70B, L=32768, W=32)["total_step_reduction_x"] - 1024.0) < 1e-9

    for L in (512, 2048, 8192, 32768):
        for B in (1, 8, 32, 64):
            t_ar = ar_tpot_ms(hw, LLAMA70B, B=B, L=L)
            t_e3, _, _ = eagle3_tpot_ms(hw, LLAMA70B, B=B, L=L)
            t_kvb, _, _ = kvblock_confdiff_tpot_ms(hw, LLAMA70B, B=B, L=L)
            hyb = hybrid_diff_ar_tpot_ms(hw, LLAMA70B, B=B, L=L)
            t_full = full_bidirectional_diffusion_tpot_ms(hw, LLAMA70B, B=B, L=L)
            t_s64 = fixed_s64_diffusion_tpot_ms(hw, LLAMA70B, B=B, L=L)

            assert hyb["tpot_hybrid_ms"] < t_e3 < t_ar
            assert t_kvb < t_e3
            assert t_s64 >= t_ar - 1e-12
            assert t_s64 > 2.5 * t_e3
            if L >= 8192:
                assert t_full > 4.0 * t_ar
                assert t_full > 25.0 * t_kvb
