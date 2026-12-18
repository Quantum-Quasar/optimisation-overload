"""Unit and numerical-parity tests for `causal-speculative-verification-tree/`."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from entropy_morph import (
    H100_SXM5,
    LLAMA3_70B,
    OnlineEntropyEstimator,
    morph_optimal_tree_fixed_budget,
    morph_optimal_tree_hardware_aware,
    sequoia_dp_reference,
)
from multi_draft_bandit import (
    REGIMES,
    SpecBanditRouter,
    build_mixed_stream,
    evaluate_policy_on_stream,
)
from tree_verification import (
    build_naive_flat_causal_mask,
    build_tree_attention_mask,
    compute_multi_step_joint_tvd,
    exact_multibranch_single_step_marginal,
    make_chain_tree,
    make_star_tree,
    make_static_wide_tree,
    naive_greedy_no_residual_marginal,
    sample_exact_tree_step_mc,
    verify_tree_attention_parity,
)


def test_chain_and_star_closed_forms():
    alpha = 0.90
    n = 8
    chain = make_chain_tree(n)
    got = chain.expected_accepted_tokens([alpha, 0.05])
    expected = (1.0 - alpha ** n) / (1.0 - alpha)
    assert abs(got - expected) < 1e-13

    probs = [0.45, 0.28, 0.14, 0.07]
    star = make_star_tree(1 + len(probs))
    assert abs(star.expected_accepted_tokens(probs) - (1.0 + sum(probs))) < 1e-13


def test_exact_chain_vs_star_crossover():
    chain3 = make_chain_tree(3)
    star3 = make_star_tree(3)
    # p2 > p1^2 -> star wins
    p_hi = [0.45, 0.28]
    assert p_hi[1] > p_hi[0] ** 2
    assert star3.expected_accepted_tokens(p_hi) > chain3.expected_accepted_tokens(p_hi)
    # p1^2 > p2 -> chain wins
    p_lo = [0.96, 0.025]
    assert p_lo[0] ** 2 > p_lo[1]
    assert chain3.expected_accepted_tokens(p_lo) > star3.expected_accepted_tokens(p_lo)
    # Exact equality boundary p2 == p1^2
    p_eq = [0.5, 0.25]
    assert abs(star3.expected_accepted_tokens(p_eq) - chain3.expected_accepted_tokens(p_eq)) < 1e-15


def test_tree_attention_mask_sibling_isolation_and_parity():
    tree = make_static_wide_tree(n_nodes=12, max_depth=3, branch_factor=3)
    mask = build_tree_attention_mask(tree)
    # Reflexive
    assert np.all(np.diag(mask))
    # Siblings never attend to each other
    for parent_id, ch in enumerate(tree.children):
        for i in range(len(ch)):
            for j in range(i + 1, len(ch)):
                assert not mask[ch[i], ch[j]]
                assert not mask[ch[j], ch[i]]

    # Parity vs independent per-path causal attention
    parity = verify_tree_attention_parity(tree, prefix_len=24, d_head=32, seed=7)
    assert parity["exact_attn_max_abs_err"] < 1e-14
    assert parity["exact_logit_dist_max_tvd"] < 1e-14
    assert parity["naive_flat_attn_max_abs_err"] > 0.05
    assert parity["naive_flat_logit_dist_max_tvd"] > 0.10


def test_exact_multibranch_rejection_sampling_tvd_zero():
    rng = np.random.default_rng(99)
    for k in (1, 2, 4, 6):
        p = rng.dirichlet(np.ones(12) * 0.6)
        q = rng.dirichlet(np.ones(12) * 0.6)
        out, acc = exact_multibranch_single_step_marginal(p, q, k_branches=k)
        tvd = float(0.5 * np.sum(np.abs(out - p)))
        assert tvd < 1e-15
        assert 0.0 <= acc <= 1.0 + 1e-12

    # Naive no-residual breaks TVD
    p = np.array([0.6, 0.25, 0.10, 0.05])
    q = np.array([0.15, 0.45, 0.25, 0.15])
    out_naive = naive_greedy_no_residual_marginal(p, q, k_branches=2)
    assert float(0.5 * np.sum(np.abs(out_naive - p))) > 0.05

    # Multi-step joint TVD
    p_tr = rng.dirichlet(np.ones(4) * 0.9, size=4)
    q_tr = rng.dirichlet(np.ones(4) * 0.9, size=4)
    assert compute_multi_step_joint_tvd(p_tr, q_tr, horizon=3, k_branches=2) < 1e-15

    # Monte Carlo chi2
    _, _, pval = sample_exact_tree_step_mc(p, q, k_branches=3, n_samples=25000, seed=11)
    assert pval > 0.01


def test_morph_fast_matches_sequoia_dp():
    for reg_name in ("code_boilerplate", "math_proof_branch", "prose_creative"):
        probs = REGIMES[reg_name].head_probs[REGIMES[reg_name].domain]
        for budget in (3, 7, 12, 16):
            for max_d in (1, 3, 6):
                tree, fast_val = morph_optimal_tree_fixed_budget(probs, budget=budget, max_depth=max_d)
                dp_val = sequoia_dp_reference(probs, budget=budget, max_depth=max_d)
                assert abs(fast_val - dp_val) < 1e-14
                assert abs(tree.expected_accepted_tokens(probs) - fast_val) < 1e-14
                assert tree.max_depth <= max_d
                assert tree.size <= budget


def test_morph_adapts_topology_to_entropy():
    # Low-entropy boilerplate should choose a deep narrow topology
    p_low = REGIMES["code_boilerplate"].head_probs["code"]
    res_low = morph_optimal_tree_hardware_aware(p_low, H100_SXM5, LLAMA3_70B, batch_size=8, max_budget=32, max_depth=16)
    # High-entropy creative branching should choose a shallower wider topology
    p_high = REGIMES["prose_creative"].head_probs["prose"]
    res_high = morph_optimal_tree_hardware_aware(p_high, H100_SXM5, LLAMA3_70B, batch_size=8, max_budget=32, max_depth=16)
    assert res_low.depth > res_high.depth
    # Width at depth 1 for high entropy > width at depth 1 for low entropy
    w1_low = len(res_low.tree.children[0])
    w1_high = len(res_high.tree.children[0])
    assert w1_high > w1_low


def test_spec_bandit_adapts_across_regime_switches():
    stream = build_mixed_stream(n_steps=180, segment_len=30)
    mb = evaluate_policy_on_stream("entropy_morph_spec_bandit", stream, batch_size=8)
    sq = evaluate_policy_on_stream("static_sequoia_general", stream, batch_size=8)
    pm = evaluate_policy_on_stream("parallel_all_m_dead_end", stream, batch_size=8)
    assert mb.head_accuracy > 0.70
    assert mb.speedup_vs_ar > sq.speedup_vs_ar
    assert mb.speedup_vs_ar > pm.speedup_vs_ar


def test_online_entropy_estimator_monotone_and_bounded():
    est = OnlineEntropyEstimator(k_ranks=6, ewma_alpha=0.5)
    p = est.update([0.40, 0.50, 0.20, 0.10, 0.05, 0.05], observed_entropy=1.8)
    assert np.all(p[:-1] >= p[1:])
    assert float(np.sum(p)) <= 1.0
