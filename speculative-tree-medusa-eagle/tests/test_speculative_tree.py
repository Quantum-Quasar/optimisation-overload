"""Deterministic pytest suite for speculative-tree-medusa-eagle."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tree_spec import (
    DraftTree,
    build_tree_attention_mask,
    exact_multi_step_tree_tvd,
    exact_single_step_marginal_deterministic,
    exact_single_step_marginal_stochastic,
    verify_full_tree_deterministic,
    verify_tree_attention_parity,
)
from tree_topologies import (
    SyntheticContextProcess,
    brute_force_optimal_tree_value,
    build_linear_chain,
    build_medusa_tree,
    build_static_balanced_tree,
    depth_dependent_profile,
    evaluate_topologies_on_process,
    expected_accepted_tokens,
    geometric_rank_profile,
    sequoia_dp_optimize,
    simulate_medusa_vs_eagle_correlation_loss,
)
from roofline_model import (
    B200_SXM,
    H100_SXM5,
    LLAMA3_70B,
    exact_batch_crossover,
    sweep_batched_roofline,
    verify_latency_breakdown,
)


def test_tree_attention_mask_and_exact_parity() -> None:
    tree = build_medusa_tree(16, widths=(4, 3, 2, 1))
    mask, pos_ids = build_tree_attention_mask(tree, prefix_len=12)
    assert mask.shape == (16, 28)
    assert pos_ids[0] == 12
    assert np.all(mask[:, :12])
    # Each node attends to itself and never to non-ancestor siblings
    for i in range(tree.size):
        assert mask[i, 12 + i]
    err = verify_tree_attention_parity(tree, prefix_len=24, d_model=32, seed=7)
    assert err < 1e-13


def test_exact_rejection_sampling_tvd_zero() -> None:
    rng = np.random.default_rng(99)
    for _ in range(10):
        p = rng.dirichlet(np.ones(20))
        qs = [rng.dirichlet(np.ones(20)) for _ in range(4)]
        out_s = exact_single_step_marginal_stochastic(p, qs)
        assert 0.5 * float(np.sum(np.abs(out_s - p))) < 1e-14

        cands = list(rng.choice(20, size=5, replace=False))
        out_d = exact_single_step_marginal_deterministic(p, cands)
        assert 0.5 * float(np.sum(np.abs(out_d - p))) < 1e-14


def test_multi_step_joint_distribution_exact_parity() -> None:
    tree = DraftTree(parents=[-1, 0, 0, 1, 1, 2], tokens=[0, 0, 1, 2, 3, 0])

    def target_fn(prefix: tuple[int, ...]) -> np.ndarray:
        r = np.random.default_rng(100 + sum((i + 1) * (t + 3) for i, t in enumerate(prefix)))
        z = r.normal(size=4)
        e = np.exp(z - np.max(z))
        return e / np.sum(e)

    tvd = exact_multi_step_tree_tvd(tree, target_fn, vocab_size=4, horizon=3)
    assert tvd < 1e-14


def test_full_tree_verification_emits_valid_length() -> None:
    tree = DraftTree(parents=[-1, 0, 0, 1], tokens=[0, 1, 2, 3])
    probs = [np.array([0.1, 0.5, 0.3, 0.1]) for _ in range(tree.size)]
    rng = np.random.default_rng(0)
    for _ in range(50):
        out = verify_full_tree_deterministic(tree, probs, rng)
        assert 1 <= len(out) <= tree.max_depth + 1


@pytest.mark.parametrize("alpha", [0.40, 0.65, 0.85])
@pytest.mark.parametrize("n_budget", [4, 6, 8])
def test_sequoia_dp_matches_brute_force(alpha: float, n_budget: int) -> None:
    prof = geometric_rank_profile(alpha, decay=0.45, max_k=6)
    dp_res = sequoia_dp_optimize(n_budget, prof)
    bf_val = brute_force_optimal_tree_value(n_budget, prof)
    assert dp_res.tree.size == n_budget
    assert abs(dp_res.expected_tokens - bf_val) < 1e-14


def test_sequoia_dp_depth_dependent_profile() -> None:
    base = geometric_rank_profile(0.75, decay=0.45, max_k=8)
    prof2d = depth_dependent_profile(base, max_depth=8, depth_decay=0.80)
    dp_res = sequoia_dp_optimize(16, prof2d)
    assert dp_res.tree.size == 16
    assert abs(dp_res.expected_tokens - expected_accepted_tokens(dp_res.tree, prof2d)) < 1e-14
    # Must beat linear chain and balanced binary
    assert dp_res.expected_tokens >= expected_accepted_tokens(build_linear_chain(16), prof2d) - 1e-12
    assert dp_res.expected_tokens >= expected_accepted_tokens(build_static_balanced_tree(16, 2), prof2d) - 1e-12


def test_eagle_dynamic_wins_bimodal_and_breaks_when_uncalibrated() -> None:
    bim = SyntheticContextProcess(vocab_size=16, regime="bimodal", draft_noise=0.25, seed=2026)
    res_bim = evaluate_topologies_on_process(bim, n_budget=16, n_steps=60, max_depth=15)
    assert res_bim["eagle_dynamic"].mean_accepted_tokens > res_bim["sequoia_dp"].mean_accepted_tokens

    uncal = SyntheticContextProcess(
        vocab_size=16, regime="easy", draft_noise=0.20, draft_temp_miscalibration=2.8, seed=2026
    )
    res_uncal = evaluate_topologies_on_process(uncal, n_budget=16, n_steps=60, max_depth=15)
    assert res_uncal["eagle_dynamic"].mean_root_branching > 3.5
    assert res_uncal["eagle_dynamic"].mean_accepted_tokens < res_uncal["sequoia_dp"].mean_accepted_tokens * 0.55


def test_medusa_correlation_loss() -> None:
    res = simulate_medusa_vs_eagle_correlation_loss(vocab_size=16, n_budget=29, coupling_strength=0.90)
    assert res["eagle_expected_tokens"] > res["medusa_expected_tokens"]
    assert res["relative_loss_pct"] > 12.0


def test_roofline_crossover_exactness_and_regression() -> None:
    for hw, tp in ((H100_SXM5, 4), (B200_SXM, 2)):
        for n in (4, 8, 16, 32, 64):
            b_star = exact_batch_crossover(hw, LLAMA3_70B, n, prefix_len=2048, tp=tp, precision="fp8")
            # Just below B* is memory-bound; just above B* is compute-bound
            b_lo = max(1, int(np.floor(b_star)) - 1)
            b_hi = int(np.ceil(b_star)) + 1
            br_lo = verify_latency_breakdown(hw, LLAMA3_70B, b_lo, n, prefix_len=2048, tp=tp, precision="fp8")
            br_hi = verify_latency_breakdown(hw, LLAMA3_70B, b_hi, n, prefix_len=2048, tp=tp, precision="fp8")
            assert not br_lo.is_compute_bound
            assert br_hi.is_compute_bound

    # Low-alpha N=64 must regress below 1.0x AR at B=16 on H100
    prof_low = geometric_rank_profile(0.40, decay=0.50, max_k=10)
    pts, _, best = sweep_batched_roofline(
        H100_SXM5, LLAMA3_70B, prof_low, batch_sizes=(1, 16, 64), tree_budgets=(1, 4, 16, 64),
        draft_method="eagle3", prefix_len=2048, tp=4, precision="fp8",
    )
    sp_b16_n64 = [p.speedup for p in pts if p.batch_size == 16 and p.tree_budget == 64][0]
    assert sp_b16_n64 < 1.0
    assert best[16].speedup > 2.0
