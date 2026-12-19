"""Unit and numerical-fidelity tests for `dynamic-moe-expert-pruning-merge`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from benchmark import run_4way_comparison, run_prune_ratio_sweep
from compression import (
    _hungarian_neuron_alignment,
    compress_naive_avg_merge,
    compress_naive_freq_prune,
    compress_tailsafe_perm_merge,
)
from moe_model import DEFAULT_HW, build_structured_moe_and_data


def test_hungarian_recovers_exact_neuron_permutation() -> None:
    """Hungarian alignment recovers an exact hidden-neuron permutation bijection."""
    rng = np.random.default_rng(7)
    d_model, d_ff = 16, 32
    w_up_a = rng.standard_normal((d_model, d_ff))
    w_down_a = rng.standard_normal((d_ff, d_model))

    true_perm = rng.permutation(d_ff)
    w_up_b = w_up_a[:, true_perm]
    w_down_b = w_down_a[true_perm, :]

    col_ind = _hungarian_neuron_alignment(w_up_a, w_down_a, w_up_b, w_down_b)
    np.testing.assert_allclose(w_up_b[:, col_ind], w_up_a, atol=1e-12)
    np.testing.assert_allclose(w_down_b[col_ind, :], w_down_a, atol=1e-12)


def test_tailsafe_retains_all_rare_specialists_up_to_50pct() -> None:
    """Task-stratified activation-frequency floor retains 100% of rare specialists."""
    moe, ds = build_structured_moe_and_data(num_experts=64, seed=42)
    comp = compress_tailsafe_perm_merge(moe, ds, prune_ratio=0.50)
    assert comp.active_count == 32
    assert np.all(comp.active_mask[moe.is_rare_specialist])


def test_naive_freq_pruning_destroys_rare_specialists_at_20pct() -> None:
    """Global frequency pruning wipes all rare-domain specialists at 20% prune ratio."""
    moe, ds = build_structured_moe_and_data(num_experts=64, seed=42)
    comp = compress_naive_freq_prune(moe, ds, prune_ratio=0.20)
    assert int(np.sum(comp.active_mask & moe.is_rare_specialist)) == 0


def test_naive_avg_merge_causes_output_norm_collapse() -> None:
    """Unaligned unweighted average merging collapses output norm vs TailSafe-PermMerge."""
    moe, ds = build_structured_moe_and_data(num_experts=64, seed=42)
    y_ref, _, _ = moe.forward(ds.x_eval_general)
    y_am, _, _ = compress_naive_avg_merge(moe, ds, prune_ratio=0.50).forward(ds.x_eval_general)
    y_ts, _, _ = compress_tailsafe_perm_merge(moe, ds, prune_ratio=0.50).forward(ds.x_eval_general)

    ref_norm = np.linalg.norm(y_ref, axis=1)
    am_ratio = float(np.mean(np.linalg.norm(y_am, axis=1) / ref_norm))
    ts_ratio = float(np.mean(np.linalg.norm(y_ts, axis=1) / ref_norm))

    assert am_ratio < 0.60
    assert ts_ratio > 0.88


def test_router_dispatch_flop_invariance_and_hbm_conservation() -> None:
    """Active top-k FFN FLOPs stay invariant while HBM and router FLOPs shrink linearly."""
    hbm_64 = DEFAULT_HW.expert_hbm_gb(64)
    hbm_32 = DEFAULT_HW.expert_hbm_gb(32)
    assert abs(hbm_32 - 0.5 * hbm_64) < 1e-12
    assert DEFAULT_HW.router_gflops_per_token(32) < DEFAULT_HW.router_gflops_per_token(64)

    res = run_4way_comparison(num_experts=64, prune_ratio=0.50, seed=42)
    assert res["tailsafe_perm_merge"].active_ffn_gflops == res["full_unpruned"].active_ffn_gflops


def test_64_and_128_expert_scaling_and_overprune_cliff() -> None:
    """Verify 128-expert scaling and >=60% over-pruning perplexity blowup."""
    res128 = run_4way_comparison(num_experts=128, prune_ratio=0.50, seed=42)
    assert res128["tailsafe_perm_merge"].rare_retention_pct == 100.0
    assert res128["tailsafe_perm_merge"].gen_cosine > 0.92
    assert res128["tailsafe_perm_merge"].hbm_reduction_pct == 50.0

    sw = run_prune_ratio_sweep(num_experts=64, prune_ratios=(0.50, 0.60), seed=42)
    assert sw[0.50]["tailsafe_perm_merge"].gen_ppl < 8.5
    assert sw[0.60]["tailsafe_perm_merge"].gen_ppl > 40.0
