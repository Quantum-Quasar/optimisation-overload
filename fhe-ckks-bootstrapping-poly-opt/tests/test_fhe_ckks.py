"""Unit and numerical-parity tests for fhe-ckks-bootstrapping-poly-opt."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    CKKSParams,
    algo1_chebyshev_bsgs_gelu,
    algo1_composite_minimax_relu,
    algo1_range_reduced_softmax,
    algo2_dp_bootstrap_scheduler,
    baseline_f1_taylor_horner_gelu,
    baseline_f2_greedy_per_layer_bootstrap,
    baseline_f3_unscaled_poly_softmax,
    run_benchmark,
)


def test_composite_minimax_relu_accuracy_and_depth():
    x = np.linspace(-1.0, 1.0, 1001)
    res = algo1_composite_minimax_relu(x, stages=3)
    assert res.effective_degree == 28
    assert res.mult_depth == 7
    assert res.nonscalar_mults == 7
    assert res.linf_error < 0.02
    assert res.rel_l2_error < 0.03


def test_chebyshev_bsgs_gelu_beats_taylor_horner():
    x = np.linspace(-4.0, 4.0, 1001)
    bsgs = algo1_chebyshev_bsgs_gelu(x, deg=11, bound=4.0)
    f1 = baseline_f1_taylor_horner_gelu(x, deg=11)
    assert bsgs.linf_error < 5e-3
    assert f1.linf_error > 10.0
    assert bsgs.mult_depth == 4 < f1.mult_depth


def test_range_reduced_softmax_beats_unscaled_poly():
    rng = np.random.default_rng(7)
    logits = rng.uniform(-8.0, 0.0, size=(16, 16))
    logits[:, 0] = 0.0
    logits[:, 1] = -8.0
    rr = algo1_range_reduced_softmax(logits, r_squarings=4, inv_iters=7)
    f3 = baseline_f3_unscaled_poly_softmax(logits, deg=15)
    assert rr.linf_error < 5e-3
    assert f3.linf_error > 0.25


def test_dp_bootstrap_scheduler_optimal_packing():
    params = CKKSParams(max_levels=28, bootstrap_depth=14, bootstrap_cost_mults=180.0)
    # 6 ops of depth 6 each -> total 36; L_avail=14 fits 2 ops (12 <= 14) per segment -> 2 bootstraps
    sched = algo2_dp_bootstrap_scheduler([6] * 6, [7] * 6, params)
    assert sched.num_bootstraps == 2
    assert sched.bootstrap_positions == (2, 4)


def test_dp_scheduler_rejects_oversized_op():
    params = CKKSParams(max_levels=24, bootstrap_depth=14)
    with pytest.raises(ValueError):
        algo2_dp_bootstrap_scheduler([11], [11], params)


def test_full_benchmark_deterministic_and_f2_falsified():
    r1 = run_benchmark(num_layers=12, seed=42)
    r2 = run_benchmark(num_layers=12, seed=42)
    assert r1["dp_sched"].num_bootstraps == r2["dp_sched"].num_bootstraps == 5
    assert r1["f2_sched"].num_bootstraps == 12
    assert r1["dp_vs_f2_cost_speedup_x"] > 2.0
