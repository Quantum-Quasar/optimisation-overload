"""Unit and parity tests for `moe-router-load-balance-sinkhorn/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    generate_skewed_logits,
    route_heavy_aux_loss,
    route_loss_free_bias_pid,
    route_naive_topk_hard_capacity,
    route_sinkhorn_ot_topk,
    route_unstabilized_linear_sinkhorn,
)


def test_loss_free_bias_pid_zero_drop_and_zero_interference():
    stream = [generate_skewed_logits(512, 8, zipf_strength=2.8, seed=10 + t) for t in range(45)]
    res, bias = route_loss_free_bias_pid(stream, k=2)
    assert res.dropped_tokens == 0
    assert res.grad_interference_l2 == 0.0
    assert res.max_to_mean_load <= 1.25
    assert abs(float(np.mean(bias))) < 1e-12


def test_sinkhorn_ot_exact_marginals_and_balance():
    logits = generate_skewed_logits(128, 8, zipf_strength=3.0, seed=77)
    res, P = route_sinkhorn_ot_topk(logits, k=2, tau=0.1, n_iters=400)
    assert res.dropped_tokens == 0
    assert res.max_to_mean_load == 1.0
    assert res.marginal_err < 1e-7
    assert np.allclose(np.sum(P, axis=1), 2.0, atol=1e-7)
    assert np.allclose(np.sum(P, axis=0), 32.0, atol=1e-7)


def test_sinkhorn_ot_sharp_temperature_stability_vs_f3():
    sharp_logits = generate_skewed_logits(64, 8, zipf_strength=2.5, logit_scale=25.0, seed=5)
    f3 = route_unstabilized_linear_sinkhorn(sharp_logits, k=2, tau=0.02, n_iters=20)
    algo2, _ = route_sinkhorn_ot_topk(sharp_logits, k=2, tau=0.02, n_iters=150)
    assert not f3.numerical_valid
    assert algo2.numerical_valid
    assert algo2.dropped_tokens == 0
    assert algo2.max_to_mean_load == 1.0


def test_f1_naive_hard_capacity_drops_tokens():
    logits = generate_skewed_logits(256, 16, zipf_strength=3.0, seed=99)
    f1 = route_naive_topk_hard_capacity(logits, k=2, capacity_factor=1.0)
    assert f1.drop_rate > 0.25
    assert f1.dropped_tokens > 100


def test_f2_heavy_aux_loss_degrades_affinity_vs_sinkhorn():
    logits = generate_skewed_logits(256, 16, zipf_strength=3.0, seed=123)
    f2 = route_heavy_aux_loss(logits, k=2, alpha=0.5, n_grad_steps=50, lr=1.5)
    algo2, _ = route_sinkhorn_ot_topk(logits, k=2, tau=0.1, n_iters=400)
    assert f2.grad_interference_l2 > 1.0
    assert algo2.mean_affinity > f2.mean_affinity
    assert algo2.max_to_mean_load <= f2.max_to_mean_load


def test_bias_shift_invariance_numerical():
    logits = generate_skewed_logits(64, 8, zipf_strength=2.0, seed=42)
    b = np.linspace(-0.5, 0.5, 8)
    s1 = logits + b[None, :]
    s2 = logits + (b + 17.25)[None, :]
    top1 = np.argsort(-s1, axis=1)[:, :2]
    top2 = np.argsort(-s2, axis=1)[:, :2]
    assert np.array_equal(top1, top2)
