"""
Unit and Numerical-Parity Tests for `optimal-transport-routing/`.
Run via: pytest optimal-transport-routing/tests
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from routers import (
    AuxLossFreeRouter,
    DMSinkhornRouter,
    EntropyAdaptiveSinkhornRouter,
    ExpertChoiceRouter,
    LinearSinkhornRouter,
    LogSinkhornRouter,
    TopKAuxLossRouter,
    generate_zipf_logits,
    log_sinkhorn_solve,
    _topk_indices,
)
from distributed_roofline import (
    B200_SXM,
    H100_SXM5,
    MoELayerConfig,
    max_beneficial_sinkhorn_iters,
    moe_layer_latency_us,
    sinkhorn_allreduce_latency_us,
)


def test_doubly_stochastic_marginals_exact():
    """Verify converged log-domain Sinkhorn satisfies exact row sums = k and col sums = B*k/E."""
    rng = np.random.default_rng(101)
    B, E, k = 128, 16, 2
    S = generate_zipf_logits(rng, B=B, E=E, zipf_s=1.1, logit_scale=1.5, domain_bias_strength=1.5)
    u, v, P, col_err = log_sinkhorn_solve(S, eps=0.5, k=k, n_iters=50)

    assert np.all(np.isfinite(P))
    assert np.allclose(P.sum(axis=0), (B * k) / E, atol=1e-10)
    assert np.allclose(P.sum(axis=1), k, atol=1e-4)
    assert col_err < 1e-5


def test_dual_potential_bias_equivalence_zero_mismatches():
    """Theorem 2: top-k(P_te) must match top-k(S_te + eps * v_e) with 0 mismatches."""
    rng = np.random.default_rng(202)
    B, E, k = 256, 32, 4
    eps = 0.4
    S = generate_zipf_logits(rng, B=B, E=E, zipf_s=1.2)
    _, v, P, _ = log_sinkhorn_solve(S, eps=eps, k=k, n_iters=15)

    idx_from_P = _topk_indices(P, k=k)
    idx_from_bias = _topk_indices(S + eps * v[None, :], k=k)
    assert np.array_equal(idx_from_P, idx_from_bias)


def test_linear_vs_log_sinkhorn_parity_and_underflow():
    """At large eps=1.0, linear FP64 and log-domain Sinkhorn match; at small eps=0.05, FP32 linear NaNs."""
    rng = np.random.default_rng(303)
    S = generate_zipf_logits(rng, B=64, E=16, zipf_s=1.2, logit_scale=2.5, domain_bias_strength=2.0)

    lin_safe = LinearSinkhornRouter(E=16, k=2, eps=1.0, n_iters=15, dtype=np.float64).route(S)
    log_safe = LogSinkhornRouter(E=16, k=2, eps=1.0, n_iters=15).route(S)
    assert not lin_safe.has_nan
    assert not log_safe.has_nan
    assert np.array_equal(lin_safe.indices, log_safe.indices)

    lin_small = LinearSinkhornRouter(E=16, k=2, eps=0.05, n_iters=10, dtype=np.float32).route(S)
    log_small = LogSinkhornRouter(E=16, k=2, eps=0.05, n_iters=10).route(S)
    assert lin_small.has_nan is True
    assert log_small.has_nan is False


def test_ea_log_sinkhorn_scale_invariance():
    """EA-LogSinkhorn must produce identical routing across 100x logit rescaling."""
    rng = np.random.default_rng(404)
    S = generate_zipf_logits(rng, B=128, E=32, zipf_s=1.2, logit_scale=2.0, domain_bias_strength=1.5)
    ea = EntropyAdaptiveSinkhornRouter(E=32, k=2, tau=0.25, n_iters=5)

    r1 = ea.route(S * 0.5)
    r2 = ea.route(S * 50.0)
    assert not r1.has_nan and not r2.has_nan
    assert np.array_equal(r1.indices, r2.indices)
    assert abs(r1.imbalance - r2.imbalance) < 1e-12


def test_dm_sinkhorn_matches_cold_in_fewer_iters():
    """DM-Sinkhorn-MoE (T=1) should converge to near-Cold T=20 balance in steady state."""
    rng = np.random.default_rng(505)
    E, k, B = 32, 2, 256
    batches = [generate_zipf_logits(rng, B=B, E=E, zipf_s=1.2, domain_bias_strength=1.6) for _ in range(20)]

    dm = DMSinkhornRouter(E=E, k=k, eps=0.5, n_iters=1)
    cold1 = LogSinkhornRouter(E=E, k=k, eps=0.5, n_iters=1)

    dm_imbs = [dm.route(b).imbalance for b in batches]
    cold1_imbs = [cold1.route(b).imbalance for b in batches]

    assert np.mean(dm_imbs[-5:]) < 1.50
    assert np.mean(dm_imbs[-5:]) < 0.5 * np.mean(cold1_imbs[-5:])


def test_causality_and_b1_collapse():
    """Batch Sinkhorn and Expert-Choice leak future tokens; DM-Sinkhorn decode has 0 leakage and no B=1 collapse."""
    rng = np.random.default_rng(606)
    E, k, B = 16, 2, 32
    S1 = generate_zipf_logits(rng, B=B, E=E, zipf_s=1.2, domain_bias_strength=1.5)
    S2 = S1.copy()
    S2[-4:, :] += 15.0 * rng.standard_normal((4, E))

    # DM-Sinkhorn in causal decode mode: strictly 0 leakage
    dm = DMSinkhornRouter(E=E, k=k, eps=0.5, n_iters=2)
    dm.route(S1, causal_decode=False, update_state=True)
    out1 = dm.route(S1, causal_decode=True, update_state=False)
    out2 = dm.route(S2, causal_decode=True, update_state=False)
    assert np.array_equal(out1.indices[:-4], out2.indices[:-4])
    assert out1.iters_run == 0

    # Cold Sinkhorn at B=1 collapses plan to uniform constant k/E
    _, _, P_b1, _ = log_sinkhorn_solve(S1[0:1, :], eps=0.5, k=k, n_iters=10)
    assert float(P_b1.max() - P_b1.min()) < 1e-14


def test_expert_choice_exact_load_balance_and_token_drops():
    """Expert-Choice guarantees exact 1.0x expert load balance but drops tokens."""
    rng = np.random.default_rng(707)
    S = generate_zipf_logits(rng, B=256, E=32, zipf_s=1.3, domain_bias_strength=1.8)
    ec = ExpertChoiceRouter(E=32, k=2, capacity_factor=1.0).route(S)
    assert ec.imbalance == pytest.approx(1.0, abs=1e-12)
    assert ec.token_drop_rate > 0.0


def test_distributed_roofline_linearity_and_rdma_wall():
    """Distributed Sinkhorn All-Reduce scales linearly in T and exceeds FFN compute at EP=64, T=20."""
    s1 = sinkhorn_allreduce_latency_us(H100_SXM5, ep=64, E=64, n_iters=1)
    s20 = sinkhorn_allreduce_latency_us(H100_SXM5, ep=64, E=64, n_iters=20)
    assert s20["total_sync_us"] == pytest.approx(20.0 * s1["total_sync_us"], rel=1e-12)
    assert s20["total_comm_bytes"] == pytest.approx(20.0 * s1["total_comm_bytes"], rel=1e-12)
    assert s20["alpha_fraction"] > 0.99

    cfg = MoELayerConfig(E=64, k=4)
    cold20 = moe_layer_latency_us(B200_SXM, cfg, ep=64, b_local=64, imbalance=1.03, sinkhorn_iters=20)
    dm2 = moe_layer_latency_us(B200_SXM, cfg, ep=64, b_local=64, imbalance=1.05, sinkhorn_iters=2)
    assert cold20["total_us"] > 5.0 * dm2["total_us"]
    t_max = max_beneficial_sinkhorn_iters(B200_SXM, cfg, ep=64, b_local=256, imbalance_unbalanced=3.2)
    assert 2.0 < t_max < 20.0
