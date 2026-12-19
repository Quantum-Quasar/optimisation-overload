"""Pytest test suite for SharedBase-DeltaSVD MoE factorization."""

from __future__ import annotations

import numpy as np
import pytest

from sim import (
    dense_decode_hbm_bytes,
    dense_moe_flops,
    dense_moe_params,
    dense_topk_moe_forward,
    factored_decode_hbm_bytes,
    factored_moe_flops,
    factored_moe_params,
    factored_topk_moe_forward,
    factorize_independent_svd,
    factorize_shared_base_svd,
    flop_crossover_max_rank,
    memory_crossover_max_rank,
    run_exact_equivalence_experiment,
    run_scaling_sweep,
    run_svd_approximation_experiment,
    synthesize_correlated_experts,
)


def test_exact_algebraic_equivalence_softmax() -> None:
    """Exact W_e = W_base + U_e V_e^T must match dense top-k MoE to <1e-12."""
    eq = run_exact_equivalence_experiment(seed=42)
    assert eq["softmax_max_abs_err"] < 1e-12
    assert eq["softmax_rel_l2_err"] < 1e-12


def test_exact_equivalence_non_unit_sigmoid_vs_unscaled_bug() -> None:
    """General gate-sum scaling preserves exactness (<1e-12); dropping it breaks accuracy."""
    eq = run_exact_equivalence_experiment(seed=99)
    assert eq["sigmoid_scaled_max_abs_err"] < 1e-12
    assert eq["sigmoid_unscaled_bug_rel_l2_err"] > 0.5


def test_flop_and_hbm_crossover_boundary() -> None:
    """Factored FLOPs and decode HBM bytes strictly beat dense iff r < r_max."""
    d_in, d_out = 4096, 4096
    for k in (2, 4, 6, 8):
        r_max = flop_crossover_max_rank(k, d_in, d_out)
        r_below = int(np.floor(r_max - 1e-9))
        r_above = int(np.ceil(r_max + 1e-9))
        assert factored_moe_flops(k, r_below, d_in, d_out) < dense_moe_flops(k, d_in, d_out)
        assert factored_decode_hbm_bytes(k, r_below, d_in, d_out) < dense_decode_hbm_bytes(
            k, d_in, d_out
        )
        assert factored_moe_flops(k, r_above, d_in, d_out) > dense_moe_flops(k, d_in, d_out)


def test_memory_compression_crossover_and_monotonicity() -> None:
    """Parameter compression improves monotonically with E when r*(d_in+d_out) < d_in*d_out."""
    d_in, d_out, r = 4096, 4096, 256
    prev_ratio = 0.0
    for num_experts in (8, 16, 32, 64):
        assert r < memory_crossover_max_rank(num_experts, d_in, d_out)
        ratio = dense_moe_params(num_experts, d_in, d_out) / factored_moe_params(
            num_experts, r, d_in, d_out
        )
        assert ratio > prev_ratio
        prev_ratio = ratio
    assert prev_ratio > 7.0


def test_mean_base_minimizes_total_delta_frobenius_norm() -> None:
    """Empirical check of Theorem 10: mean(W_e) minimizes sum_e ||W_e - W_base||_F^2."""
    weights = synthesize_correlated_experts(num_experts=16, d_in=64, d_out=64, seed=7)
    w_mean = np.mean(weights, axis=0)
    loss_mean = float(np.sum((weights - w_mean[None, :, :]) ** 2))

    # Compare against first expert, median, and random perturbation around mean
    rng = np.random.default_rng(7)
    for candidate in (
        weights[0],
        np.median(weights, axis=0),
        w_mean + 0.05 * rng.standard_normal(w_mean.shape),
    ):
        loss_cand = float(np.sum((weights - candidate[None, :, :]) ** 2))
        assert loss_mean < loss_cand


def test_shared_base_svd_dominates_naive_independent_svd() -> None:
    """SharedBase-DeltaSVD dramatically outperforms naive independent SVD at equal rank."""
    rows = {row["rank"]: row for row in run_svd_approximation_experiment(seed=123)}
    for r in (4, 8, 16, 32):
        assert rows[r]["shared_mean_frob_err"] < 0.25 * rows[r]["naive_ind_frob_err"]
        assert rows[r]["shared_mean_cos_sim"] > 0.99
        assert rows[r]["naive_ind_cos_sim"] < 0.70


def test_zero_rank_exact_k_fold_flop_speedup() -> None:
    """At r=0 (identical experts), factored FLOPs are exactly 1/k of dense FLOPs."""
    for k in (2, 4, 6, 8):
        assert k * factored_moe_flops(k, 0, 2048, 4096) == dense_moe_flops(k, 2048, 4096)


def test_deterministic_reproducibility() -> None:
    """Repeated simulation runs produce bit-identical results."""
    r1 = run_svd_approximation_experiment(seed=123)
    r2 = run_svd_approximation_experiment(seed=123)
    assert r1 == r2
    s1 = run_scaling_sweep()
    s2 = run_scaling_sweep()
    assert s1 == s2
