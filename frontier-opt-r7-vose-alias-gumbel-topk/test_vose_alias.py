"""Unit and statistical-exactness tests for Vose's Alias Method and Quickselect Gumbel-Top-K."""

import numpy as np
import pytest

from sim import (
    benchmark_adversarial,
    benchmark_statistical_parity,
    build_cdf,
    build_vose_alias,
    gumbel_noise,
    gumbel_topk_quickselect,
    reconstruct_alias_probs,
    sample_inverse_cdf,
    sample_vose_alias,
    topk_full_sort,
    topk_quickselect,
)


@pytest.mark.parametrize("V", [16, 256, 4096, 32768])
def test_vose_alias_exact_algebraic_mass_conservation(V: int):
    rng = np.random.default_rng(100 + V)
    logits = rng.standard_normal(V) * 2.5
    shifted = logits - np.max(logits)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))

    table = build_vose_alias(probs)
    assert np.all((table.prob >= 0.0) & (table.prob <= 1.0))
    assert np.all((table.alias >= 0) & (table.alias < V))

    recon = reconstruct_alias_probs(table)
    assert np.max(np.abs(recon - probs)) < 1e-14
    assert abs(float(np.sum(recon)) - 1.0) < 1e-14


def test_vose_alias_and_gumbel_statistical_chi2_tvd_parity():
    results = benchmark_statistical_parity(V=256, M=200_000, seed=42)
    for res in results:
        assert res.tvd < 0.02
        assert 0.6 < res.chi2_per_dof < 1.4
        assert res.max_exact_prob_err < 1e-14


@pytest.mark.parametrize("V,k", [(1024, 10), (32768, 50), (131072, 50)])
def test_quickselect_topk_exact_parity_with_full_sort(V: int, k: int):
    rng = np.random.default_rng(V + k)
    scores = rng.standard_normal(V) * 4.0
    idx_sort = topk_full_sort(scores, k)
    idx_qs = topk_quickselect(scores, k)
    assert np.array_equal(idx_sort, idx_qs)


def test_gumbel_topk_returns_k_unique_valid_tokens():
    rng = np.random.default_rng(77)
    V, k = 32768, 64
    logits = rng.standard_normal(V)
    picked = gumbel_topk_quickselect(logits, k, rng)
    assert picked.shape == (k,)
    assert len(np.unique(picked)) == k
    assert np.all((picked >= 0) & (picked < V))


def test_safe_gumbel_noise_prevents_nan_and_inf():
    rng = np.random.default_rng(88)
    g = gumbel_noise((100_000,), rng, safe=True)
    assert np.all(np.isfinite(g))


def test_adversarial_failure_modes_reproduce():
    adv = benchmark_adversarial(seed=42)
    assert adv["m1_slowdown_factor"] > 10.0
    assert adv["unsafe_drain_mass_lost"] > 0.9
    assert adv["unsafe_gumbel_nonfinite"] == 2


def test_vose_and_inverse_cdf_agree_on_degenerate_onehot():
    V = 512
    probs = np.zeros(V, dtype=np.float64)
    probs[317] = 1.0
    table = build_vose_alias(probs)
    cdf = build_cdf(probs)
    rng = np.random.default_rng(9)
    assert np.all(sample_vose_alias(table, 1000, rng) == 317)
    assert np.all(sample_inverse_cdf(cdf, 1000, rng) == 317)
