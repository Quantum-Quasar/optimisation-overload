"""Thorough pytest suite for `frontier-opt-r1-qjl-polarquant-unbiased-kv`."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    compression_ratio_vs_fp16,
    fwht_normalized,
    qjl_estimate_dots,
    randomized_hadamard,
    run_attention_benchmark,
    run_monte_carlo_unbiasedness,
    turboquant_estimate_dots,
)


@pytest.mark.parametrize("d", [32, 64, 128, 256])
def test_randomized_hadamard_exact_orthogonality(d: int) -> None:
    rng = np.random.default_rng(100 + d)
    q = rng.normal(size=(d,))
    k = rng.normal(size=(d,))
    signs = rng.choice([-1.0, 1.0], size=(d,))
    rq = randomized_hadamard(q, signs)
    rk = randomized_hadamard(k, signs)
    assert math.isclose(float(rq @ rk), float(q @ k), abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(rk)), float(np.linalg.norm(k)), abs_tol=1e-12)
    # Self-inverse property of FWHT: H(H(x)) == x
    assert np.allclose(fwht_normalized(fwht_normalized(k)), k, atol=1e-12)


def test_qjl_linearity_and_key_scale_invariance() -> None:
    rng = np.random.default_rng(42)
    d = 64
    q1 = rng.normal(size=(d,))
    q2 = rng.normal(size=(d,))
    k = rng.normal(size=(1, d))
    s_mat = rng.normal(size=(d, d))

    # Additivity & homogeneity in query q
    e1 = qjl_estimate_dots(q1, k, s_mat)[0]
    e2 = qjl_estimate_dots(q2, k, s_mat)[0]
    e12 = qjl_estimate_dots(q1 + q2, k, s_mat)[0]
    assert math.isclose(e12, e1 + e2, rel_tol=1e-12)
    assert math.isclose(qjl_estimate_dots(3.5 * q1, k, s_mat)[0], 3.5 * e1, rel_tol=1e-12)

    # Positive scaling of key scales estimator linearly (sign bits invariant)
    assert math.isclose(qjl_estimate_dots(q1, 4.0 * k, s_mat)[0], 4.0 * e1, rel_tol=1e-12)


def test_monte_carlo_unbiasedness_and_variance_reduction() -> None:
    mc = run_monte_carlo_unbiasedness(d=128, num_trials=1000, seed=20261218)
    for name in ("qjl_1bit", "turboquant_2bit", "turboquant_3bit"):
        r = mc[name]
        se = math.sqrt(r.emp_variance / 1000.0)
        assert r.abs_bias / se < 2.5
        assert r.emp_variance <= 1.10 * r.theory_var_bound

    assert mc["turboquant_3bit"].emp_variance < mc["turboquant_2bit"].emp_variance < mc["qjl_1bit"].emp_variance
    assert mc["qjl_1bit"].emp_variance / mc["turboquant_2bit"].emp_variance > 2.5
    assert mc["qjl_1bit"].emp_variance / mc["turboquant_3bit"].emp_variance > 8.5


def test_biased_baselines_fail_on_outlier_keys() -> None:
    mc = run_monte_carlo_unbiasedness(d=128, num_trials=400, seed=20261218)
    assert mc["naive_1bit_uniform"].rel_bias > 0.80
    assert mc["naive_2bit_uniform"].rel_bias > 0.20
    assert mc["qjl_uncalibrated"].rel_bias > 0.18


def test_compression_ratios_without_per_block_scales() -> None:
    assert compression_ratio_vs_fp16(128, 1, 16) > 14.2
    assert compression_ratio_vs_fp16(128, 2, 32) > 7.1
    assert compression_ratio_vs_fp16(256, 2, 32) > 7.5
    assert compression_ratio_vs_fp16(128, 3, 32) > 4.9


def test_attention_accuracy_beats_naive_uniform() -> None:
    att = run_attention_benchmark(seq_len=256, num_queries=16, d=128)
    assert att["turboquant_2bit"].attn_out_cosine > att["naive_2bit_uniform"].attn_out_cosine
    assert att["turboquant_3bit"].attn_out_cosine >= 0.90
    assert att["turboquant_3bit"].logit_rmse < att["turboquant_2bit"].logit_rmse < att["qjl_1bit"].logit_rmse


def test_graveyard_symmetric_1bit_query_introduces_bias() -> None:
    rng = np.random.default_rng(7)
    d = 128
    q = rng.normal(size=(d,))
    k = q.copy()  # Aligned vector where cos(theta)=1 -> arcsin distortion is stark
    true_dot = float(q @ k)
    ests = []
    for _ in range(300):
        s_mat = rng.normal(size=(d, d))
        ests.append(qjl_estimate_dots(q, k[None, :], s_mat, calibrated=True, symmetric_1bit_query=True)[0])
    # Symmetric 1-bit overestimates aligned dot by sqrt(pi/2) ~ 1.253x (>20% bias)
    assert abs(float(np.mean(ests)) - true_dot) / abs(true_dot) > 0.20


def test_deterministic_reproducibility() -> None:
    r1 = run_attention_benchmark(seq_len=128, num_queries=8, d=64, seed=99)
    r2 = run_attention_benchmark(seq_len=128, num_queries=8, d=64, seed=99)
    assert r1 == r2
