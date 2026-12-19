"""Unit and certificate-soundness tests for `lean4-verified-quant-error-cert`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    affine_quantize,
    linf_operator_norm,
    run_all_benchmarks,
)


def test_affine_quantize_error_within_half_step() -> None:
    rng = np.random.default_rng(7)
    x = rng.uniform(-3.0, 5.0, size=(32, 16))
    x_hat, bound = affine_quantize(x, bits=8)
    assert float(np.max(np.abs(x_hat - x))) <= bound + 1e-12


def test_linf_operator_norm_exact() -> None:
    w = np.array([[1.0, -2.0, 0.5], [-3.0, 1.0, -1.0]])
    assert abs(linf_operator_norm(w) - 5.0) < 1e-12


def test_novel_certifiers_100pct_sound_and_under_budget() -> None:
    for row in run_all_benchmarks():
        assert row["alg1"].is_sound and row["alg1"].meets_budget
        assert row["alg2"].is_sound and row["alg2"].meets_budget
        assert row["alg2"].avg_bits < row["alg1"].avg_bits


def test_dead_end_d1_naive_additive_is_unsound() -> None:
    for row in run_all_benchmarks():
        assert not row["d1"].is_sound
        assert row["d1"].actual_max_err > row["d1"].certified_bound


def test_dead_end_d2_and_d3_falsified() -> None:
    for row in run_all_benchmarks():
        assert not row["d2"].meets_budget
        assert row["d3"].certified_bound >= 2.5 * row["alg1"].certified_bound
