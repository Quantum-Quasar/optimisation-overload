"""Unit and numerical parity tests for Pham-Pagh FFT TensorSketch."""

from __future__ import annotations

import numpy as np

import sim


def test_exact_p2_equivalence_multiple_shapes():
    rng = np.random.default_rng(11)
    for d, D in [(64, 128), (128, 256), (256, 512), (100, 192)]:
        x = rng.standard_normal(d) / np.sqrt(d)
        y = rng.standard_normal(d) / np.sqrt(d)
        hs, ss = sim.sample_hashes(2, d, D, rng)
        exp_cs = sim.explicit_outer_countsketch_p2(x, y, hs[0], ss[0], hs[1], ss[1], D)
        fft_cs = sim.tensorsketch_fft([x, y], hs, ss, D)
        assert np.max(np.abs(exp_cs - fft_cs)) < 1e-13


def test_exact_p3_equivalence():
    rng = np.random.default_rng(22)
    d, D = 24, 128
    x, y, z = [rng.standard_normal(d) / np.sqrt(d) for _ in range(3)]
    hs, ss = sim.sample_hashes(3, d, D, rng)
    exp_cs = sim.explicit_outer_countsketch_p3(x, y, z, hs[0], ss[0], hs[1], ss[1], hs[2], ss[2], D)
    fft_cs = sim.tensorsketch_fft([x, y, z], hs, ss, D)
    assert np.max(np.abs(exp_cs - fft_cs)) < 1e-13


def test_tensorsketch_bilinearity():
    """TS((a*x1 + b*x2) (x) y) == a*TS(x1 (x) y) + b*TS(x2 (x) y)."""
    rng = np.random.default_rng(33)
    d, D = 128, 256
    x1, x2, y = rng.standard_normal(d), rng.standard_normal(d), rng.standard_normal(d)
    hs, ss = sim.sample_hashes(2, d, D, rng)
    a, b = 1.7, -0.9
    lhs = sim.tensorsketch_fft([a * x1 + b * x2, y], hs, ss, D)
    rhs = a * sim.tensorsketch_fft([x1, y], hs, ss, D) + b * sim.tensorsketch_fft([x2, y], hs, ss, D)
    assert np.max(np.abs(lhs - rhs)) < 1e-12


def test_tensorsketch_commutativity_under_swapped_hashes():
    rng = np.random.default_rng(44)
    d, D = 128, 256
    x, y = rng.standard_normal(d), rng.standard_normal(d)
    hs, ss = sim.sample_hashes(2, d, D, rng)
    t1 = sim.tensorsketch_fft([x, y], [hs[0], hs[1]], [ss[0], ss[1]], D)
    t2 = sim.tensorsketch_fft([y, x], [hs[1], hs[0]], [ss[1], ss[0]], D)
    assert np.max(np.abs(t1 - t2)) < 1e-12


def test_unbiased_polynomial_kernel_estimator():
    ub = sim.verify_unbiased_kernel_estimation(d=64, D=256, n_trials=1000, seed=55)
    assert ub["p=2"]["rel_bias"] < 0.03
    assert ub["p=2"]["z_score"] < 3.0
    assert ub["p=3"]["rel_bias"] < 0.05
    assert ub["p=3"]["z_score"] < 3.0


def test_variance_scales_inversely_with_sketch_dim():
    ub = sim.verify_unbiased_kernel_estimation(d=64, D=256, n_trials=200, seed=66)
    vp = ub["variance_p2"]
    assert vp["D=128"] > 3.0 * vp["D=512"]
    assert vp["D=512"] > 3.0 * vp["D=2048"]


def test_complexity_and_memory_collapse_monotonic():
    s256 = sim.estimate_ops_and_bytes(d=256, D=1024, p=2)
    s2048 = sim.estimate_ops_and_bytes(d=2048, D=1024, p=2)
    s512_p3 = sim.estimate_ops_and_bytes(d=512, D=1024, p=3)
    assert s2048["flop_reduction"] > s256["flop_reduction"]
    assert s2048["flop_reduction"] > 100.0
    assert abs(s2048["memory_reduction"] - 2048.0) < 1e-9
    assert s512_p3["flop_reduction"] > 3000.0
