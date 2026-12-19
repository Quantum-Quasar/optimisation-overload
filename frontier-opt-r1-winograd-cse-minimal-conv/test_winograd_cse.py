"""Unit and numerical parity tests for Winograd minimal filtering + CSE."""

from __future__ import annotations

import numpy as np
from scipy.signal import correlate2d

import sim


def test_scipy_exact_parity_divisible_and_padded():
    rng = np.random.default_rng(101)
    # Test both divisible (32x32 out) and non-divisible (17x19 out -> requires edge padding)
    for H, W in [(34, 34), (19, 21)]:
        x = rng.standard_normal((1, 1, H, W))
        w = rng.standard_normal((1, 1, 3, 3))
        y_ref = correlate2d(x[0, 0], w[0, 0], mode="valid")
        y_dir = sim.conv2d_direct_im2col(x, w)[0, 0]
        y_w2 = sim.conv2d_winograd_cse_2x3(x, w)[0, 0]
        y_w4 = sim.conv2d_winograd_cse_4x3(x, w)[0, 0]
        assert np.max(np.abs(y_dir - y_ref)) < 1e-12
        assert np.max(np.abs(y_w2 - y_ref)) < 1e-12
        assert np.max(np.abs(y_w4 - y_ref)) < 1e-11


def test_multichannel_batched_fp64_parity():
    rng = np.random.default_rng(202)
    x = rng.standard_normal((2, 8, 17, 19))
    w = rng.standard_normal((12, 8, 3, 3))
    y_ref = sim.conv2d_direct_im2col(x, w)
    y_w2 = sim.conv2d_winograd_cse_2x3(x, w)
    y_w4 = sim.conv2d_winograd_cse_4x3(x, w)
    y_w4_dense = sim.conv2d_winograd_dense(x, w, 4, sim.B_T_4x3, sim.G_4x3, sim.A_T_4x3)
    assert np.max(np.abs(y_w2 - y_ref)) < 1e-11
    assert np.max(np.abs(y_w4 - y_ref)) < 1e-11
    assert np.max(np.abs(y_w4 - y_w4_dense)) < 1e-11


def test_cse_transform_networks_match_dense_matrices():
    rng = np.random.default_rng(303)
    d4 = rng.standard_normal((4, 4, 5, 7))
    g3 = rng.standard_normal((3, 3, 5, 7))
    m4 = rng.standard_normal((4, 4, 5, 7))
    d6 = rng.standard_normal((6, 6, 5, 7))
    m6 = rng.standard_normal((6, 6, 5, 7))

    assert np.max(np.abs(sim.bt_2d_cse_2x3(d4) - np.einsum("ij,jk...,lk->il...", sim.B_T_2x3, d4, sim.B_T_2x3))) < 1e-13
    assert np.max(np.abs(sim.g_2d_cse_2x3(g3) - np.einsum("ij,jk...,lk->il...", sim.G_2x3, g3, sim.G_2x3))) < 1e-13
    assert np.max(np.abs(sim.at_2d_cse_2x3(m4) - np.einsum("ij,jk...,lk->il...", sim.A_T_2x3, m4, sim.A_T_2x3))) < 1e-13

    assert np.max(np.abs(sim.bt_2d_cse_4x3(d6) - np.einsum("ij,jk...,lk->il...", sim.B_T_4x3, d6, sim.B_T_4x3))) < 1e-12
    assert np.max(np.abs(sim.g_2d_cse_4x3(g3) - np.einsum("ij,jk...,lk->il...", sim.G_4x3, g3, sim.G_4x3))) < 1e-13
    assert np.max(np.abs(sim.at_2d_cse_4x3(m6) - np.einsum("ij,jk...,lk->il...", sim.A_T_4x3, m6, sim.A_T_4x3))) < 1e-12


def test_cook_toom_builder_exact_f6x6():
    rng = np.random.default_rng(404)
    x = rng.standard_normal((1, 4, 20, 20))
    w = rng.standard_normal((6, 4, 3, 3))
    y_ref = sim.conv2d_direct_im2col(x, w)
    y_f6_frac = sim.conv2d_winograd_dense(x, w, 6, sim.B_T_6x3_FRAC, sim.G_6x3_FRAC, sim.A_T_6x3_FRAC)
    y_f6_int = sim.conv2d_winograd_dense(x, w, 6, sim.B_T_6x3_INT, sim.G_6x3_INT, sim.A_T_6x3_INT)
    assert np.max(np.abs(y_f6_frac - y_ref)) < 1e-11
    assert np.max(np.abs(y_f6_int - y_ref)) < 1e-10


def test_exact_mult_reduction_and_cse_add_counts():
    ops = sim.count_layer_ops(N=4, C_in=128, C_out=128, H_out=32, W_out=32)
    assert abs(ops["f2x2_3x3_cse"]["mult_ratio"] - 2.25) < 1e-12
    assert abs(ops["f4x4_3x3_cse"]["mult_ratio"] - 4.00) < 1e-12
    assert ops["f4x4_3x3_cse"]["bt_adds_cse"] * 4 == ops["f4x4_3x3_cse"]["bt_adds_sparse"] * 3
    assert ops["f4x4_3x3_cse"]["bt_adds_cse"] * 5 == ops["f4x4_3x3_cse"]["bt_adds_dense"] * 2


def test_vandermonde_conditioning_and_fp16_instability():
    vm = sim.vandermonde_conditioning_analysis(seed=2026)
    assert vm["F(2x2, 3x3)"]["cond_BT"] < vm["F(4x4, 3x3)"]["cond_BT"]
    assert vm["F(4x4, 3x3)"]["cond_BT"] < vm["F(6x6, 3x3) [frac]"]["cond_BT"]
    assert vm["F(6x6, 3x3) [frac]"]["cond_BT"] < vm["F(6x6, 3x3) [int]"]["cond_BT"]
    # Integer-point F(6x6, 3x3) collapses in FP16 while F(2x2) stays < 0.2%
    assert vm["F(2x2, 3x3)"]["rel_l2_fp16"] < 2e-3
    assert vm["F(6x6, 3x3) [int]"]["rel_l2_fp16"] > 0.50


def test_pretransformed_weight_caching_parity():
    rng = np.random.default_rng(505)
    x = rng.standard_normal((2, 16, 18, 18)).astype(np.float32)
    w = rng.standard_normal((16, 16, 3, 3)).astype(np.float32)
    U2 = sim.pretransform_weights_cse_2x3(w)
    U4 = sim.pretransform_weights_cse_4x3(w)
    assert np.array_equal(sim.conv2d_winograd_cse_2x3(x, w), sim.conv2d_winograd_cse_2x3(x, w, U_pre=U2))
    assert np.array_equal(sim.conv2d_winograd_cse_4x3(x, w), sim.conv2d_winograd_cse_4x3(x, w, U_pre=U4))


def test_deterministic_reproducibility():
    v1 = sim.vandermonde_conditioning_analysis(seed=777)
    v2 = sim.vandermonde_conditioning_analysis(seed=777)
    assert v1 == v2
