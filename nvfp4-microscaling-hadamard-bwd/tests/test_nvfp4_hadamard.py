"""Unit and numerical-parity tests for nvfp4-microscaling-hadamard-bwd."""

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from simulator import (  # noqa: E402
    H16_ORTH,
    apply_rht16,
    effective_bits_per_elem,
    evaluate_bwd_methods,
    quantize_e2m1_sr,
    quantize_fp8_e4m3_scale,
    quantize_ue8m0_scale,
)


def test_h16_exact_orthonormality():
    ident = H16_ORTH @ H16_ORTH.T
    assert np.max(np.abs(ident - np.eye(16))) < 1e-15


def test_rht16_preserves_inner_product():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((16, 64))
    y = rng.standard_normal((64, 16))
    signs = rng.choice([-1.0, 1.0], size=(4, 16))
    xr = apply_rht16(x, signs)
    yr = apply_rht16(y.T, signs)
    assert np.max(np.abs((xr @ yr.T) - (x @ y))) < 1e-12


def test_e2m1_sr_unbiased_and_variance_bound():
    rng = np.random.default_rng(123)
    x = np.linspace(-5.8, 5.8, 117)
    samples = np.stack([quantize_e2m1_sr(x, rng) for _ in range(4000)], axis=0)
    mean_err = np.max(np.abs(np.mean(samples, axis=0) - x))
    assert mean_err < 0.05
    emp_var = np.var(samples, axis=0)
    assert np.max(emp_var) <= 1.05


def test_fp8_e4m3_vs_ue8m0_scale_tightness():
    s = np.array([1.01, 2.05, 4.1, 8.2], dtype=np.float64)
    q_e4m3 = quantize_fp8_e4m3_scale(s)
    q_ue8m0 = quantize_ue8m0_scale(s)
    assert np.all(q_ue8m0 / s > 1.85)
    assert np.all(np.abs(q_e4m3 - s) / s < 0.06)


def test_rht16_sr_beats_dead_ends_under_outliers():
    res = evaluate_bwd_methods(m=32, k=128, n=32, outlier_sigma=13.0, n_trials=64, seed=2026)
    assert res["nvfp4_rht16_sr"].rel_bias_norm < 0.25 * res["naive_nvfp4_rtn"].rel_bias_norm
    assert res["nvfp4_rht16_sr"].accum_mse < 0.10 * res["naive_nvfp4_rtn"].accum_mse
    assert res["nvfp4_rht16_sr"].single_step_mse < 0.60 * res["ue8m0_no_rht_sr"].single_step_mse


def test_dualscale_eliminates_small_gradient_underflow():
    res_tiny = evaluate_bwd_methods(
        m=16, k=64, n=16, outlier_sigma=13.0, grad_scale=1e-4, n_trials=32, seed=99
    )
    assert res_tiny["nvfp4_rht16_sr"].rel_bias_norm > 0.45
    assert res_tiny["dualscale_rht16_sr"].rel_bias_norm < 0.08


def test_effective_bits_per_element():
    assert effective_bits_per_elem(16, 4, 8) == 4.5
    assert effective_bits_per_elem(32, 4, 8) == 4.25
