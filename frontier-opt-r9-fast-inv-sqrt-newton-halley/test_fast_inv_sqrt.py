"""Unit and numerical tests for IEEE-754 bit-hack + Newton/Halley 1/sqrt(x) & RMSNorm."""

from __future__ import annotations

import numpy as np

import sim


def test_fp32_lomont_beats_quake_and_below_018_pct():
    x32 = np.geomspace(1e-30, 1e30, 50_000, dtype=np.float64).astype(np.float32)
    e_l = sim.measure_error_fp32(x32, sim.fast_inv_sqrt_fp32(x32, "newton1", sim.LOMONT_FP32_MAGIC))
    e_q = sim.measure_error_fp32(x32, sim.fast_inv_sqrt_fp32(x32, "newton1", sim.QUAKE_FP32_MAGIC))
    assert e_l["max_rel_err"] < 1.8e-3
    assert e_l["max_rel_err"] < e_q["max_rel_err"]


def test_fp32_halley_cubic_beats_newton_quadratic():
    x32 = np.geomspace(1e-30, 1e30, 50_000, dtype=np.float64).astype(np.float32)
    n1 = sim.measure_error_fp32(x32, sim.fast_inv_sqrt_fp32(x32, "newton1"))
    h1 = sim.measure_error_fp32(x32, sim.fast_inv_sqrt_fp32(x32, "halley1"))
    h2 = sim.measure_error_fp32(x32, sim.fast_inv_sqrt_fp32(x32, "halley2"))
    assert n1["mean_rel_err"] / h1["mean_rel_err"] > 20.0
    assert h2["max_rel_err"] < 1e-6
    assert h2["max_ulp"] <= 4


def test_fp64_machine_precision_across_300_decades():
    x64 = np.geomspace(1e-150, 1e150, 20_000, dtype=np.float64)
    h2 = sim.measure_error_fp64(x64, sim.fast_inv_sqrt_fp64(x64, "halley2"))
    h3 = sim.measure_error_fp64(x64, sim.fast_inv_sqrt_fp64(x64, "halley3"))
    n4 = sim.measure_error_fp64(x64, sim.fast_inv_sqrt_fp64(x64, "newton4"))
    assert h2["max_rel_err"] < 1e-11
    assert h3["max_rel_err"] < 1e-15
    assert n4["max_rel_err"] < 1e-15


def test_empirical_quadratic_vs_cubic_error_laws():
    """Directly verify Newton error = -1.5 e^2 - 0.5 e^3 and Halley error = +2.5 e^3 + O(e^4)."""
    x = np.array([2.5, 17.3, 0.07, 1234.5], dtype=np.float64)
    true_y = 1.0 / np.sqrt(x)
    e = 1e-3
    y0 = true_y * (1.0 + e)

    y_nr = sim.newton_step(x, y0)
    nr_rel = (y_nr - true_y) / true_y
    expected_nr = -1.5 * e**2 - 0.5 * e**3
    assert np.max(np.abs(nr_rel - expected_nr)) < 1e-15

    y_ha = sim.halley_step(x, y0)
    ha_rel = (y_ha - true_y) / true_y
    expected_ha = 2.5 * e**3 + 1.875 * e**4 + 0.375 * e**5
    assert np.max(np.abs(ha_rel - expected_ha)) < 1e-15


def test_newton_monotone_underestimation():
    """After 1 Newton step from any positive seed, y_new <= 1/sqrt(x) (up to 1 ULP)."""
    x64 = np.geomspace(1e-50, 1e50, 5_000, dtype=np.float64)
    y1 = sim.fast_inv_sqrt_fp64(x64, "newton1")
    ref = 1.0 / np.sqrt(x64)
    assert np.all(y1 <= ref * (1.0 + 1e-14))


def test_exact_powers_of_four():
    """For x = 4^k, 1/sqrt(x) = 2^(-k) must be recovered to machine precision."""
    ks = np.arange(-12, 13, dtype=np.float64)
    x64 = 4.0 ** ks
    expected = 2.0 ** (-ks)
    y64 = sim.fast_inv_sqrt_fp64(x64, "halley3")
    assert np.max(np.abs(y64 - expected) / expected) < 1e-15


def test_rmsnorm_fp32_and_fp64_end_to_end_equivalence():
    rng = np.random.default_rng(77)
    X32 = rng.standard_normal((128, 512)).astype(np.float32) * 3.0
    W32 = (1.0 + 0.1 * rng.standard_normal(512)).astype(np.float32)
    ref32 = sim.rmsnorm_reference(X32, W32)
    fast32 = sim.rmsnorm_fast_inv_sqrt(X32, W32, method="halley2")
    assert np.linalg.norm(fast32 - ref32) / np.linalg.norm(ref32) < 1e-6

    X64 = rng.standard_normal((64, 256)) * 3.0
    W64 = 1.0 + 0.1 * rng.standard_normal(256)
    ref64 = sim.rmsnorm_reference(X64, W64)
    fast64 = sim.rmsnorm_fast_inv_sqrt(X64, W64, method="halley3")
    assert np.linalg.norm(fast64 - ref64) / np.linalg.norm(ref64) < 1e-15


def test_rmsnorm_near_zero_input_eps_guard():
    """All-zero token activations must remain finite and exact via eps guard."""
    X = np.zeros((16, 64), dtype=np.float32)
    W = np.ones(64, dtype=np.float32)
    out = sim.rmsnorm_fast_inv_sqrt(X, W, eps=1e-6, method="halley2")
    assert np.all(np.isfinite(out))
    assert np.all(out == 0.0)


def test_invalid_method_raises():
    import pytest
    x = np.array([1.0, 2.0], dtype=np.float32)
    with pytest.raises(ValueError):
        sim.fast_inv_sqrt_fp32(x, method="unknown")
    with pytest.raises(ValueError):
        sim.fast_inv_sqrt_fp64(x.astype(np.float64), method="unknown")
