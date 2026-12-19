"""Unit and numerical-parity tests for log-number-system-lns-gemm."""

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from simulator import (  # noqa: E402
    compute_4nm_roofline,
    evaluate_error_accumulation,
    gemm_pwl4_mitchell_linacc,
    gemm_raw_mitchell,
    mitchell_log2_mag,
    pwl4_log2_mag,
)


def test_pwl4_log2_beats_raw_mitchell_accuracy():
    x = np.linspace(1.0, 2.0, 2000, endpoint=False)
    true_log = np.log2(x)
    err_raw = np.max(np.abs(mitchell_log2_mag(x) - true_log))
    err_pwl = np.max(np.abs(pwl4_log2_mag(x, frac_bits=8) - true_log))
    assert err_raw > 0.08
    assert err_pwl < 0.015
    assert abs(np.mean(pwl4_log2_mag(x, frac_bits=8) - true_log)) < 0.004


def test_raw_mitchell_systematic_one_sided_bias():
    a = np.full((4, 16), 1.5)
    b = np.full((16, 4), 1.5)
    ref = a @ b
    res = gemm_raw_mitchell(a, b)
    rel_err = np.mean((res - ref) / ref)
    assert abs(rel_err - (-1.0 / 9.0)) < 1e-12


def test_pwl4_eliminates_positive_gemm_bias():
    metrics = evaluate_error_accumulation(k_values=[64, 256], seed=2026)
    assert metrics["pos_raw_mitchell"][256][0] > 0.035
    assert metrics["pos_pwl4_linacc_f5"][256][0] < 0.002


def test_linacc_beats_pure_lns_cancellation():
    metrics = evaluate_error_accumulation(k_values=[64, 256], seed=2026)
    rmse_pwl = metrics["zm_pwl4_linacc_f5"][256][0]
    rmse_pure = metrics["zm_pure_lns_f4"][256][0]
    assert rmse_pwl < 0.015
    assert rmse_pure > 10.0 * rmse_pwl


def test_4nm_roofline_ordering():
    roof = compute_4nm_roofline()
    assert roof["LNS10_PWL4_LinAcc"].tops_per_watt > 2.3 * roof["FP8_E4M3_MAC"].tops_per_watt
    assert roof["LNS8_LogMul_LinAcc"].tops_per_watt > 2.7 * roof["FP8_E4M3_MAC"].tops_per_watt
    assert roof["PureLNS_F8_PhiROM"].energy_pj_per_mac > roof["FP8_E4M3_MAC"].energy_pj_per_mac
    assert roof["PureLNS_F8_PhiROM"].area_um2_per_mac > roof["FP8_E4M3_MAC"].area_um2_per_mac


def test_exact_power_of_two_parity():
    a = np.array([[2.0, -4.0], [0.5, 8.0]], dtype=np.float64)
    b = np.array([[1.0, 2.0], [-0.25, 0.5]], dtype=np.float64)
    res = gemm_pwl4_mitchell_linacc(a, b, frac_bits=5)
    assert np.max(np.abs(res - (a @ b))) < 1e-12
