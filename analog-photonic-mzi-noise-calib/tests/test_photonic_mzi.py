"""Unit and numerical-parity tests for `analog-photonic-mzi-noise-calib/`."""

import os
import sys
import numpy as np

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB_DIR)

from simulator import (
    PhotonicHardwareSpec,
    bitbudget_coopt_solve,
    clements_decompose,
    clements_reconstruct,
    evaluate_mixed_signal_point,
    mzi_2x2,
    random_haar_unitary,
    simulate_thermal_drift_rad,
    thermotrack_mzi_calibrate,
)


def test_mzi_2x2_unitarity():
    for theta, phi in ((0.0, 0.0), (0.7, 1.2), (-1.3, 2.9)):
        T = mzi_2x2(theta, phi)
        err = np.max(np.abs(T.conj().T @ T - np.eye(2)))
        assert err < 1e-14


def test_clements_exact_fp64_parity():
    for N in (4, 8, 12):
        U = random_haar_unitary(N, seed=10 + N)
        gates, diag = clements_decompose(U)
        assert len(gates) == N * (N - 1) // 2
        U_rec = clements_reconstruct(N, gates, diag)
        assert np.max(np.abs(U - U_rec)) < 1e-12


def test_thermotrack_mzi_cancels_drift_and_crosstalk():
    hw = PhotonicHardwareSpec()
    U = random_haar_unitary(6, seed=21)
    gates, diag = clements_decompose(U)
    dt, dp = simulate_thermal_drift_rad(len(gates), delta_T_kelvin=3.0, hw=hw, seed=21)
    res = thermotrack_mzi_calibrate(6, gates, diag, U, dt, dp, hw, num_iters=6, det_noise_std=1e-3, seed=55)
    assert res["open_rel_err"] > 0.35
    assert res["cal_rel_err"] < 0.005
    assert res["mse_reduction_x"] > 5000.0


def test_bitbudget_coopt_achieves_sub_pj_mac():
    hw = PhotonicHardwareSpec()
    sol = bitbudget_coopt_solve(hw, target_sqnr_db=30.0, analog_enob=7.0)
    opt64 = sol["opt_n64"]
    assert opt64["e_total_mac_pj"] < 0.10
    assert opt64["sqnr_db"] >= 30.0
    assert sol["f2_12bit_n64"]["e_total_mac_pj"] > 1.5
    assert sol["f3_4bit_n8"]["sqnr_db"] < 20.0


def test_adc_overprovisioning_diminishing_returns():
    hw = PhotonicHardwareSpec()
    p10 = evaluate_mixed_signal_point(64, 8, 10, 7.0, hw)
    p14 = evaluate_mixed_signal_point(64, 8, 14, 7.0, hw)
    # 4 extra bits -> ~16x ADC energy blowup for < 0.1 dB SQNR gain
    assert p14["e_adc_fj"] == 16.0 * p10["e_adc_fj"]
    assert (p14["sqnr_db"] - p10["sqnr_db"]) < 0.1
