"""Unit and numerical-parity tests for stochastic-computing-bitstream-nn."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    EDGE_HW_MODELS,
    bipolar_xnor_mul,
    generate_sobol_2d,
    progressive_early_exit_classifier,
    run_mac_accuracy_sweep,
)


def test_sobol_2d_exact_dyadic_products():
    u0, u1 = generate_sobol_2d(64)
    for x in (-0.75, -0.5, 0.0, 0.25, 0.5, 0.75):
        for w in (-0.5, 0.0, 0.5):
            got = bipolar_xnor_mul(x, w, u0, u1)
            assert abs(got - x * w) < 1e-9, f"Mismatch for {x}*{w}: {got}"


def test_correlated_sobol_computes_one_minus_abs_diff():
    u0, _ = generate_sobol_2d(64)
    for x, w in [(0.5, -0.5), (0.75, -0.25), (-0.5, 0.5)]:
        got = bipolar_xnor_mul(x, w, u0, u0)
        expected_corr = 1.0 - abs(x - w)
        assert abs(got - expected_corr) < 1e-9


def test_sobol_beats_lfsr_and_correlated():
    sw = run_mac_accuracy_sweep(trials=30, k=16, L=64, seed=2026)
    assert sw["rmse_sobol_L64"] * 4.0 < sw["rmse_lfsr_L64"]
    assert sw["rmse_correlated_L64"] > 1.0


def test_progressive_early_exit_saves_cycles():
    ee = progressive_early_exit_classifier(num_samples=120, dim=16, margin_thresh=0.55, seed=2026)
    assert ee["acc_early_exit"] >= 0.93
    assert ee["cycle_reduction_vs_64"] >= 2.0


def test_edge_hardware_roofline_ordering():
    bin8 = EDGE_HW_MODELS["Binary-INT8-MAC"]
    sob64 = EDGE_HW_MODELS["Sobol-SC-L64"]
    sobee = EDGE_HW_MODELS["Sobol-EarlyExit-Avg26"]
    lfsr = EDGE_HW_MODELS["LFSR-SC-IsoAcc-L2048"]
    assert sobee.total_energy_fj < sob64.total_energy_fj < bin8.total_energy_fj < lfsr.total_energy_fj
    assert sob64.nand2_gates * 5 <= bin8.nand2_gates
