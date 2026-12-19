"""Pytest test suite for Joint Activation-Weight Salience Migration (JointSalience-AWQ)."""

from __future__ import annotations

import numpy as np

import sim


def test_fp64_diagonal_equivalence() -> None:
    """Exact diagonal equivalence ||(X diag(s)^-1)(diag(s) W) - X W||_inf < 1e-11 across seeds."""
    for seed in (7, 42, 99):
        err = sim.verify_fp64_diagonal_equivalence(in_features=128, out_features=64, seed=seed)
        assert err < 1e-11, f"Diagonal equivalence error too large for seed={seed}: {err}"


def test_determinism_identical_runs() -> None:
    """Simulator must produce bit-identical metrics across repeated runs with the same seed."""
    r1 = sim.run_benchmark_suite(seed=42)
    r2 = sim.run_benchmark_suite(seed=42)
    assert r1 == r2


def test_w4a8_id_joint_salience_dominates() -> None:
    """In W4A8 ID, JointSalience-AWQ must outperform RTN, SmoothQuant (alpha=0.5), and Uncalibrated AWQ."""
    w4_id = sim.run_benchmark_suite(seed=42)["W4A8_ID"]
    joint = w4_id["joint_salience_awq"]
    assert joint.mse < w4_id["rtn"].mse * 0.30
    assert joint.sqnr_db > w4_id["smoothquant_a05"].sqnr_db + 1.5
    assert joint.sqnr_db > w4_id["uncalibrated_awq"].sqnr_db + 1.5
    assert joint.cos_sim > 0.997


def test_w4a8_ood_joint_salience_and_static_clamp_dominate() -> None:
    """Under W4A8 OOD shift, both static clamping and full JointSalience-AWQ must avoid the OOD collapse."""
    w4_ood = sim.run_benchmark_suite(seed=42)["W4A8_OOD"]
    joint = w4_ood["joint_salience_awq"]
    static_clamp = w4_ood["joint_salience_static"]

    # Static clamp alone prevents catastrophic OOD collapse seen in SQ0.5 and Uncalibrated AWQ
    assert static_clamp.mse < w4_ood["smoothquant_a05"].mse * 0.10
    assert static_clamp.mse < w4_ood["uncalibrated_awq"].mse * 0.10

    # Full JointSalience-AWQ with OOD guard achieves >22 dB SQNR and >30x MSE reduction vs SQ0.5/AWQ
    assert joint.sqnr_db > 22.0
    assert joint.mse < w4_ood["smoothquant_a05"].mse / 30.0
    assert joint.mse < w4_ood["uncalibrated_awq"].mse / 30.0
    assert joint.mse < w4_ood["rtn"].mse / 2.5


def test_w8a8_id_and_ood_joint_salience_dominates() -> None:
    """In W8A8 ID and OOD, JointSalience-AWQ must achieve the highest SQNR and lowest MSE."""
    res = sim.run_benchmark_suite(seed=42)
    w8_id = res["W8A8_ID"]
    w8_ood = res["W8A8_OOD"]

    assert w8_id["joint_salience_awq"].sqnr_db > 38.0
    assert w8_id["joint_salience_awq"].mse < w8_id["smoothquant_a05"].mse
    assert w8_id["joint_salience_awq"].mse < w8_id["uncalibrated_awq"].mse
    assert w8_id["joint_salience_awq"].mse < w8_id["rtn"].mse / 20.0

    assert w8_ood["joint_salience_awq"].sqnr_db > 38.5
    assert w8_ood["joint_salience_awq"].mse < w8_ood["smoothquant_a05"].mse / 100.0
    assert w8_ood["joint_salience_awq"].mse < w8_ood["uncalibrated_awq"].mse / 100.0
    assert w8_ood["joint_salience_awq"].mse < w8_ood["rtn"].mse / 15.0


def test_bitwidth_aware_scale_clamp_invariants() -> None:
    """Scale clamp bounds s_min >= 1.0 and s_max <= {6.0 (W4), 24.0 (W8)} must hold strictly."""
    W, X_cal, _, X_ood = sim.generate_outlier_workload(seed=42)
    s_w4_cal = sim.compute_joint_salience_awq_scales(X_cal, W, w_bits=4, a_bits=8, X_online=None)
    s_w4_ood = sim.compute_joint_salience_awq_scales(X_cal, W, w_bits=4, a_bits=8, X_online=X_ood)
    s_w8_ood = sim.compute_joint_salience_awq_scales(X_cal, W, w_bits=8, a_bits=8, X_online=X_ood)

    assert float(np.min(s_w4_cal)) >= 1.0 and float(np.max(s_w4_cal)) <= 6.0
    assert float(np.min(s_w4_ood)) >= 1.0 and float(np.max(s_w4_ood)) <= 6.0
    assert float(np.min(s_w8_ood)) >= 1.0 and float(np.max(s_w8_ood)) <= 24.0


def test_graveyard_unclamped_alpha10_collapses_int4() -> None:
    """Unclamped SmoothQuant alpha=1.0 must collapse W4A8 below RTN in ID and near 0 dB in OOD."""
    res = sim.run_benchmark_suite(seed=42)
    assert res["W4A8_ID"]["smoothquant_a10_unclamped"].sqnr_db < res["W4A8_ID"]["rtn"].sqnr_db
    assert res["W4A8_OOD"]["smoothquant_a10_unclamped"].sqnr_db < 1.0


def test_graveyard_uncalibrated_awq_quiet_channel_amplification() -> None:
    """Uncalibrated AWQ assigns s_j < 0.5 to quiet calibration channels, causing >10 dB OOD drop."""
    res = sim.run_benchmark_suite(seed=42)
    awq_id = res["W4A8_ID"]["uncalibrated_awq"]
    awq_ood = res["W4A8_OOD"]["uncalibrated_awq"]
    assert awq_id.scale_min < 0.5
    assert (awq_id.sqnr_db - awq_ood.sqnr_db) > 12.0
