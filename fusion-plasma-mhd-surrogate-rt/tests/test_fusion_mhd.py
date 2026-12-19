"""Unit & numerical-parity tests for `fusion-plasma-mhd-surrogate-rt/`."""

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    compute_wcet_certificates,
    evaluate_disruption_early_warning,
    make_ssm_mhd_weights,
    simulate_closed_loop_vde,
    ssm_mhd_static_dag_recurrent,
    ssm_mhd_unrolled_reference,
)


def test_static_dag_fp64_exact_parity():
    rng = np.random.default_rng(11)
    weights = make_ssm_mhd_weights(seed=11)
    sensors = rng.standard_normal((48, 32))
    ref_c, ref_p = ssm_mhd_unrolled_reference(sensors, weights)
    dag_c, dag_p = ssm_mhd_static_dag_recurrent(sensors, weights, int8=False)
    assert np.max(np.abs(ref_c - dag_c)) < 1e-12
    assert np.max(np.abs(ref_p - dag_p)) < 1e-12


def test_static_dag_int8_accuracy():
    rng = np.random.default_rng(17)
    weights = make_ssm_mhd_weights(seed=17)
    sensors = rng.standard_normal((64, 32))
    ref_c, _ = ssm_mhd_unrolled_reference(sensors, weights)
    q8_c, _ = ssm_mhd_static_dag_recurrent(sensors, weights, int8=True)
    rel_err = np.linalg.norm(ref_c - q8_c) / np.linalg.norm(ref_c)
    assert rel_err < 0.015


def test_cbf_zero_breaches_and_raw_nn_falsified():
    cbf = simulate_closed_loop_vde(n_steps=1000, use_cbf=True, seed=42)
    raw = simulate_closed_loop_vde(n_steps=1000, use_cbf=False, seed=42)
    assert cbf["wall_breaches"] == 0.0
    assert cbf["coil_violations"] == 0.0
    assert raw["wall_breaches"] > 0.0


def test_wcet_hard_deadline_certificates():
    wcets = compute_wcet_certificates(deadline_us=1000.0)
    assert wcets["static_dag_int8"].meets_hard_deadline
    assert wcets["static_dag_int8"].total_wcet_us < 200.0
    assert not wcets["fem_grad_shafranov"].meets_hard_deadline
    assert not wcets["dynamic_transformer"].meets_hard_deadline


def test_disruption_early_warning_lead_time():
    ew = evaluate_disruption_early_warning(n_shots=40, seed=42)
    assert ew["recall"] == 1.0
    assert ew["false_alarm_rate"] == 0.0
    assert ew["min_lead_time_ms"] >= 10.0
