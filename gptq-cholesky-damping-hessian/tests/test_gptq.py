"""Unit and numerical-parity tests for `gptq-cholesky-damping-hessian`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    generate_lowrank_calibration_workload,
    run_alg1_spectral_adaptive_gptq,
    run_alg2_woodbury_lowrank_gptq,
    run_all_benchmarks,
    run_d1_zero_damp_naive_cholesky,
    run_d2_overdamp_100pct_gptq,
    run_d3_rtn_no_hessian,
    woodbury_hessian_inverse,
)


def test_woodbury_exact_fp64_parity() -> None:
    rng = np.random.default_rng(101)
    d, n = 128, 32
    x = rng.normal(0.0, 1.0, size=(d, n))
    lam = 0.05
    h_damped = (2.0 / n) * (x @ x.T) + lam * np.eye(d)
    h_inv_wb = woodbury_hessian_inverse(x, lam)
    h_inv_dense = np.linalg.inv(h_damped)
    rel_err = np.linalg.norm(h_inv_wb - h_inv_dense) / np.linalg.norm(h_inv_dense)
    assert rel_err < 1e-12


def test_woodbury_symmetry_and_spd() -> None:
    rng = np.random.default_rng(202)
    x = rng.normal(0.0, 1.0, size=(64, 16))
    h_inv = woodbury_hessian_inverse(x, 0.1)
    assert np.allclose(h_inv, h_inv.T, atol=1e-14)
    eigvals = np.linalg.eigvalsh(h_inv)
    assert np.all(eigvals > 0.0)


def test_zero_damp_fails_on_low_rank() -> None:
    w, x_cal, x_eval = generate_lowrank_calibration_workload("lowrank_n24_d128_collinear", 7212)
    d1 = run_d1_zero_damp_naive_cholesky(w, x_cal, x_eval)
    assert d1.cholesky_failed
    assert d1.cond_number > 1e10


def test_novel_algs_beat_overdamp_and_rtn() -> None:
    w, x_cal, x_eval = generate_lowrank_calibration_workload("lowrank_n32_d128_corr", 7211)
    a1 = run_alg1_spectral_adaptive_gptq(w, x_cal, x_eval)
    a2 = run_alg2_woodbury_lowrank_gptq(w, x_cal, x_eval)
    d2 = run_d2_overdamp_100pct_gptq(w, x_cal, x_eval)
    d3 = run_d3_rtn_no_hessian(w, x_eval)
    assert a1.output_sqnr_db > d2.output_sqnr_db + 1.5
    assert a2.output_sqnr_db > d2.output_sqnr_db + 2.5
    assert a2.output_sqnr_db > d3.output_sqnr_db + 4.0


def test_deterministic_outputs() -> None:
    r1 = run_all_benchmarks()
    r2 = run_all_benchmarks()
    for a, b in zip(r1, r2):
        assert a["alg1"].output_sqnr_db == b["alg1"].output_sqnr_db
        assert a["alg2"].output_sqnr_db == b["alg2"].output_sqnr_db


def test_adaptive_damping_stays_bounded() -> None:
    for r in run_all_benchmarks():
        assert 0.005 <= r["alg1"].damp_ratio <= 0.12
        assert r["alg2"].inverse_rel_err < 1e-11
