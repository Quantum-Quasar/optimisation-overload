"""Unit and numerical-parity tests for `spinquant-cayley-rotation-opt`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    cayley_retract,
    generate_outlier_workload,
    run_alg1_spinquant_cayley_rgd,
    run_alg2_spinquant_block_cayley,
    run_all_benchmarks,
    run_d1_no_rotation_w4a4,
    run_d2_unconstrained_sgd,
    run_d3_diagonal_smoothquant,
    run_ref_fixed_hadamard,
    sylvester_hadamard,
)


def test_cayley_retract_preserves_so_d() -> None:
    rng = np.random.default_rng(7)
    d = 32
    m = rng.normal(0.0, 1.0, size=(d, d))
    a_skew = m - m.T
    r = cayley_retract(a_skew, np.eye(d), lr=0.7)
    assert np.linalg.norm(r.T @ r - np.eye(d)) < 1e-13
    assert abs(np.linalg.det(r) - 1.0) < 1e-12


def test_hadamard_exact_orthogonality() -> None:
    h = sylvester_hadamard(64)
    assert np.linalg.norm(h.T @ h - np.eye(64)) < 1e-13


def test_spinquant_beats_hadamard_and_dead_ends() -> None:
    x, w = generate_outlier_workload("hadamard_aligned_outliers", 7221)
    a1 = run_alg1_spinquant_cayley_rgd(x, w)
    a2 = run_alg2_spinquant_block_cayley(x, w)
    ref_h = run_ref_fixed_hadamard(x, w)
    d1 = run_d1_no_rotation_w4a4(x, w)
    d3 = run_d3_diagonal_smoothquant(x, w)
    assert a1.ortho_err < 1e-12 and a2.ortho_err < 1e-12
    assert a1.w4a4_sqnr_db > ref_h.w4a4_sqnr_db + 1.5
    assert a2.w4a4_sqnr_db > ref_h.w4a4_sqnr_db + 1.0
    assert a1.w4a4_sqnr_db > d1.w4a4_sqnr_db + 6.0
    assert a1.w4a4_sqnr_db > d3.w4a4_sqnr_db + 5.0


def test_unconstrained_sgd_breaks_invariance() -> None:
    x, w = generate_outlier_workload("dual_subspace_spikes", 7222)
    d2 = run_d2_unconstrained_sgd(x, w)
    assert d2.ortho_err > 0.25
    assert d2.invariance_fp64_err > 0.05


def test_block_cayley_flop_ratio() -> None:
    x, w = generate_outlier_workload("extreme_channel_outliers", 7223)
    a2 = run_alg2_spinquant_block_cayley(x, w, block_size=16)
    assert abs(a2.opt_flops_ratio - (1.0 / 16.0)) < 1e-12


def test_deterministic_benchmarks() -> None:
    r1 = run_all_benchmarks()
    r2 = run_all_benchmarks()
    for a, b in zip(r1, r2):
        assert a["alg1"].w4a4_sqnr_db == b["alg1"].w4a4_sqnr_db
        assert a["alg2"].w4a4_sqnr_db == b["alg2"].w4a4_sqnr_db
