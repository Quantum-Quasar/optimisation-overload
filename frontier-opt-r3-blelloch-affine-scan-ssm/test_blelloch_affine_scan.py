"""Pytest suite for `frontier-opt-r3-blelloch-affine-scan-ssm`."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    scalar_sequential_scan,
    scalar_hillis_steele_scan,
    scalar_blelloch_scan,
    matrix_sequential_scan,
    matrix_hillis_steele_scan,
    matrix_blelloch_scan,
    make_deltanet_inputs,
    run_scalar_sweep,
    probe_graveyard_failures,
)


@pytest.mark.parametrize("T", [8, 64, 256, 1024, 4096])
def test_scalar_blelloch_exact_equivalence_and_work_bounds(T: int) -> None:
    rng = np.random.default_rng(100 + T)
    a = rng.uniform(0.7, 0.99, size=(T, 8))
    b = rng.standard_normal((T, 8))
    h_seq = scalar_sequential_scan(a, b)
    h_hs, w_hs, span_hs = scalar_hillis_steele_scan(a, b)
    h_bl, w_bl, span_bl = scalar_blelloch_scan(a, b)

    assert np.max(np.abs(h_bl - h_seq)) < 1e-12
    assert np.max(np.abs(h_hs - h_seq)) < 1e-12
    assert w_bl == 2 * (T - 1)
    assert w_bl < w_hs
    assert span_bl < T - 1


@pytest.mark.parametrize("T", [64, 256, 1024])
def test_matrix_deltanet_noncommutative_exact_equivalence(T: int) -> None:
    A, B = make_deltanet_inputs(T, d_mat=8)
    S_seq = matrix_sequential_scan(A, B)
    S_hs, w_hs, _ = matrix_hillis_steele_scan(A, B)
    S_bl, w_bl, _ = matrix_blelloch_scan(A, B)

    assert np.max(np.abs(S_bl - S_seq)) < 1e-12
    assert np.max(np.abs(S_hs - S_seq)) < 1e-12
    assert w_bl == 2 * (T - 1)
    assert w_bl < w_hs


def test_identity_monoid_behavior() -> None:
    T = 64
    a = np.ones((T, 4))
    b = np.arange(1, T + 1, dtype=np.float64)[:, None] * np.ones((1, 4))
    h_bl, _, _ = scalar_blelloch_scan(a, b)
    expected = np.cumsum(b, axis=0)
    assert np.max(np.abs(h_bl - expected)) < 1e-12


def test_64k_headline_work_and_span_reduction() -> None:
    rows = run_scalar_sweep(lengths=[65536], dim=8)
    r = rows[0]
    assert r["err_bl"] < 1e-12
    assert r["hs_work"] == 983041
    assert r["bl_work"] == 131070
    assert r["redundant_work_eliminated"] == 851971
    assert r["work_reduction_vs_hs"] > 7.49
    assert r["span_reduction_vs_seq"] > 2047.0


def test_graveyard_failure_modes_quantified() -> None:
    gv = probe_graveyard_failures()
    assert gv["G1_hillis_steele_work_explosion"]["redundant_ops_eliminated"] == 851971
    assert gv["G2_sequential_linear_span_wall"]["span_reduction_x"] > 2047.0
    assert gv["G3_commutative_operand_order_bug"]["max_abs_err"] > 4.0
    assert gv["G4_unbounded_decay_overflow"]["produced_nonfinite_overflow"] is True
