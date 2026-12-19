"""Pytest unit & numerical parity tests for `muon-newton-schulz-ortho-stability/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    CUBIC_COEFFS,
    EXACT_QUINTIC_COEFFS,
    MUON_COEFFS,
    evaluate_ortho_metrics,
    flop_and_bandwidth_comparison,
    make_conditioned_matrix,
    quantize_bf16,
    run_ns_method,
)


def test_exact_fixed_points_cubic_and_quintic() -> None:
    a3, b3, c3 = CUBIC_COEFFS
    assert a3 * 1.0 + b3 * 1.0 + c3 * 1.0 == pytest.approx(1.0)
    a5, b5, c5 = EXACT_QUINTIC_COEFFS
    assert a5 * 1.0 + b5 * 1.0 + c5 * 1.0 == pytest.approx(1.0)


def test_exact_svd_polar_factor_is_orthonormal() -> None:
    g, polar = make_conditioned_matrix(m=32, n=64, kappa=1e4, seed=11)
    x_svd = run_ns_method(g, method="exact_svd")
    m = evaluate_ortho_metrics(x_svd, polar)
    assert m["ortho_err"] == 0.0
    assert m["polar_rel_err"] == 0.0
    assert m["sv_in_band_pct"] == 100.0


def test_unnormalized_ns_diverges_to_inf_or_nan() -> None:
    g, polar = make_conditioned_matrix(m=32, n=64, kappa=100.0, scale=10.0, seed=2026)
    x_un = run_ns_method(g, method="unnormalized_ns", steps=5)
    m = evaluate_ortho_metrics(x_un, polar)
    assert m["finite"] == 0.0


def test_fp16_unscaled_ns5_overflows() -> None:
    g, polar = make_conditioned_matrix(m=32, n=64, kappa=100.0, scale=10.0, seed=2026)
    x_fp16 = run_ns_method(g, method="fp16_ns5_unscaled", steps=5)
    m = evaluate_ortho_metrics(x_fp16, polar)
    assert m["finite"] == 0.0


def test_ns5_muon_bf16_dominates_cubic_ns_across_kappas() -> None:
    for kappa in (10.0, 1e2, 1e3, 1e4, 1e5):
        g, polar = make_conditioned_matrix(m=64, n=128, kappa=kappa, seed=2026)
        m_muon = evaluate_ortho_metrics(run_ns_method(g, "ns5_muon_bf16", steps=5), polar)
        m_cubic = evaluate_ortho_metrics(run_ns_method(g, "cubic_ns_fp32", steps=5), polar)
        assert m_muon["finite"] == 1.0
        assert m_muon["polar_rel_err"] < m_cubic["polar_rel_err"]
        assert m_muon["sv_in_band_pct"] > m_cubic["sv_in_band_pct"] + 30.0


def test_ns5_muon_polish_tightens_polar_error_at_moderate_kappa() -> None:
    g, polar = make_conditioned_matrix(m=64, n=128, kappa=100.0, seed=2026)
    m_raw = evaluate_ortho_metrics(run_ns_method(g, "ns5_muon_bf16", steps=5), polar)
    m_pol = evaluate_ortho_metrics(run_ns_method(g, "ns5_muon_polish_bf16", steps=5), polar)
    assert m_pol["polar_rel_err"] < m_raw["polar_rel_err"] * 0.35
    assert m_pol["ortho_err"] < m_raw["ortho_err"] * 0.35


def test_bf16_rounding_drift_bounded_vs_fp32() -> None:
    g, _ = make_conditioned_matrix(m=64, n=128, kappa=100.0, seed=2026)
    x32 = run_ns_method(g, "ns5_muon_fp32", steps=5)
    x16 = run_ns_method(g, "ns5_muon_bf16", steps=5)
    drift = float(np.linalg.norm(x16 - x32, ord="fro") / np.linalg.norm(x32, ord="fro"))
    assert drift < 0.035


def test_rectangular_flop_reduction_and_bf16_bandwidth() -> None:
    fl = flop_and_bandwidth_comparison(m=1024, n=4096, steps=5)
    assert fl["flop_reduction_vs_full_svd_x"] > 7.0
    assert fl["h100_tc_speedup_vs_thin_svd_x"] > 10.0
    assert fl["bf16_vs_fp32_bw_reduction_x"] == 2.0
