"""Pytest suite for `frontier-opt-r12-qr-francis-implicit-bulge-chase/`."""

from __future__ import annotations

import pathlib
import subprocess

import numpy as np
import pytest

from sim import (
    _givens_cs,
    build_symmetric_tridiagonal,
    explicit_dense_qr_eigvals,
    implicit_francis_qr_eigh,
    wilkinson_shift,
)

ROOT = pathlib.Path(__file__).resolve().parent


def test_givens_rotation_orthogonality_and_det_one() -> None:
    for x, z in ((3.0, 4.0), (-1.5, 2.7), (1e-8, 1.0), (0.0, 5.0)):
        c, s, r = _givens_cs(x, z)
        g = np.array([[c, -s], [s, c]], dtype=np.float64)
        assert np.linalg.norm(g.T @ g - np.eye(2), ord="fro") < 1e-14
        assert abs(np.linalg.det(g) - 1.0) < 1e-14
        v = g.T @ np.array([x, z], dtype=np.float64)
        assert abs(v[0] - r) < 1e-13
        assert abs(v[1]) < 1e-13


def test_wilkinson_shift_beats_rayleigh_on_counterexample() -> None:
    d, e = build_symmetric_tridiagonal(2, mode="wilkinson_2x2")
    assert wilkinson_shift(0.0, 1.0, 0.0) == pytest.approx(-1.0)
    r_wilk = implicit_francis_qr_eigh(d, e, shift_type="wilkinson")
    r_ray = implicit_francis_qr_eigh(d, e, shift_type="rayleigh", max_sweeps_per_eig=25)
    assert r_wilk.sweeps <= 2
    assert r_wilk.max_eval_err < 1e-12
    assert np.allclose(r_wilk.evals, [-1.0, 1.0], atol=1e-12)
    # Rayleigh shift mu=0 stalls completely on [[0, 1], [1, 0]]
    assert r_ray.max_eval_err > 0.5


def test_exact_eigenvalues_well_spaced_and_clustered() -> None:
    for mode in ("well_spaced", "clustered"):
        d, e = build_symmetric_tridiagonal(64, mode=mode, seed=2026)
        r = implicit_francis_qr_eigh(d, e, compute_vectors=False, shift_type="wilkinson")
        assert r.max_eval_err < 1e-11
        assert r.trace_err < 1e-11
        assert r.fro_err < 1e-11
        assert r.sweeps_per_eig <= 3.0


def test_deflation_on_exact_zero_off_diagonal() -> None:
    d, e = build_symmetric_tridiagonal(40, mode="decoupled", seed=2026)
    r = implicit_francis_qr_eigh(d, e, compute_vectors=True, shift_type="wilkinson")
    assert r.max_eval_err < 1e-11
    assert r.orth_err < 1e-11
    assert r.recon_err < 1e-11


def test_eigenvector_orthogonality_and_spectral_reconstruction() -> None:
    d, e = build_symmetric_tridiagonal(48, mode="clustered", seed=42)
    r = implicit_francis_qr_eigh(d, e, compute_vectors=True, shift_type="wilkinson")
    assert r.evecs is not None
    assert r.orth_err < 1e-11
    assert r.recon_err < 1e-11
    assert r.max_eval_err < 1e-11


def test_massive_flop_speedup_over_dense_qr_n128() -> None:
    d, e = build_symmetric_tridiagonal(128, mode="well_spaced", seed=2026)
    r_naive = explicit_dense_qr_eigvals(d, e, shifted=False, max_sweeps=100)
    r_sden = explicit_dense_qr_eigvals(d, e, shifted=True, max_sweeps=4 * 128)
    r_fran = implicit_francis_qr_eigh(d, e, compute_vectors=False, shift_type="wilkinson")

    assert r_fran.max_eval_err < 1e-11
    assert r_naive.estimated_flops / r_fran.estimated_flops > 1000.0
    assert r_sden.estimated_flops / r_fran.estimated_flops > 1000.0


def test_scaling_to_n256_exact_and_fast() -> None:
    d, e = build_symmetric_tridiagonal(256, mode="well_spaced", seed=2026)
    r = implicit_francis_qr_eigh(d, e, compute_vectors=False, shift_type="wilkinson")
    assert r.max_eval_err < 1e-11
    assert r.sweeps_per_eig <= 2.5


def test_lean4_proofs_compile_zero_warnings() -> None:
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(ROOT / "proofs.lean")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""
    assert proc.stderr.strip() == ""
