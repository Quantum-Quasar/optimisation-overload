"""Pytest suite for PolarExpress-SYRK (Phase 2 Round 1, Agent 5/10)."""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    MUON_COEFFS,
    NS5_COEFFS,
    compute_polar_express_schedule,
    eval_odd_quintic,
    make_ill_conditioned_matrix,
    quintic_step_naive,
    quintic_step_naive_flops,
    quintic_step_syrk,
    quintic_step_syrk_flops,
    remez_odd_quintic,
    run_kappa_sweep,
    run_method_to_tol,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


@pytest.mark.parametrize("ell", [0.1, 0.01, 0.001, 0.0001])
def test_remez_minimax_strictly_beats_quintic_ns_and_muon(ell: float) -> None:
    step = remez_odd_quintic(ell, 1.0)
    grid = np.geomspace(ell, 1.0, 2000)
    err_pe = float(np.max(np.abs(1.0 - eval_odd_quintic(step.a, step.b, step.c, grid))))
    err_ns5 = float(np.max(np.abs(1.0 - eval_odd_quintic(*NS5_COEFFS, grid))))
    err_muon = float(np.max(np.abs(1.0 - eval_odd_quintic(*MUON_COEFFS, grid))))
    assert err_pe == pytest.approx(step.max_err, rel=1e-6)
    assert err_pe < err_ns5
    assert err_pe < err_muon


def test_syrk_step_matches_naive_gemm_on_square_and_rectangular() -> None:
    step = remez_odd_quintic(0.01, 1.0)
    for shape in ((64, 64), (64, 128), (128, 64)):
        X, _ = make_ill_conditioned_matrix(shape[0], shape[1], 100.0, seed=7)
        y_naive = quintic_step_naive(X, step.a, step.b, step.c)
        y_syrk = quintic_step_syrk(X, step.a, step.b, step.c)
        assert np.allclose(y_naive, y_syrk, rtol=1e-12, atol=1e-12)


def test_exact_flop_savings_square_and_rectangular() -> None:
    assert 3 * quintic_step_syrk_flops(256, 256) == 2 * quintic_step_naive_flops(256, 256)
    assert quintic_step_syrk_flops(128, 512) < quintic_step_naive_flops(128, 512)
    assert quintic_step_syrk_flops(512, 128) == quintic_step_syrk_flops(128, 512)


def test_polar_express_beats_muon_ns3_ns5_across_ill_conditioned_sweep() -> None:
    sweep = run_kappa_sweep(shape=(128, 128), kappas=(10.0, 100.0, 1000.0, 10000.0), tol=1e-2)
    for kappa, row in sweep.items():
        pe = row["polar_express"]
        mu = row["muon_5"]
        ns5 = row["quintic_ns"]
        ns3 = row["cubic_ns"]
        assert pe.converged and pe.spectral_error <= 1e-2
        assert pe.iters < ns5.iters < ns3.iters
        assert pe.total_flops < ns5.total_flops
        assert pe.total_flops < ns3.total_flops
        assert pe.spectral_error < mu.spectral_error * 0.01
        if kappa <= 1000.0:
            assert pe.total_flops < mu.total_flops


def test_singular_value_contraction_to_unit_interval() -> None:
    X0, polar = make_ill_conditioned_matrix(128, 128, 1000.0, seed=19)
    pe = run_method_to_tol("PolarExpress-SYRK", X0, polar, 1000.0, tol=1e-2)
    assert 0.99 <= pe.sv_min <= 1.01
    assert 0.99 <= pe.sv_max <= 1.01
    assert pe.spectral_error < 1e-3


def test_input_validation_and_schedule_monotonicity() -> None:
    with pytest.raises(ValueError):
        remez_odd_quintic(0.0, 1.0)
    with pytest.raises(ValueError):
        remez_odd_quintic(1.0, 0.5)

    sched = compute_polar_express_schedule(1e-3, max_steps=8, target_err=1e-7)
    for a, b in zip(sched, sched[1:]):
        assert b.max_err < a.max_err


def test_lean_proofs_pure_core_and_compile() -> None:
    src = PROOFS_PATH.read_text(encoding="utf-8")
    code = re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", src, flags=re.DOTALL))
    assert not re.search(r"\bimport\s+Mathlib\b", code)
    assert not re.search(r"\bsorry\b", code)
    assert not re.search(r"\baxiom\b", code)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) == 10

    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    proc = subprocess.run([lean_exe, str(PROOFS_PATH)], cwd=str(LAB_DIR), capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean compile failed:\n{proc.stdout}\n{proc.stderr}"
