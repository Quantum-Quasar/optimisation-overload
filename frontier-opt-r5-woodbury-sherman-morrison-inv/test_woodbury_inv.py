"""Pytest suite for Sherman-Morrison-Woodbury Low-Rank Inverse Update (Phase 2 Round 5)."""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    full_inv_flops,
    make_well_conditioned_problem,
    naive_inv_update,
    run_online_rls_stream,
    sherman_morrison_rank1,
    woodbury_flops,
    woodbury_update,
    woodbury_update_symmetric,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


@pytest.mark.parametrize("N,k", [(64, 1), (64, 16), (128, 4), (256, 1), (256, 16), (512, 4)])
def test_woodbury_exact_left_and_right_inverse_parity(N: int, k: int) -> None:
    A, A_inv, U, C, V = make_well_conditioned_problem(N, k, seed=N + k)
    W_ref = naive_inv_update(A, U, C, V)
    W_wood = woodbury_update(A_inv, U, C, V)
    A_new = A + (U @ C) @ V

    rel_err = float(np.linalg.norm(W_wood - W_ref, "fro") / np.linalg.norm(W_ref, "fro"))
    right_res = float(np.linalg.norm(A_new @ W_wood - np.eye(N), ord=2))
    left_res = float(np.linalg.norm(W_wood @ A_new - np.eye(N), ord=2))

    assert rel_err < 1e-12
    assert right_res < 1e-12
    assert left_res < 1e-12


def test_sherman_morrison_rank1_matches_general_woodbury() -> None:
    A, A_inv, U, C, V = make_well_conditioned_problem(128, 1, seed=17)
    W_sm = sherman_morrison_rank1(A_inv, U[:, 0], V[0, :], float(C[0, 0]))
    W_ref = naive_inv_update(A, U, C, V)
    assert np.allclose(W_sm, W_ref, rtol=1e-12, atol=1e-12)


def test_symmetric_spd_woodbury_matches_naive_and_preserves_symmetry() -> None:
    for k in (1, 4, 16):
        A, A_inv, U, C, V = make_well_conditioned_problem(128, k, seed=31 + k, symmetric=True)
        W_sym = woodbury_update_symmetric(A_inv, U, C)
        W_ref = naive_inv_update(A, U, C, V)
        assert np.allclose(W_sym, W_ref, rtol=1e-12, atol=1e-12)
        assert np.allclose(W_sym, W_sym.T, rtol=1e-13, atol=1e-13)


def test_zero_update_recovers_exact_A_inv() -> None:
    A, A_inv, U, C, V = make_well_conditioned_problem(64, 4, seed=5)
    W_zero = woodbury_update(A_inv, np.zeros_like(U), C, V)
    assert np.array_equal(W_zero, A_inv)


def test_flop_dominance_and_scaling_ratios() -> None:
    assert full_inv_flops(64) > woodbury_flops(64, 1)
    assert full_inv_flops(512) / woodbury_flops(512, 1) > 150.0
    assert full_inv_flops(1024) / woodbury_flops(1024, 1) > 300.0
    assert full_inv_flops(1024) / woodbury_flops(1024, 1, symmetric=True) > 500.0


def test_online_rls_20_step_stream_low_drift() -> None:
    rls = run_online_rls_stream(N=256, steps=20, k=1, seed=99)
    assert rls["cumulative_rel_drift"] < 1e-12
    assert rls["wall_speedup"] > 2.0


def test_lean_proofs_pure_core_and_compile() -> None:
    src = PROOFS_PATH.read_text(encoding="utf-8")
    code = re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", src, flags=re.DOTALL))
    assert not re.search(r"\bimport\s+Mathlib\b", code)
    assert not re.search(r"\bsorry\b", code)
    assert not re.search(r"\baxiom\b", code)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 10

    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    proc = subprocess.run([lean_exe, str(PROOFS_PATH)], cwd=str(LAB_DIR), capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean compile failed:\n{proc.stdout}\n{proc.stderr}"
