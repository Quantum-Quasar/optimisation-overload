"""Pytest suite for SwiGLU Gate-First Early-Exit & Output-Sparsity Column/Row Pruning."""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    FFNWeights,
    benchmark_exact_reglu_zero_skip,
    benchmark_swiglu_threshold_pareto,
    dense_ffn,
    gate_first_sparse_ffn,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_exact_reglu_zero_skip_machine_precision_parity() -> None:
    """ReGLU zero-skipping (tau=0) matches dense FFN to <1e-12 across sparsity 0..90%."""
    rows = benchmark_exact_reglu_zero_skip(
        sparsities=(0.0, 0.25, 0.5, 0.8, 0.9), d=512, d_ff=2048, seed=42
    )
    for r in rows:
        assert r.max_abs_err < 1e-12
        expected_ratio = (1.0 + 2.0 * (1.0 - r.actual_sparsity)) / 3.0
        assert r.flop_ratio == pytest.approx(expected_ratio, abs=1e-4)


def test_exact_fifty_and_ninety_percent_flop_formulas() -> None:
    """50% sparsity gives 2/3 FLOPs (1.5x); 90% sparsity gives 0.40 FLOPs (2.5x)."""
    rows = benchmark_exact_reglu_zero_skip(sparsities=(0.5, 0.9), d=512, d_ff=2048, seed=42)
    assert rows[0].flop_ratio == pytest.approx(2.0 / 3.0, abs=1e-3)
    assert rows[0].flop_reduction_x == pytest.approx(1.5, abs=1e-2)
    assert rows[1].flop_ratio == pytest.approx(0.4, abs=1e-3)
    assert rows[1].flop_reduction_x == pytest.approx(2.5, abs=1e-2)


def test_100_percent_sparsity_returns_exact_zero_vector() -> None:
    """When all gates are skipped (k_active = 0), output is exact zeros matching dense ReGLU."""
    w = FFNWeights(d=256, d_ff=1024, seed=7)
    x = np.random.default_rng(8).standard_normal(256)
    y_dense = dense_ffn(x, w, bias_g=-100.0, act="relu")
    y_sparse, k = gate_first_sparse_ffn(x, w, tau=0.0, bias_g=-100.0, act="relu")
    assert k == 0
    assert np.array_equal(y_dense, y_sparse)
    assert np.all(y_sparse == 0.0)


def test_swiglu_l2_error_bound_holds_universally() -> None:
    """Theoretical L2 error bound ||y - y_hat||_2 <= tau * ||u_skip||_2 * ||W_down_skip||_F holds at every sparsity."""
    rows = benchmark_swiglu_threshold_pareto(
        sparsities=(0.0, 0.25, 0.5, 0.7, 0.8, 0.9), d=512, d_ff=2048, seed=42
    )
    for r in rows:
        assert r.bound_holds, f"Bound violated at s={r.actual_sparsity}: {r.actual_l2_err} > {r.l2_upper_bound}"
    # Monotone RMSE increase as sparsity increases
    rmses = [r.rel_rmse for r in rows]
    for prev, curr in zip(rmses, rmses[1:]):
        assert curr >= prev - 1e-12


def test_swiglu_low_rmse_at_25_and_50_percent_sparsity() -> None:
    """On trained-LLM-like heavy-tailed gates, 25% sparsity has <1% RMSE and 50% sparsity has <5% RMSE."""
    rows = benchmark_swiglu_threshold_pareto(sparsities=(0.25, 0.5), d=1024, d_ff=4096, seed=42)
    assert rows[0].rel_rmse < 0.01
    assert rows[1].rel_rmse < 0.05


def test_swiglu_tau_zero_matches_dense() -> None:
    """At tau = 0.0, SwiGLU gate-first skip matches dense SwiGLU to machine precision."""
    w = FFNWeights(d=256, d_ff=1024, gate_gain=3.5, seed=9)
    x = np.random.default_rng(10).standard_normal(256)
    y_dense = dense_ffn(x, w, bias_g=-2.5, act="silu")
    y_sparse, k = gate_first_sparse_ffn(x, w, tau=0.0, bias_g=-2.5, act="silu")
    assert k == 1024
    assert float(np.max(np.abs(y_dense - y_sparse))) < 1e-12


def test_deterministic_reproducibility() -> None:
    """Repeated runs with the same seed produce bitwise identical outputs."""
    r1 = benchmark_exact_reglu_zero_skip(sparsities=(0.5,), d=256, d_ff=1024, seed=99)[0]
    r2 = benchmark_exact_reglu_zero_skip(sparsities=(0.5,), d=256, d_ff=1024, seed=99)[0]
    assert r1.n_active == r2.n_active
    assert r1.max_abs_err == r2.max_abs_err
    assert r1.flop_ratio == r2.flop_ratio


def test_lean4_proofs_compile_clean_pure_init() -> None:
    """proofs.lean compiles with pure Lean 4 Init only (>=10 theorems, 0 sorry, 0 axioms, 0 Mathlib)."""
    lean_file = LAB_DIR / "proofs.lean"
    code = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))
    assert "import Mathlib" not in code
    assert re.search(r"\bsorry\b", code) is None
    assert re.search(r"\baxiom\b", code) is None
    theorems = re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >=10 theorems, found {len(theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 failed:\n{proc.stdout}\n{proc.stderr}"
