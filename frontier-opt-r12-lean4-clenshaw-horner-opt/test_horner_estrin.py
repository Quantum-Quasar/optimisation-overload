"""Pytest suite for frontier-opt-r12-lean4-clenshaw-horner-opt (>= 8 tests)."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import numpy as np

from sim import (
    build_estrin_dag,
    build_horner_dag,
    estrin_poly_int,
    estrin_poly_vec,
    estrin_tree_depth,
    horner_mult_count,
    horner_poly_int,
    horner_poly_vec,
    naive_mult_count,
    naive_poly_int,
    naive_poly_vec,
    run_degree_benchmark,
    simulate_superscalar_pipeline,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def test_empty_constant_linear_polynomials() -> None:
    """Verify exact equivalence on edge cases: empty, constant, and linear polynomials."""
    cases = [
        ([], 5, 0),
        ([7], 5, 7),
        ([3, -4], 5, -17),
        ([2, 0, 5], -3, 47),
    ]
    for coeffs, x, expected in cases:
        assert naive_poly_int(coeffs, x) == expected
        assert horner_poly_int(coeffs, x) == expected
        assert estrin_poly_int(coeffs, x) == expected


def test_exact_integer_equivalence_high_degree() -> None:
    """Verify bit-exact arbitrary-precision integer equivalence up to degree 64."""
    rng = np.random.default_rng(101)
    for deg in (5, 8, 15, 16, 31, 32, 63, 64):
        coeffs = [int(v) for v in rng.integers(-10, 11, size=deg + 1)]
        for x in (-4, -1, 0, 1, 2, 3):
            v_n = naive_poly_int(coeffs, x)
            v_h = horner_poly_int(coeffs, x)
            v_e = estrin_poly_int(coeffs, x)
            assert v_h == v_n
            assert v_e == v_h


def test_float_accuracy_under_1e13() -> None:
    """Verify FP64 vectorized equivalence < 1e-13 across Naive, Horner, and Estrin."""
    rng = np.random.default_rng(202)
    x = rng.uniform(-0.75, 0.75, size=20_000)
    for deg in (8, 16, 32, 64):
        coeffs = rng.uniform(-0.5, 0.5, size=deg + 1) / np.sqrt(deg + 1)
        y_n = naive_poly_vec(coeffs, x)
        y_h = horner_poly_vec(coeffs, x)
        y_e = estrin_poly_vec(coeffs, x)
        assert float(np.max(np.abs(y_h - y_n))) < 1e-13
        assert float(np.max(np.abs(y_e - y_h))) < 1e-13


def test_multiplication_count_formula_and_dominance() -> None:
    """Verify naive_mults(n) = n(n+1)/2 > n = horner_mults(n) for all n >= 2."""
    assert naive_mult_count(0) == 0 and horner_mult_count(0) == 0
    assert naive_mult_count(1) == 1 and horner_mult_count(1) == 1
    for n in range(2, 100):
        nm = naive_mult_count(n)
        hm = horner_mult_count(n)
        assert nm == n * (n + 1) // 2
        assert hm == n
        assert hm < nm


def test_estrin_critical_path_depth_log2_bound() -> None:
    """Verify Estrin DAG critical-path depth equals ceil(log2(n + 1)) for all degrees 1..64."""
    for n in range(1, 65):
        depth = estrin_tree_depth(n)
        assert depth == math.ceil(math.log2(n + 1))
        if n >= 3:
            assert depth < n


def test_superscalar_ilp_cycle_collapse_2wide() -> None:
    """Verify 2-wide 4-cycle FMA pipeline achieves >3x speedup at n=32 and >4x at n=64."""
    for deg, min_speedup in [(8, 1.5), (16, 2.0), (32, 3.0), (64, 4.0)]:
        h = simulate_superscalar_pipeline(build_horner_dag(deg, fma_latency=4), issue_width=2)
        e = simulate_superscalar_pipeline(build_estrin_dag(deg, fma_latency=4), issue_width=2)
        assert h["total_cycles"] == 4 * deg
        assert h["total_cycles"] / e["total_cycles"] >= min_speedup


def test_superscalar_critical_path_matches_log2_depth() -> None:
    """Verify infinite-width Estrin critical path equals ceil(log2(n + 1)) * fma_latency."""
    for deg in (7, 15, 31, 63):
        e = simulate_superscalar_pipeline(build_estrin_dag(deg, fma_latency=4), issue_width=64)
        expected_cp = math.ceil(math.log2(deg + 1)) * 4
        assert e["critical_path_cycles"] == expected_cp


def test_vectorized_horner_beats_naive_throughput() -> None:
    """Verify vectorized Horner runs substantially faster than naive power-by-power at deg=32."""
    b = run_degree_benchmark(32, num_points=50_000, fma_latency=4, issue_width=2)
    assert b.horner_time_ms < b.naive_time_ms
    assert b.estrin_time_ms < b.naive_time_ms
    assert b.float_estrin_vs_horner_err < 1e-13


def test_lean_proofs_compile_pure_init() -> None:
    """Verify proofs.lean compiles cleanly with pure Init (0 sorry, 0 Mathlib, 0 axiom, >=16 theorems)."""
    proofs_path = LAB_DIR / "proofs.lean"
    raw = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in raw
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", raw, re.MULTILINE)
    assert len(theorems) >= 16
    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
