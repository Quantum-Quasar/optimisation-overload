"""Pytest suite for Kuhn-Munkres (Hungarian) O(N^3) Optimal Bipartite Assignment."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from sim import (
    assign_bruteforce,
    assign_greedy,
    generate_moe_placement_cost,
    hungarian_assign,
    hungarian_naive_n4,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_primal_dual_certificate_exact_integers() -> None:
    """Verify zero duality gap, dual feasibility, and complementary slackness on integer costs."""
    rng = np.random.default_rng(101)
    C = rng.integers(0, 1000, size=(32, 32)).astype(np.float64)
    res = hungarian_assign(C)
    assert res.duality_gap == 0.0
    assert res.max_feas_violation == 0.0
    assert res.max_slack_violation == 0.0
    assert len(set(res.col_ind.tolist())) == 32


def test_bruteforce_and_scipy_exact_agreement() -> None:
    """Verify exact agreement with O(N!) brute-force and SciPy on N=7 and N=8."""
    rng = np.random.default_rng(202)
    for n in (7, 8):
        C = np.round(rng.uniform(0.0, 100.0, size=(n, n)), 2)
        _, _, bf_cost = assign_bruteforce(C)
        res = hungarian_assign(C)
        sr, sc = linear_sum_assignment(C)
        sp_cost = float(np.sum(C[sr, sc]))
        assert abs(res.cost - bf_cost) < 1e-9
        assert abs(res.cost - sp_cost) < 1e-9
        assert res.duality_gap < 1e-9
        assert res.max_feas_violation < 1e-9


def test_rectangular_matrices_tall_and_wide() -> None:
    """Verify rectangular M != N matrices (both M < N and M > N) match SciPy with valid duals."""
    rng = np.random.default_rng(303)
    for shape in [(12, 20), (20, 12), (7, 15), (15, 7)]:
        C = rng.integers(1, 200, size=shape).astype(np.float64)
        res = hungarian_assign(C)
        sr, sc = linear_sum_assignment(C)
        assert abs(res.cost - float(np.sum(C[sr, sc]))) < 1e-9
        assert len(res.row_ind) == min(shape)
        assert len(set(res.row_ind.tolist())) == min(shape)
        assert len(set(res.col_ind.tolist())) == min(shape)
        assert res.duality_gap < 1e-9
        assert res.max_feas_violation < 1e-9
        assert res.max_slack_violation < 1e-9


def test_negative_and_mixed_sign_costs() -> None:
    """Verify native handling of negative and mixed-sign cost matrices without shifting."""
    rng = np.random.default_rng(404)
    C = rng.integers(-500, 500, size=(25, 25)).astype(np.float64)
    res = hungarian_assign(C)
    sr, sc = linear_sum_assignment(C)
    assert abs(res.cost - float(np.sum(C[sr, sc]))) < 1e-9
    assert res.duality_gap == 0.0
    assert res.max_feas_violation == 0.0


def test_maximization_mode_and_dual_certificate() -> None:
    """Verify maximize=True matches SciPy maximization and satisfies upper-bound dual certificate."""
    rng = np.random.default_rng(505)
    C = rng.integers(-100, 300, size=(18, 24)).astype(np.float64)
    res = hungarian_assign(C, maximize=True)
    sr, sc = linear_sum_assignment(C, maximize=True)
    assert abs(res.cost - float(np.sum(C[sr, sc]))) < 1e-9
    assert res.duality_gap == 0.0
    assert res.max_feas_violation == 0.0
    assert res.max_slack_violation == 0.0


def test_tie_breaking_all_equal_and_degenerate() -> None:
    """Verify constant and rank-1 degenerate cost matrices return valid bijections with zero gap."""
    C_const = np.full((16, 16), 7.0, dtype=np.float64)
    res_c = hungarian_assign(C_const)
    assert res_c.cost == 16 * 7.0
    assert res_c.duality_gap == 0.0
    assert len(set(res_c.col_ind.tolist())) == 16

    a = np.arange(1, 17, dtype=np.float64)
    b = np.arange(1, 17, dtype=np.float64)
    C_add = a[:, None] + b[None, :]  # Every permutation has identical cost sum(a) + sum(b)
    res_a = hungarian_assign(C_add)
    assert res_a.cost == float(np.sum(a) + np.sum(b))
    assert res_a.duality_gap == 0.0
    assert len(set(res_a.col_ind.tolist())) == 16


def test_moe_placement_improves_over_greedy() -> None:
    """Verify MoE Expert-to-GPU placement strictly improves over greedy and matches SciPy."""
    for n in (8, 32, 128):
        C = generate_moe_placement_cost(n, seed=42)
        _, _, g_cost = assign_greedy(C)
        h_res = hungarian_assign(C)
        sr, sc = linear_sum_assignment(C)
        assert abs(h_res.cost - float(np.sum(C[sr, sc]))) < 1e-9
        assert h_res.cost < g_cost
        assert h_res.duality_gap < 1e-8
        assert h_res.max_feas_violation < 1e-9


def test_adversarial_greedy_trap_and_n4_parity() -> None:
    """Verify adversarial greedy local minimum and parity between O(N^3) and naive O(N^4)."""
    C_trap = np.array([[1.0, 2.0], [2.0, 10000.0]], dtype=np.float64)
    _, _, g_cost = assign_greedy(C_trap)
    h_res = hungarian_assign(C_trap)
    assert g_cost == 10001.0
    assert h_res.cost == 4.0

    C32 = generate_moe_placement_cost(32, seed=7)
    h32 = hungarian_assign(C32)
    _, _, c_n4 = hungarian_naive_n4(C32)
    assert abs(c_n4 - h32.cost) < 1e-9


def test_lean4_proofs_pure_core_and_compile() -> None:
    """Verify proofs.lean uses pure Lean 4 Init only (>=12 theorems, 0 sorry/axiom/Mathlib) and compiles."""
    proofs_path = LAB_DIR / "proofs.lean"
    clean = _strip_lean_comments(proofs_path.read_text(encoding="utf-8"))
    theorems = re.findall(r"\btheorem\s+[A-Za-z0-9_']+", clean)
    assert len(theorems) >= 12
    assert not re.search(r"\bsorry\b", clean)
    assert not re.search(r"\baxiom\b", clean)
    assert not re.search(r"\bMathlib\b", clean)

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr.strip() == ""
