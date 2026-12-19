"""Pytest suite for Medusa Optimal Speculative Tree Topology Selection
(`frontier-opt-r6-oss-medusa-optimal-tree-dp`).
"""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    brute_force_optimal_tree,
    expected_accepted_extra,
    is_prefix_closed,
    make_medusa_head_probs,
    medusa_greedy_tree,
    monte_carlo_expected_accepted,
    naive_balanced_tree,
    naive_flat_width_tree,
    naive_linear_chain,
    path_probability,
    run_bruteforce_optimality_audit,
    run_budget_sweep,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def test_prefix_closed_and_monotonic_insertion_order() -> None:
    """Medusa Greedy produces a valid prefix-closed tree in non-increasing path-probability order."""
    probs = make_medusa_head_probs()
    tree = medusa_greedy_tree(probs, 63)
    assert len(tree) == 63
    assert is_prefix_closed(tree)
    weights = [path_probability(probs, v) for v in tree]
    for i in range(len(weights) - 1):
        assert weights[i] >= weights[i + 1] - 1e-15
    # Every child has path probability <= its parent
    for v in tree:
        if len(v) > 1:
            assert path_probability(probs, v) <= path_probability(probs, v[:-1]) + 1e-15


@pytest.mark.parametrize("k_nodes", [4, 6, 8])
def test_100pct_bruteforce_global_optimality(k_nodes: int) -> None:
    """Medusa Greedy matches exhaustive brute-force optimal rooted tree on 100% of random trials."""
    audit = run_bruteforce_optimality_audit(trials=8, k_values=(k_nodes,), seed=100 + k_nodes)
    matches, max_diff, avg_trees = audit[k_nodes]
    assert avg_trees > 0
    assert matches == 8
    assert max_diff < 1e-12


def test_non_monotonic_head_rank_permutation_still_optimal() -> None:
    """Even if head probabilities are unsorted across ranks, Greedy still matches brute force."""
    rng = np.random.default_rng(999)
    probs = rng.uniform(0.05, 0.45, size=(3, 3))
    probs = probs / (np.sum(probs, axis=1, keepdims=True) * 1.15)

    t_g = medusa_greedy_tree(probs, 7)
    assert is_prefix_closed(t_g)
    e_g = expected_accepted_extra(probs, t_g)
    _, e_bf, _ = brute_force_optimal_tree(probs, 7)
    assert abs(e_g - e_bf) < 1e-12


def test_medusa_greedy_dominates_all_naive_topologies() -> None:
    """Medusa Greedy achieves >20% gain over Bal(b=3) at K=63 and >30% at K=128."""
    rows = run_budget_sweep(budgets=(16, 32, 63, 128))
    for r in rows:
        assert r.greedy_extra > r.balanced_b2_extra
        assert r.greedy_extra > r.balanced_b3_extra
        assert r.greedy_extra > r.balanced_b4_extra
        assert r.greedy_extra > r.linear_extra
        assert r.greedy_extra > r.flat_extra

    r63 = rows[2]
    r128 = rows[3]
    assert r63.gain_vs_b3_pct > 20.0
    assert r128.gain_vs_b3_pct > 30.0
    assert r128.gain_vs_b4_pct > 18.0


def test_monte_carlo_matches_analytical_expectation() -> None:
    """Analytical `1 + sum_{v in T} P(v)` agrees with 30k-trial Monte Carlo simulation."""
    probs = make_medusa_head_probs()
    for tree in (
        medusa_greedy_tree(probs, 32),
        naive_balanced_tree(probs, 32, branch_factor=3),
        naive_linear_chain(probs, 32),
        naive_flat_width_tree(probs, 32),
    ):
        assert is_prefix_closed(tree)
        analytic = 1.0 + expected_accepted_extra(probs, tree)
        mc = monte_carlo_expected_accepted(probs, tree, num_trials=30_000, seed=7)
        assert abs(analytic - mc) < 0.025


def test_budget_monotonicity_and_marginal_diminishing_returns() -> None:
    """Expected accepted tokens strictly increase with K with diminishing marginal gain."""
    probs = make_medusa_head_probs()
    t16 = medusa_greedy_tree(probs, 16)
    t32 = medusa_greedy_tree(probs, 32)
    t64 = medusa_greedy_tree(probs, 64)
    # Nested property: T_16 is a prefix of T_32, which is a prefix of T_64
    assert t32[:16] == t16
    assert t64[:32] == t32
    e16 = expected_accepted_extra(probs, t16)
    e32 = expected_accepted_extra(probs, t32)
    e64 = expected_accepted_extra(probs, t64)
    assert e16 < e32 < e64
    # Diminishing marginal return per added node
    assert (e32 - e16) / 16.0 > (e64 - e32) / 32.0


def test_lean_proofs_pure_init_and_compile() -> None:
    """`proofs.lean` compiles cleanly with pure Init (>=10 theorems, 0 Mathlib/sorry/axiom)."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in text
    assert not re.search(r"\bsorry\b", text)
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", text, re.MULTILINE)
    assert len(theorems) >= 10

    proc = subprocess.run([str(LEAN_BIN), str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed: {proc.stderr}"
