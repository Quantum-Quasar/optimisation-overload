"""
Pytest suite for pareto-composition-conflict-v2 (Wave 36).
"""

from __future__ import annotations

import os
import subprocess
import numpy as np

import sim


def test_interaction_matrix_algebraic_properties():
    """Interaction and quality-coupling matrices are symmetric with zero diagonal."""
    I, E, T3, E3 = sim.build_interaction_matrices()
    assert I.shape == (sim.NUM_OPTS, sim.NUM_OPTS)
    assert np.allclose(I, I.T)
    assert np.allclose(np.diag(I), 0.0)
    assert np.allclose(E, E.T)
    assert np.allclose(np.diag(E), 0.0)
    assert np.all(E >= 0.0)
    assert len(T3) >= 2 and len(E3) >= 2


def test_super_additive_and_destructive_pairwise_regimes():
    """Verify concrete super-additive synergy and hard negative-synergy destructive conflict."""
    res = sim.run_full_analysis()
    by_pair = {frozenset(r["pair"]): r for r in res["pairs"]}

    # Super-additive: AsymKIVI-INT2 + Disagg-PrefillDecode (rho = 1.250)
    syn = by_pair[frozenset(("AsymKIVI-INT2", "Disagg-PrefillDecode"))]
    assert syn["regime"] == "SUPER_ADDITIVE"
    assert syn["rho"] > 1.20
    assert syn["actual_speedup"] > syn["naive_speedup"]

    # Hard destructive conflict: Disagg-PrefillDecode + MoE-PCIe-Offload
    con = by_pair[frozenset(("Disagg-PrefillDecode", "MoE-PCIe-Offload"))]
    assert con["regime"] == "INFEASIBLE_CONFLICT"
    assert con["strictly_worse_than_singleton"] is True
    assert con["pcie_bw_gbs"] > sim.PCIE_BW_CAP_GBS
    assert con["rho"] < 0.30


def test_branch_and_bound_exact_match_and_pruning():
    """Exact branch-and-bound matches 2^N exhaustive optimum while pruning >80% of search tree."""
    res = sim.run_full_analysis()
    assert res["best_bnb"].indices == res["best_exhaustive"].indices
    assert np.isclose(res["best_bnb"].actual_speedup, res["best_exhaustive"].actual_speedup)
    assert res["bnb_nodes_visited"] <= 40  # < 16% of 256 subsets


def test_optimal_subset_beats_enable_all():
    """Conflict-aware 6-opt subset delivers >3x higher speedup than naive 'Enable Everything'."""
    res = sim.run_full_analysis()
    best = res["best_exhaustive"]
    all_on = res["enable_all"]
    assert best.feasible is True
    assert all_on.feasible is False
    assert best.actual_speedup > 3.0 * all_on.actual_speedup
    assert best.subadditivity_ratio > 1.0
    assert all_on.subadditivity_ratio < 0.60


def test_pareto_frontier_non_dominated_and_monotone():
    """Exact Pareto frontier is strictly non-dominated and monotone in (Quality, Speedup)."""
    res = sim.run_full_analysis()
    frontier = res["pareto_frontier"]
    assert len(frontier) == 3
    assert frontier[0].quality_loss_pct == 0.0
    for a, b in zip(frontier, frontier[1:]):
        assert a.quality_loss_pct < b.quality_loss_pct
        assert a.actual_speedup < b.actual_speedup
        assert a.feasible and b.feasible


def test_pairwise_blind_triple_traps():
    """Identify triples where every pair is feasible yet the triple violates the quality SLO."""
    res = sim.run_full_analysis()
    traps = [t for t in res["triples"] if t["pairwise_blind_trap"]]
    trap_sets = {frozenset(t["triple"]) for t in traps}
    assert frozenset(("FP4-WeightQuant", "AsymKIVI-INT2", "SparseAttn-TopK")) in trap_sets
    assert np.isclose(res["triple_trap"].quality_loss_pct, 2.90)
    assert res["triple_trap"].feasible is False


def test_fp4_specdec_draft_alignment_crossover():
    """Below alpha* = 0.55, FP4 + SpecDec flips to negative synergy (worse than FP4 alone)."""
    sw = sim.fp4_specdec_draft_alignment_crossover()
    assert sw["crossover_alpha"] == 0.55
    for row in sw["sweep"]:
        if row["alpha"] < 0.55:
            assert row["beats_fp4_alone"] is False
        else:
            assert row["beats_fp4_alone"] is True


def test_lean_proofs_compile_cleanly():
    """Lean 4 proofs compile with zero errors using /home/spark/.elan/bin/lean."""
    lab_dir = os.path.dirname(os.path.abspath(__file__))
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", os.path.join(lab_dir, "proofs.lean")],
        cwd=lab_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed: {proc.stdout}\n{proc.stderr}"
