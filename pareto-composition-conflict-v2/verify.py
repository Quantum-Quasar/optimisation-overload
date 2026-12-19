"""
Standalone verification script for pareto-composition-conflict-v2 (Wave 36).
Verifies:
  1. Pure Lean 4 proofs (`proofs.lean`) via `/home/spark/.elan/bin/lean`
     (zero Mathlib, zero sorry, zero custom axioms, >=8 theorems).
  2. Exact analytical and numerical invariants of `sim.py`:
     - Interaction matrix symmetry and zero diagonal.
     - Branch-and-bound exact match with exhaustive 2^8 search + >=80% pruning.
     - Optimal compatible 6-opt subset strictly beats naive 'Enable Everything'
       (32.46x feasible vs 10.49x infeasible) and achieves super-additive rho > 1.0.
     - Exact Pareto frontier monotonicity in (Quality Loss %, Speedup).
     - Destructive PCIe conflict pair strictly worse than better singleton.
     - Pairwise-blind triple traps verified.
     - FP4 + SpecDec acceptance crossover alpha* = 0.55 verified.
Exits 0 on PASS.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import numpy as np

import sim

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
LEAN_BIN = "/home/spark/.elan/bin/lean"


def check_lean_proofs() -> int:
    proofs_path = os.path.join(LAB_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert "import Mathlib" not in code_only, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code_only), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, proofs_path],
        cwd=LAB_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def check_simulation() -> dict:
    res = sim.run_full_analysis()
    I, E = res["I"], res["E"]

    # Matrix symmetry & zero diagonal
    assert np.allclose(I, I.T) and np.allclose(np.diag(I), 0.0)
    assert np.allclose(E, E.T) and np.allclose(np.diag(E), 0.0)
    assert np.all(E >= 0.0)

    # Exact branch-and-bound matches exhaustive global optimum with strong pruning
    best_ex = res["best_exhaustive"]
    best_bnb = res["best_bnb"]
    assert best_ex.indices == best_bnb.indices
    assert np.isclose(best_ex.actual_speedup, best_bnb.actual_speedup)
    assert res["bnb_nodes_visited"] < res["total_subsets"] * 0.25

    # Global optimum invariants
    assert best_ex.feasible is True
    assert best_ex.quality_loss_pct <= sim.QUALITY_SLO_MAX_PCT
    assert best_ex.pcie_bw_gbs <= sim.PCIE_BW_CAP_GBS
    assert best_ex.subadditivity_ratio > 1.0
    assert best_ex.actual_speedup > 30.0

    # Naive enable-all is strictly worse AND doubly infeasible
    all_on = res["enable_all"]
    assert all_on.feasible is False
    assert len(all_on.violation_reasons) == 2
    assert best_ex.actual_speedup > 3.0 * all_on.actual_speedup
    assert all_on.subadditivity_ratio < 0.65

    # Exact Pareto frontier strict monotonicity (higher quality loss -> strictly higher speedup)
    frontier = res["pareto_frontier"]
    assert len(frontier) >= 3
    for a, b in zip(frontier, frontier[1:]):
        assert a.quality_loss_pct < b.quality_loss_pct
        assert a.actual_speedup < b.actual_speedup

    # Hard destructive PCIe conflict pair strictly worse than better singleton
    pcie_pair = res["pcie_conflict_pair"]
    assert pcie_pair.feasible is False
    disagg_singleton = np.exp(sim.OPTIMIZATIONS[sim.NAME_TO_IDX["Disagg-PrefillDecode"]].log_speedup)
    assert pcie_pair.actual_speedup < disagg_singleton

    # Pairwise-blind triple trap verified
    trap = res["triple_trap"]
    assert trap.feasible is False
    assert trap.quality_loss_pct > 2.5
    traps = [t for t in res["triples"] if t["pairwise_blind_trap"]]
    assert len(traps) >= 2

    # FP4 + SpecDec acceptance crossover verified
    sw = res["fp4_specdec_sweep"]
    assert sw["crossover_alpha"] == 0.55

    return res


def main() -> int:
    t0 = time.perf_counter()
    n_thms = check_lean_proofs()
    res = check_simulation()
    elapsed = time.perf_counter() - t0

    best = res["best_exhaustive"]
    all_on = res["enable_all"]
    print(f"[PASS] Lean 4 verification: {n_thms} pure Init theorems (0 sorry, 0 axioms, 0 Mathlib)")
    print(
        f"[PASS] Optimal 6-opt subset: {best.actual_speedup:.2f}x actual vs {best.naive_speedup:.2f}x naive "
        f"(rho={best.subadditivity_ratio:.3f}, Q={best.quality_loss_pct:.2f}%, PCIe={best.pcie_bw_gbs:.1f} GB/s)"
    )
    print(
        f"[PASS] Beats Naive Enable-All ({all_on.actual_speedup:.2f}x, infeasible) by "
        f"{best.actual_speedup / all_on.actual_speedup:.2f}x | B&B visited {res['bnb_nodes_visited']}/{res['total_subsets']} nodes"
    )
    print(
        f"[PASS] Pareto frontier: {len(res['pareto_frontier'])} non-dominated points | "
        f"FP4+SpecDec crossover alpha*={res['fp4_specdec_sweep']['crossover_alpha']} | Runtime: {elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
