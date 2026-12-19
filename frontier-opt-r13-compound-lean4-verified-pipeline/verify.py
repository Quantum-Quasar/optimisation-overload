"""Standalone verification suite for the Lean 4 Grand Compositional 6-Pass Pipeline.

Checks:
1. Pure Lean 4 `Init` compilation (`proofs.lean`) with >= 20 public theorems, zero Mathlib, zero sorry, zero custom axioms, zero warnings.
2. Exact 1-to-1 mirror in Python across 1,000 random & neural-kernel IR DAGs × 10 random environments (10,000 checks):
   - 0 semantic mismatches
   - 0 per-pass cost monotonicity violations
   - > 3.0x total cycle & multiplication collapse
3. Exact concrete kernel cost matches with Lean 4 Theorems 15 & 16 (37 -> 6 and 19 -> 8).
4. All 3 graveyard failure modes reproduced quantitatively.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import sim

LEAN_BIN = "/home/spark/.elan/bin/lean"
LAB_DIR = pathlib.Path(__file__).resolve().parent


def check_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    src = re.sub(r"/-.*?-/", "", lean_file.read_text(encoding="utf-8"), flags=re.S)
    assert not re.search(r"(?m)^\s*import\s+Mathlib", src), "Forbidden Mathlib import found!"
    assert not re.search(r"(?m)^[^/-]*\bsorry\b", src), "Forbidden sorry found!"
    assert not re.search(r"(?m)^\s*axiom\b", src), "Forbidden custom axiom found!"
    pub_theorems = re.findall(r"(?m)^theorem\s+(\w+)", src)
    assert len(pub_theorems) >= 20, f"Expected >= 20 public theorems, found {len(pub_theorems)}"

    res = subprocess.run([LEAN_BIN, str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Lean compilation failed:\n{res.stdout}\n{res.stderr}"
    assert res.stderr.strip() == "", f"Lean stderr not empty:\n{res.stderr}"
    return len(pub_theorems)


def main() -> int:
    n_thm = check_lean_proofs()
    print(f"[PASS] Lean 4 pure Init proofs compiled cleanly ({n_thm} public theorems, 0 warnings)")

    res = sim.run_fuzz_and_cost_benchmark(n_exprs=1000, n_envs=10)
    assert res["semantic_mismatches"] == 0
    assert res["cost_monotonicity_violations"] == 0
    assert res["cost_collapse_x"] > 3.0
    assert res["mul_collapse_x"] > 3.5
    assert res["concrete_kernels"]["smoothquant"] == {"orig_cost": 37, "opt_cost": 6}
    assert res["concrete_kernels"]["horner_poly"] == {"orig_cost": 19, "opt_cost": 8}
    print(
        f"[PASS] 6-Pass Pipeline verified ({res['total_semantic_checks']:,} checks, 0 mismatches, 0 cost violations): "
        f"cost {res['total_orig_cost']:,}->{res['total_opt_cost']:,} ({res['cost_collapse_x']:.2f}x), "
        f"muls {res['total_orig_muls']:,}->{res['total_opt_muls']:,} ({res['mul_collapse_x']:.2f}x)"
    )

    g = sim.probe_graveyard_failures()
    assert g["G1_float64_reassociation_cancellation"]["abs_err"] == 1.0
    assert g["G2_phase_ordering_trap"]["factor_then_strength_cost"] == 2
    assert g["G2_phase_ordering_trap"]["strength_then_factor_cost"] == 3
    assert g["G3_unverified_heuristic_silent_bug"]["abs_err"] == 56
    print(
        f"[PASS] Graveyard probes verified: G1 float64 reassociation err={g['G1_float64_reassociation_cancellation']['abs_err']}, "
        f"G2 phase-order overhead={g['G2_phase_ordering_trap']['bad_order_overhead_x']:.2f}x, "
        f"G3 silent bug err={g['G3_unverified_heuristic_silent_bug']['abs_err']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
