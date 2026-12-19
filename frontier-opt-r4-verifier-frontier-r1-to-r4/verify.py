#!/usr/bin/env python3
"""Deterministic verification runner for `frontier-opt-r4-verifier-frontier-r1-to-r4`.

Verifies:
  1. Own `proofs.lean` compiles with `/home/spark/.elan/bin/lean` (>=10 theorems, 0 sorry/Mathlib/axiom).
  2. Own docs (`README.md`, `graveyard.md`) exist and own directory has 0 stray ELF binaries.
  3. Live read-only audit of all 30 Phase 2 Frontier Round 1-3 labs passes 30/30 (Lean 4 compile,
     0 sorry/Mathlib/axiom, docs, 0 ELFs, live `verify.py`) and repo-wide integrity scan is 100% clean,
     writing `frontier_audit_summary.json`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    audit_lean_file_live,
    resolve_lean_binary,
    run_frontier_audit,
    scan_stray_elf_binaries,
)


def main() -> int:
    t0 = time.perf_counter()
    lean_bin = resolve_lean_binary()

    # 1. Verify own Lean 4 proofs
    own_lean = audit_lean_file_live(LAB_DIR / "proofs.lean", lean_bin=lean_bin)
    assert own_lean["compiled"], f"Own proofs.lean failed: {own_lean['stderr']}"
    assert own_lean["sorry_count"] == 0
    assert own_lean["mathlib_count"] == 0
    assert own_lean["axiom_count"] == 0
    assert own_lean["theorem_count"] >= 10, f"Expected >=10 theorems, found {own_lean['theorem_count']}"
    print(
        f"[PASS] Own Lean 4 proofs verified ({own_lean['theorem_count']} theorems, "
        f"0 sorry, 0 Mathlib, 0 axioms, {own_lean['compile_sec']:.2f}s)"
    )

    # 2. Verify own docs & zero-ELF hygiene
    assert (LAB_DIR / "README.md").is_file()
    assert (LAB_DIR / "graveyard.md").is_file()
    own_elfs = scan_stray_elf_binaries(LAB_DIR)
    assert len(own_elfs) == 0, f"Stray ELFs in own dir: {own_elfs}"
    print("[PASS] Own docs & zero-ELF hygiene verified")

    # 3. Live read-only audit across all 30 Frontier R1-R3 labs + repo-wide scan
    report = run_frontier_audit(
        repo_root=REPO_ROOT,
        write_json=True,
        run_verify_scripts=True,
    )
    ft = report["frontier_totals"]
    rs = report["round_summaries"]
    rw = report["repo_wide_summary"]

    assert report["all_passed"] is True, "Frontier R1-R3 or repo-wide audit failed"
    assert ft["labs_total"] == 30 and ft["labs_passed"] == 30
    assert ft["lean_passed"] == 30 and ft["verify_passed"] == 30
    assert ft["readme_present"] == 30 and ft["graveyard_present"] == 30
    assert ft["lean_sorry_total"] == 0
    assert ft["lean_mathlib_total"] == 0
    assert ft["lean_axiom_total"] == 0
    assert ft["stray_elf_total"] == 0
    assert ft["lean_theorems_total"] == sum(v["lean_theorems_total"] for v in rs.values())

    assert rw["all_repo_clean"] is True
    assert rw["repo_sorry_total"] == 0
    assert rw["repo_mathlib_total"] == 0
    assert rw["repo_axiom_total"] == 0
    assert rw["repo_stray_elf_total"] == 0
    assert rw["repo_labs_clean"] == rw["repo_labs_with_lean"]

    print(
        f"[PASS] Frontier R1-R3 live audit: {ft['labs_passed']}/{ft['labs_total']} PASS | "
        f"{ft['lean_theorems_total']} Lean 4 theorems "
        f"({rs['round_1']['lean_theorems_total']}+{rs['round_2']['lean_theorems_total']}+"
        f"{rs['round_3']['lean_theorems_total']}) | 0 sorry, 0 Mathlib, 0 axioms, 0 ELFs"
    )
    print(
        f"[PASS] Repo-wide integrity: {rw['repo_labs_clean']}/{rw['repo_labs_with_lean']} labs clean | "
        f"{rw['repo_lean_theorems_total']} Lean 4 theorems | 0 sorry, 0 Mathlib, 0 axioms, 0 ELFs"
    )
    print(f"\nALL CHECKS PASSED in {time.perf_counter() - t0:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
