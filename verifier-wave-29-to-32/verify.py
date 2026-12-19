#!/usr/bin/env python3
"""Deterministic verification runner for `verifier-wave-29-to-32` (Wave 33).

Verifies:
  1. Own `proofs.lean` compiles with `/home/spark/.elan/bin/lean` (0 sorry, 0 Mathlib, 0 axioms, >=8 theorems).
  2. Own docs (`README.md`, `graveyard.md`) exist and own directory has 0 stray ELF binaries.
  3. Live read-only audit of all 20 Wave 29-32 labs passes 20/20 (Lean 4 compile + static checks +
     zero-ELF + docs + live `verify.py` on 19 non-meta labs + `audit_report.json` on `verifier-wave-25-to-28`),
     and writes `audit_report.json`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from audit import (  # noqa: E402
    audit_lean_file,
    resolve_lean_binary,
    run_wave_29_32_audit,
    scan_stray_elf_binaries,
)


def main() -> int:
    t0 = time.perf_counter()
    lean_bin = resolve_lean_binary()

    # 1. Verify own Lean 4 proofs
    own_lean = audit_lean_file(LAB_DIR / "proofs.lean", lean_bin=lean_bin)
    assert own_lean["compiled"], f"Own proofs.lean failed to compile: {own_lean['stderr']}"
    assert own_lean["sorry_count"] == 0, f"Own proofs.lean has sorry: {own_lean['sorry_count']}"
    assert own_lean["mathlib_count"] == 0, f"Own proofs.lean imports Mathlib: {own_lean['mathlib_count']}"
    assert own_lean["axiom_count"] == 0, f"Own proofs.lean has custom axioms: {own_lean['axiom_count']}"
    assert own_lean["theorem_count"] >= 8, (
        f"Expected >=8 theorems in own proofs.lean, found {own_lean['theorem_count']}"
    )
    print(
        f"[PASS] Own Lean 4 proofs verified ({own_lean['theorem_count']} theorems, "
        f"0 sorry, 0 Mathlib, 0 axioms, {own_lean['compile_sec']:.2f}s)"
    )

    # 2. Verify own docs & zero-ELF hygiene
    assert (LAB_DIR / "README.md").is_file(), "Missing own README.md"
    assert (LAB_DIR / "graveyard.md").is_file(), "Missing own graveyard.md"
    own_elfs = scan_stray_elf_binaries(LAB_DIR)
    assert len(own_elfs) == 0, f"Found stray ELF binaries in verifier-wave-29-to-32: {own_elfs}"
    print("[PASS] Own docs & zero-ELF hygiene verified")

    # 3. Live read-only audit of all 20 Wave 29-32 labs
    report = run_wave_29_32_audit(
        repo_root=REPO_ROOT,
        write_json=True,
        run_verify_scripts=True,
    )
    gt = report["grand_totals"]
    ws = report["wave_summaries"]

    assert report["all_passed"] is True, "One or more Wave 29-32 labs failed live audit"
    assert gt["labs_total"] == 20, f"Expected 20 labs, got {gt['labs_total']}"
    assert gt["labs_passed"] == 20, f"Expected 20 passed labs, got {gt['labs_passed']}"
    assert gt["lean_passed"] == 20, f"Expected 20 Lean passes, got {gt['lean_passed']}"
    assert gt["verify_passed"] == 20, f"Expected 20 verify passes, got {gt['verify_passed']}"
    assert gt["readme_present"] == 20, f"Expected 20 READMEs, got {gt['readme_present']}"
    assert gt["graveyard_present"] == 20, f"Expected 20 graveyards, got {gt['graveyard_present']}"
    assert gt["lean_sorry_total"] == 0, f"Non-zero sorry count: {gt['lean_sorry_total']}"
    assert gt["lean_mathlib_total"] == 0, f"Non-zero Mathlib count: {gt['lean_mathlib_total']}"
    assert gt["lean_axiom_total"] == 0, f"Non-zero axiom count: {gt['lean_axiom_total']}"
    assert gt["stray_elf_total"] == 0, f"Non-zero stray ELF count: {gt['stray_elf_total']}"

    wave_sum = sum(w["lean_theorems_total"] for w in ws.values())
    assert wave_sum == gt["lean_theorems_total"], (
        f"Theorem conservation mismatch: sum(waves)={wave_sum} != grand={gt['lean_theorems_total']}"
    )

    dt = time.perf_counter() - t0
    print(
        f"[PASS] Wave 29-32 live audit: {gt['labs_passed']}/{gt['labs_total']} PASS | "
        f"{gt['lean_theorems_total']} Lean 4 theorems "
        f"({ws['wave_29']['lean_theorems_total']}+{ws['wave_30']['lean_theorems_total']}+"
        f"{ws['wave_31']['lean_theorems_total']}+{ws['wave_32']['lean_theorems_total']}) | "
        f"0 sorry, 0 Mathlib, 0 axioms, 0 ELFs ({report['elapsed_sec']:.2f}s)"
    )
    print(f"\nALL CHECKS PASSED in {dt:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
