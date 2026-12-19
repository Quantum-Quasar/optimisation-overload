#!/usr/bin/env python3
"""Deterministic verification entrypoint for `verifier-wave-25-to-28` (Wave 29).

Checks:
1. Compiles and statically audits `verifier-wave-25-to-28/proofs.lean` via `/home/spark/.elan/bin/lean`
   (>= 8 theorems, 0 sorry, 0 import Mathlib, 0 custom axioms).
2. Verifies own required files (`README.md`, `graveyard.md`, `audit.py`, `test_verifier_w25_28.py`)
   and zero stray ELF binaries.
3. Runs `audit.py` live across all 20 Wave 25-28 labs (Lean 4 compilation, comment-stripped hygiene,
   README + graveyard presence, zero ELF binaries, live `verify.py` on all 19 non-meta labs, and
   `audit_report.json` validation on `verifier-wave-20-to-24`) and writes `audit_report.json`.
4. Confirms 20/20 PASS, 217 Lean 4 theorems, 0 sorry/Mathlib/axioms/ELFs within `< 45s` budget.

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from audit import (
    ALL_W25_28_LABS,
    audit_lean_file,
    resolve_lean_binary,
    run_wave_25_28_audit,
    scan_stray_elf_binaries,
)


def main() -> None:
    t0 = time.perf_counter()
    lean_bin = resolve_lean_binary()

    # 1. Verify own Lean 4 proofs
    own_lean = audit_lean_file(LAB_DIR / "proofs.lean", lean_bin=lean_bin)
    assert own_lean["compiled"], f"Own proofs.lean failed: {own_lean['stderr']}"
    assert own_lean["sorry_count"] == 0, "Own proofs.lean contains sorry"
    assert own_lean["mathlib_count"] == 0, "Own proofs.lean imports Mathlib"
    assert own_lean["axiom_count"] == 0, "Own proofs.lean declares custom axioms"
    assert own_lean["theorem_count"] >= 8, f"Expected >= 8 theorems, got {own_lean['theorem_count']}"
    print(
        f"[PASS] Own Lean 4 proofs verified ({own_lean['theorem_count']} theorems, "
        f"0 sorry, 0 Mathlib, 0 axioms, {own_lean['compile_sec']:.2f}s)"
    )

    # 2. Verify own docs & zero stray ELFs
    for req in ("README.md", "graveyard.md", "audit.py", "test_verifier_w25_28.py"):
        assert (LAB_DIR / req).is_file(), f"Missing {req}"
    own_elfs = scan_stray_elf_binaries(LAB_DIR)
    assert len(own_elfs) == 0, f"Stray ELFs in verifier-wave-25-to-28: {own_elfs}"
    print("[PASS] Own docs & zero-ELF hygiene verified")

    # 3. Run full live audit of all 20 Wave 25-28 labs
    report = run_wave_25_28_audit(repo_root=LAB_DIR.parent, write_json=True, run_verify_scripts=True)
    gt = report["grand_totals"]
    ws = report["wave_summaries"]

    assert report["all_passed"], "Not all 20 Wave 25-28 labs passed audit"
    assert gt["labs_total"] == len(ALL_W25_28_LABS) == 20
    assert gt["labs_passed"] == 20
    assert gt["lean_passed"] == 20
    assert gt["verify_passed"] == 20
    assert gt["readme_present"] == 20
    assert gt["graveyard_present"] == 20
    assert gt["lean_sorry_total"] == 0
    assert gt["lean_mathlib_total"] == 0
    assert gt["lean_axiom_total"] == 0
    assert gt["stray_elf_total"] == 0

    assert ws["wave_25"]["lean_theorems_total"] == 53
    assert ws["wave_26"]["lean_theorems_total"] == 54
    assert ws["wave_27"]["lean_theorems_total"] == 56
    assert ws["wave_28"]["lean_theorems_total"] == 54
    assert gt["lean_theorems_total"] == 217

    disk = json.loads((LAB_DIR / "audit_report.json").read_text(encoding="utf-8"))
    assert disk["grand_totals"] == gt

    print(
        f"[PASS] Wave 25-28 live audit: 20/20 PASS | 217 Lean 4 theorems (53+54+56+54) | "
        f"0 sorry, 0 Mathlib, 0 axioms, 0 ELFs ({report['elapsed_sec']:.2f}s)"
    )

    elapsed = time.perf_counter() - t0
    assert elapsed < 45.0, f"verify.py exceeded 45s budget: {elapsed:.2f}s"
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s (< 45s budget).")


if __name__ == "__main__":
    main()
