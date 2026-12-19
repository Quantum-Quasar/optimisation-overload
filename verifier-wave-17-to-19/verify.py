#!/usr/bin/env python3
"""Deterministic verification entrypoint for `verifier-wave-17-to-19` (Wave 20).

Checks:
1. Compiles and statically audits `verifier-wave-17-to-19/proofs.lean` via `$HOME/.elan/bin/lean`
   (0 sorry, 0 import Mathlib, 0 custom axioms, >= 6 theorems, comment-stripped).
2. Runs `audit_w17_19.py` across all 15 Wave 17-19 labs (canonical v1 `claim.json`, required files,
   `SCHEMA.md` ledger validation, zero stray ELF binaries after filename stripping, parallel Lean 4
   compilation of all 15 `proofs.lean` files).
3. Verifies exact deterministic rollups written to `wave_17_19_audit.json` (15/15 PASS, 95 claims =
   36 PROMISING + 4 MIXED + 55 NOT_PROMISING, 138 Lean 4 theorems, 57 graveyard entries, 0 ELFs).
4. Enforces `< 20s` total CPU wall-clock budget.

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

from audit_w17_19 import (
    ALL_W17_19_LABS,
    audit_lean_file,
    resolve_lean_binary,
    run_wave_17_19_audit,
    scan_stray_elf_binaries,
    validate_claim_json,
    validate_ledger,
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
    assert own_lean["theorem_count"] >= 6, f"Expected >= 6 theorems, got {own_lean['theorem_count']}"
    print(
        f"[PASS] Own Lean 4 proofs verified ({own_lean['theorem_count']} theorems, "
        f"0 sorry, 0 Mathlib, 0 axioms, {own_lean['compile_sec']:.2f}s)"
    )

    # 2. Verify own claim.json, ledger, and zero stray ELFs
    own_claim = validate_claim_json(LAB_DIR / "claim.json", expected_lab="verifier-wave-17-to-19")
    assert own_claim["valid"], f"Own claim.json invalid: {own_claim['errors']}"
    own_ledger = validate_ledger(LAB_DIR.parent / "knowledge" / "ledgers" / "verifier-wave-17-to-19.md")
    assert own_ledger["valid"], f"Own ledger invalid: {own_ledger['errors']}"
    own_elfs = scan_stray_elf_binaries(LAB_DIR)
    assert len(own_elfs) == 0, f"Stray ELF binaries in verifier-wave-17-to-19: {own_elfs}"
    print(
        f"[PASS] Own contract & hygiene verified ({own_claim['claims_total']} claims, "
        f"{own_ledger['graveyard_count']} graveyard entries, 0 ELFs)"
    )

    # 3. Run full deterministic audit of all 15 Wave 17-19 labs
    report = run_wave_17_19_audit(repo_root=LAB_DIR.parent, write_json=True)
    gt = report["grand_totals"]
    ws = report["wave_summaries"]

    assert report["all_passed"], "Not all Wave 17-19 labs passed audit"
    assert gt["labs_total"] == len(ALL_W17_19_LABS) == 15
    assert gt["labs_passed"] == 15
    assert gt["stray_elf_total"] == 0
    assert gt["lean_sorry_total"] == 0
    assert gt["lean_mathlib_total"] == 0
    assert gt["lean_axiom_total"] == 0

    # Verify exact rollups match wave_17_19_audit.json and Lean 4 certificate
    assert ws["wave_17"]["lean_theorems_total"] == 43
    assert ws["wave_18"]["lean_theorems_total"] == 53
    assert ws["wave_19"]["lean_theorems_total"] == 42
    assert gt["lean_theorems_total"] == 138
    assert gt["claims_total"] == 95
    assert gt["PROMISING"] == 36 and gt["MIXED"] == 4 and gt["NOT_PROMISING"] == 55
    assert gt["graveyard_total"] == 57

    # Verify JSON artifact on disk parses identically
    audit_json_path = LAB_DIR / "wave_17_19_audit.json"
    assert audit_json_path.is_file()
    disk_data = json.loads(audit_json_path.read_text(encoding="utf-8"))
    assert disk_data["grand_totals"] == gt

    print(
        f"[PASS] Wave 17-19 audit: 15/15 PASS | {gt['claims_total']} claims "
        f"(P={gt['PROMISING']}, M={gt['MIXED']}, NP={gt['NOT_PROMISING']}) | "
        f"{gt['lean_theorems_total']} Lean 4 theorems (43+53+42) | "
        f"{gt['graveyard_total']} graveyard entries | 0 ELFs ({report['elapsed_sec']:.2f}s)"
    )

    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0, f"verify.py exceeded 20s CPU budget: {elapsed:.2f}s"
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s (< 20s budget).")


if __name__ == "__main__":
    main()
