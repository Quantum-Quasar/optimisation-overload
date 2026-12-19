#!/usr/bin/env python3
"""Deterministic verification entrypoint for `verifier-wave-15-to-16` (<20s CPU).

Verifies:
  1. All 10 Wave 15-16 labs via `audit_w15_16.py` (canonical v1 `claim.json`,
     required files, zero stray ELF binaries, Lean 4 compilation with 0 `sorry`,
     0 `import Mathlib`, 0 custom `axiom`s, ledger validity, and exact tallies).
  2. Own Lean 4 meta-proofs (`verifier-wave-15-to-16/proofs.lean`, >= 6 theorems,
     0 `sorry`, 0 `import Mathlib`, 0 custom `axiom`s).
  3. Own canonical v1 `claim.json`, `knowledge/ledgers/verifier-wave-15-to-16.md`,
     and zero stray ELF binaries inside `verifier-wave-15-to-16/`.
  4. Machine-readable `wave_15_16_audit.json` saved and internally consistent,
     including C19-C22 composition guardrails grounded in live Wave 15-16 labs.

Exits 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from audit_w15_16 import (  # noqa: E402
    ALL_W15_16_LABS,
    check_lean_file,
    resolve_lean_binary,
    run_wave_15_16_audit,
    scan_stray_elf_binaries,
    validate_claim_json,
    validate_ledger,
)


def main() -> int:
    t0 = time.perf_counter()
    failures = []

    # 1. Run full deterministic audit of all 10 Wave 15-16 labs
    audit_json_path = HERE / "wave_15_16_audit.json"
    report = run_wave_15_16_audit(repo_root=REPO_ROOT, output_json=audit_json_path)
    s = report["summary"]
    w15 = report["wave_breakdown"]["wave_15"]
    w16 = report["wave_breakdown"]["wave_16"]

    if not report["all_passed"] or s["labs_passed"] != 10 or s["labs_total"] != 10:
        failures.append(
            f"Wave 15-16 audit failed: {s['labs_passed']}/{s['labs_total']} labs passed."
        )
    if s["total_stray_elf_binaries"] != 0:
        failures.append(
            f"Stray ELF binaries found across Wave 15-16: {s['total_stray_elf_binaries']}"
        )
    if (
        s["total_lean_sorries"] != 0
        or s["total_lean_mathlib_imports"] != 0
        or s["total_lean_custom_axioms"] != 0
    ):
        failures.append(
            f"Lean 4 hygiene violation in Wave 15-16: "
            f"sorry={s['total_lean_sorries']}, "
            f"mathlib={s['total_lean_mathlib_imports']}, "
            f"axioms={s['total_lean_custom_axioms']}"
        )

    # Verify exact partition conservation and wave additivity
    v = s["claims_by_verdict"]
    if v["PROMISING"] + v["MIXED"] + v["NOT_PROMISING"] != s["total_claims"]:
        failures.append("Claim verdict partition conservation failed.")
    if w15["total_lean_theorems"] + w16["total_lean_theorems"] != s["total_lean_theorems"]:
        failures.append("Wave 15 + Wave 16 Lean theorem additivity failed.")
    if w15["total_claims"] + w16["total_claims"] != s["total_claims"]:
        failures.append("Wave 15 + Wave 16 claim additivity failed.")
    if w15["total_graveyard_entries"] + w16["total_graveyard_entries"] != s["total_graveyard_entries"]:
        failures.append("Wave 15 + Wave 16 graveyard additivity failed.")

    # Verify monotonic Wave 15-16 baseline floors (resilient to Loop-2 additions)
    if s["total_lean_theorems"] < 101:
        failures.append(f"Expected >= 101 Wave 15-16 Lean theorems, got {s['total_lean_theorems']}")
    if s["total_claims"] < 67:
        failures.append(f"Expected >= 67 Wave 15-16 claims, got {s['total_claims']}")
    if s["total_graveyard_entries"] < 40:
        failures.append(f"Expected >= 40 Wave 15-16 graveyard entries, got {s['total_graveyard_entries']}")

    # 2. Verify own Lean 4 proofs (`verifier-wave-15-to-16/proofs.lean`)
    lean_bin = resolve_lean_binary()
    own_lean = check_lean_file(HERE / "proofs.lean", lean_bin)
    if not own_lean["pass"]:
        failures.append(f"Own proofs.lean failed: {own_lean['stderr']}")
    if own_lean["theorem_count"] < 6:
        failures.append(
            f"Expected >= 6 theorems in own proofs.lean, got {own_lean['theorem_count']}"
        )

    # 3. Verify own claim.json, ledger, and zero stray ELF binaries
    own_claim = validate_claim_json(HERE / "claim.json", "verifier-wave-15-to-16")
    if not own_claim["valid"]:
        failures.append(f"Own claim.json invalid: {own_claim['errors']}")

    own_ledger = validate_ledger(REPO_ROOT / "knowledge" / "ledgers" / "verifier-wave-15-to-16.md")
    if not own_ledger["valid"]:
        failures.append(f"Own ledger invalid: {own_ledger['errors']}")

    own_elfs = scan_stray_elf_binaries(HERE)
    if own_elfs:
        failures.append(f"Stray ELF binaries in verifier-wave-15-to-16/: {own_elfs}")

    # 4. Verify wave_15_16_audit.json round-trips cleanly and lists C19-C22
    if not audit_json_path.is_file():
        failures.append("Missing wave_15_16_audit.json")
    else:
        saved = json.loads(audit_json_path.read_text(encoding="utf-8"))
        guardrail_ids = [g["id"] for g in saved.get("composition_guardrails", [])]
        if guardrail_ids != ["C19", "C20", "C21", "C22"]:
            failures.append(f"Expected guardrails C19-C22, got {guardrail_ids}")
        if len(saved.get("labs", [])) != len(ALL_W15_16_LABS):
            failures.append("Saved audit JSON lab count mismatch.")

    elapsed = time.perf_counter() - t0
    if elapsed >= 20.0:
        failures.append(f"Verification exceeded 20s budget: {elapsed:.2f}s")

    print("=" * 72)
    print("VERIFIER WAVE 15-16 (WAVE 17) — INDEPENDENT AUDIT SUMMARY")
    print("=" * 72)
    print(
        f"Audited Labs:    {s['labs_passed']}/{s['labs_total']} PASS "
        f"(Wave 15: {w15['labs_passed']}/5, Wave 16: {w16['labs_passed']}/5)"
    )
    print(
        f"Claims Audited:  {s['total_claims']} "
        f"(PROMISING={v['PROMISING']}, MIXED={v['MIXED']}, NOT_PROMISING={v['NOT_PROMISING']})"
    )
    print(
        f"Wave 15-16 Lean: {s['lean_passed']}/{s['labs_total']} PASS | "
        f"{s['total_lean_theorems']} theorems | 0 sorry | 0 Mathlib | 0 custom axioms"
    )
    print(
        f"Own Lean 4:      {'PASS' if own_lean['pass'] else 'FAIL'} | "
        f"{own_lean['theorem_count']} theorems | {own_lean['elapsed_s']:.2f}s"
    )
    print(
        f"Graveyard/ELFs:  {s['total_graveyard_entries']} graveyard entries | "
        f"{s['total_stray_elf_binaries'] + len(own_elfs)} stray ELF binaries"
    )
    print(f"Total Runtime:   {elapsed:.2f}s (<20s budget)")

    if failures:
        print("\nSTATUS: FAIL")
        for fmsg in failures:
            print(f"  - {fmsg}")
        return 1

    print("\nSTATUS: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
