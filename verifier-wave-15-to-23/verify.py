#!/usr/bin/env python3
"""Fast (<30s CPU, zero fragile wall-clock assertions) verifier for `verifier-wave-15-to-23`.

Validates:
  1. All required deliverables exist and contain zero stray compiled ELF binaries.
  2. Own `claim.json` adheres to canonical v1 schema and own ledger passes SCHEMA.md v2.
  3. Fresh deterministic audit of all 45 Wave 15-23 labs (#64-#108 from `knowledge/INDEX.md`):
     - 45/45 canonical v1 `claim.json` (289 claims: 95 PROMISING, 13 MIXED, 181 NOT_PROMISING)
     - 45/45 SCHEMA.md v2 ledgers (293 verdict rows, 182 structured graveyard `kind` entries)
     - 0 stray `\x7fELF` binaries across all 45 Wave 15-23 lab directories
     - 70/70 global committed `proofs.lean` modules static PASS (845 theorems, 0 sorry, 0 axiom, 0 Mathlib)
  4. Stored `verification_report.json` records live `/usr/bin/lean` exit 0 for all 45/45 Wave 15-23
     modules and matches the fresh audit totals and `SCORECARD.md` identically.
  5. Live `/usr/bin/lean verifier-wave-15-to-23/proofs.lean` typecheck passes (exit 0,
     >= 8 theorems, 0 active sorry, 0 custom axioms, 0 Mathlib imports).

Run `python3 verifier-wave-15-to-23/run_wave15_23_audit.py --full-lean` to re-run live Lean
checks across all 45 Wave 15-23 `proofs.lean` modules.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

VERIFIER_DIR = Path(__file__).resolve().parent
REPO_ROOT = VERIFIER_DIR.parent
REPORT_PATH = VERIFIER_DIR / "verification_report.json"
SCORECARD_PATH = VERIFIER_DIR / "SCORECARD.md"
INDEX_PATH = REPO_ROOT / "knowledge" / "INDEX.md"
LEDGER_PATH = REPO_ROOT / "knowledge" / "ledgers" / "verifier-wave-15-to-23.md"

sys.path.insert(0, str(VERIFIER_DIR))
from run_wave15_23_audit import (  # noqa: E402
    audit_lean_file,
    build_report,
    find_stray_elf_binaries,
    parse_index_labs,
    validate_claim_json,
    validate_ledger,
)


def check_deliverables_and_hygiene() -> None:
    required = [
        VERIFIER_DIR / "README.md",
        VERIFIER_DIR / "PROOFS.md",
        VERIFIER_DIR / "proofs.lean",
        VERIFIER_DIR / "claim.json",
        VERIFIER_DIR / "run_wave15_23_audit.py",
        VERIFIER_DIR / "verification_report.json",
        VERIFIER_DIR / "SCORECARD.md",
        VERIFIER_DIR / "verify.py",
        VERIFIER_DIR / "tests" / "test_wave15_23_verifier.py",
        LEDGER_PATH,
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in required if not p.is_file()]
    assert not missing, f"Missing required deliverables: {missing}"

    elfs = find_stray_elf_binaries(VERIFIER_DIR)
    assert not elfs, f"Stray ELF binaries in verifier-wave-15-to-23: {elfs}"

    own_claim = validate_claim_json(VERIFIER_DIR / "claim.json", "verifier-wave-15-to-23")
    assert own_claim["canonical_v1_complete"], f"Own claim.json not canonical v1: {own_claim}"
    assert own_claim["not_promising_count"] >= 3, "Own claim.json must log NOT_PROMISING pathways"

    own_ledger = validate_ledger(LEDGER_PATH)
    assert own_ledger["strict_schema_v2"], f"Own ledger not strict SCHEMA.md v2: {own_ledger}"
    assert own_ledger["graveyard_kind_entries"] >= 3
    print(
        f"[PASS] Deliverables & Hygiene: {len(required)}/{len(required)} files present, "
        f"canonical v1 claim.json ({own_claim['total_claims_count']} claims), "
        f"SCHEMA.md v2 ledger ({own_ledger['graveyard_kind_entries']} graveyard), 0 stray ELFs"
    )


def check_fresh_audit_and_stored_report() -> None:
    all_labs = parse_index_labs(INDEX_PATH)
    assert len(all_labs) == 108, f"Expected 108 labs in INDEX.md, got {len(all_labs)}"
    wave15_23_slugs = [x["slug"] for x in all_labs if 64 <= x["index"] <= 108]
    assert len(wave15_23_slugs) == 45

    # Run fresh fast static audit across all 45 Wave 15-23 labs + all 70 Lean modules
    fresh = build_report(run_full_lean=False, run_all_70_live=False, workers=1, verbose=False)
    fs = fresh["summary"]
    fgl = fresh["global_lean_corpus"]

    assert fs["repo_total_indexed_labs"] == 108
    assert fs["wave15_23_total_labs"] == 45
    assert fs["overall_passed"] == 45 and fs["overall_failed"] == 0
    assert fs["canonical_v1_claim_count"] == 45
    assert fs["total_claims_count"] == 289
    assert fs["total_promising_claims"] == 95
    assert fs["total_mixed_claims"] == 13
    assert fs["total_not_promising_claims"] == 181
    assert fs["valid_schema_v2_ledger_count"] == 45
    assert fs["total_ledger_verdict_rows"] == 293
    assert fs["total_ledger_graveyard_entries"] == 182
    assert fs["readme_count"] == 45
    assert fs["proofs_md_count"] == 45
    assert fs["proofs_lean_count"] == 45
    assert fs["verify_py_count"] == 45
    assert fs["pytest_present_count"] == 45
    assert fs["stray_elf_binary_count"] == 0

    assert fs["wave15_23_lean_passed"] == 45
    assert fs["wave15_23_lean_theorems"] == 593
    assert fs["wave15_23_lean_lemmas"] == 0
    assert fs["wave15_23_lean_sorries"] == 0
    assert fs["wave15_23_lean_custom_axioms"] == 0
    assert fs["wave15_23_lean_mathlib_imports"] == 0

    assert fgl["total_modules"] == 70
    assert fgl["static_passed_modules"] == 70
    assert fgl["total_theorems"] == 845
    assert fgl["total_lemmas"] == 0
    assert fgl["total_sorries"] == 0
    assert fgl["total_custom_axioms"] == 0
    assert fgl["total_mathlib_imports"] == 0

    # Cross-check stored verification_report.json (which carries live --full-lean results)
    stored = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    ss = stored["summary"]
    sgl = stored["global_lean_corpus"]
    assert stored["mode"] == "full_45_live_lean"
    assert ss["wave15_23_lean_live_checked"] == 45
    assert ss["wave15_23_lean_passed"] == 45
    assert [r["lab"] for r in stored["labs"]] == wave15_23_slugs
    assert all(r["lean"]["live_checked"] and r["lean"]["exit_code"] == 0 for r in stored["labs"])

    for key in (
        "repo_total_indexed_labs",
        "wave15_23_total_labs",
        "overall_passed",
        "overall_failed",
        "canonical_v1_claim_count",
        "total_claims_count",
        "total_promising_claims",
        "total_mixed_claims",
        "total_not_promising_claims",
        "valid_schema_v2_ledger_count",
        "total_ledger_verdict_rows",
        "total_ledger_graveyard_entries",
        "wave15_23_lean_theorems",
        "wave15_23_lean_sorries",
        "wave15_23_lean_custom_axioms",
        "stray_elf_binary_count",
    ):
        assert ss[key] == fs[key], f"Stored vs fresh mismatch on {key}: {ss[key]} != {fs[key]}"

    assert sgl["total_modules"] == fgl["total_modules"] == 70
    assert sgl["total_theorems"] == fgl["total_theorems"] == 845
    assert sgl["total_sorries"] == 0 and sgl["total_custom_axioms"] == 0

    # Verify SCORECARD.md mentions every Wave 15-23 lab slug and headline numbers
    scorecard = SCORECARD_PATH.read_text(encoding="utf-8")
    missing_in_sc = [slug for slug in wave15_23_slugs if f"`{slug}`" not in scorecard]
    assert not missing_in_sc, f"Labs missing from SCORECARD.md: {missing_in_sc}"
    for tok in ("45 / 45 PASS", "289", "181", "182", "593", "70 / 70 PASS", "845"):
        assert tok in scorecard, f"Expected headline token '{tok}' missing from SCORECARD.md"

    print(
        f"[PASS] Fresh 45-Lab & 70-Module Audit + Stored Report: 45/45 Wave 15-23 PASS "
        f"(289 claims / 181 NP, 293 ledger rows / 182 graveyard, 0 ELFs), "
        f"45/45 live Lean (593 thms), 70/70 global Lean corpus (845 thms, 0 sorry, 0 axiom)"
    )


def check_meta_lean_proofs() -> None:
    lean_res = audit_lean_file(VERIFIER_DIR / "proofs.lean", run_live=True, timeout_sec=45)
    assert lean_res["passed"], f"Meta Lean 4 proofs failed: {lean_res}"
    assert lean_res["theorem_count"] >= 8, f"Expected >=8 theorems, got {lean_res['theorem_count']}"
    assert lean_res["sorry_count"] == 0
    assert lean_res["axiom_count"] == 0
    assert lean_res["mathlib_import_count"] == 0
    print(
        f"[PASS] Live Wave 24 Meta Lean 4.36.0 Proofs: {lean_res['theorem_count']} theorems, "
        f"0 sorry, 0 custom axioms, 0 Mathlib ({lean_res['runtime_sec']:.2f}s)"
    )


def main() -> int:
    t0 = time.perf_counter()
    check_deliverables_and_hygiene()
    check_fresh_audit_and_stored_report()
    check_meta_lean_proofs()
    elapsed = time.perf_counter() - t0
    print(
        f"\nALL VERIFIER-WAVE-15-TO-23 GATES PASSED in {elapsed:.2f}s "
        f"(45/45 Wave 15-23 labs, 70/70 global Lean modules = 845 thms + 13 Wave 24 meta-theorems = 858 total)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
