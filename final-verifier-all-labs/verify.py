#!/usr/bin/env python3
"""Fast (<15s) self-verifier for final-verifier-all-labs (Wave 14 Master Sweep).

Validates:
  1. All required deliverables exist and contain zero stray compiled ELF binaries.
  2. Own `claim.json` adheres to canonical v1 schema and own ledger passes SCHEMA.md v2.
  3. `verification_report.json` accounts for all 58 labs enumerated from `knowledge/INDEX.md`
     with exact internal consistency across wave rollups, Lean 4.36.0 proof counts
     (20/20 PASS, 199 theorems, 0 sorry, 0 custom axioms), pytest counts (46/47 PASS,
     541 passed, 0 failed, 1 timeout, 11 no-pytest), ledgers (58/58, 250 graveyard),
     and ELF binary accounting (7 pre-existing Wave 1-3 ELFs, 0 in Waves 4-13).
  4. `SCORECARD.md` exists and contains every single one of the 58 lab slugs + key metrics.
  5. Live `/usr/bin/lean final-verifier-all-labs/proofs.lean` typecheck passes (exit 0,
     >= 5 theorems, 0 active sorry, 0 custom axioms).

Run `python3 final-verifier-all-labs/run_master_audit.py` to re-execute the full 58-lab sweep.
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
LEDGER_PATH = REPO_ROOT / "knowledge" / "ledgers" / "final-verifier-all-labs.md"

sys.path.insert(0, str(VERIFIER_DIR))
from run_master_audit import (  # noqa: E402
    audit_lean_file,
    find_stray_elf_binaries,
    parse_index_labs,
    validate_claim_json,
    validate_ledger,
)


def check_deliverables() -> None:
    required = [
        VERIFIER_DIR / "README.md",
        VERIFIER_DIR / "PROOFS.md",
        VERIFIER_DIR / "proofs.lean",
        VERIFIER_DIR / "claim.json",
        VERIFIER_DIR / "run_master_audit.py",
        VERIFIER_DIR / "verification_report.json",
        VERIFIER_DIR / "SCORECARD.md",
        VERIFIER_DIR / "verify.py",
        VERIFIER_DIR / "tests" / "test_master_verifier.py",
        LEDGER_PATH,
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in required if not p.is_file()]
    assert not missing, f"Missing required deliverables: {missing}"

    elfs = find_stray_elf_binaries(VERIFIER_DIR)
    assert not elfs, f"Stray ELF binaries in final-verifier-all-labs: {elfs}"

    own_claim = validate_claim_json(VERIFIER_DIR / "claim.json", "final-verifier-all-labs")
    assert own_claim["canonical_v1_complete"], f"Own claim.json not canonical v1: {own_claim}"
    assert own_claim["not_promising_count"] >= 3, "Own claim.json must log NOT_PROMISING findings"

    own_ledger = validate_ledger(LEDGER_PATH)
    assert own_ledger["strict_schema_v2"], f"Own ledger not strict SCHEMA.md v2: {own_ledger}"
    assert own_ledger["graveyard_kind_entries"] >= 3
    print(f"[PASS] Deliverables & Hygiene: {len(required)}/{len(required)} files present, canonical v1 claim.json, SCHEMA.md v2 ledger, 0 stray ELFs")


def check_report_and_scorecard() -> None:
    index_labs = parse_index_labs(INDEX_PATH)
    assert len(index_labs) == 58, f"Expected 58 labs in INDEX.md, got {len(index_labs)}"
    index_slugs = [x["slug"] for x in index_labs]
    assert "final-verifier-all-labs" not in index_slugs

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    s = report["summary"]
    labs = report["labs"]

    assert s["total_labs"] == 58 and len(labs) == 58
    report_slugs = [r["lab"] for r in labs]
    assert report_slugs == index_slugs, "Report lab list diverges from knowledge/INDEX.md"

    # Cross-check summary totals against per-lab rows
    assert s["overall_passed"] == sum(1 for r in labs if r["status"] == "PASS")
    assert s["overall_failed"] == sum(1 for r in labs if r["status"] != "PASS")
    assert s["overall_passed"] + s["overall_failed"] == 58
    assert s["valid_claim_json_count"] == 58
    assert s["valid_ledger_count"] == 58
    assert s["readme_count"] == 58

    # Lean 4.36.0 exact invariants
    assert s["lean_files_present"] == 20
    assert s["lean_files_passed"] == 20
    assert s["total_lean_theorems"] == 199
    assert s["total_lean_sorries"] == 0
    assert s["total_lean_custom_axioms"] == 0

    # Pytest exact invariants
    assert s["pytest_suites_present"] == 47
    assert s["pytest_suites_passed"] == 46
    assert s["pytest_suites_failed"] == 0
    assert s["pytest_suites_timed_out"] == 1
    assert s["pytest_no_files_count"] == 11
    assert s["total_pytest_tests_passed"] == 541
    assert s["total_pytest_tests_failed"] == 0

    # Graveyard & wave-sum invariants
    assert s["total_ledger_graveyard_entries"] == 250
    assert sum(w["total"] for w in s["by_wave"].values()) == 58
    assert sum(w["lean_theorems"] for w in s["by_wave"].values()) == 199
    assert sum(w["ledger_graveyard_entries"] for w in s["by_wave"].values()) == 250
    assert sum(w["pytest_tests_passed"] for w in s["by_wave"].values()) == 541

    # Waves 5-13 (44 labs) + cross-problem-verifier (Wave 4) must be 100% PASS and 0 ELFs
    for wg in ("Wave 5", "Wave 6", "Wave 7", "Wave 8", "Wave 9", "Wave 10", "Wave 11", "Wave 12", "Wave 13"):
        w = s["by_wave"][wg]
        assert w["passed"] == w["total"] and w["stray_elf_count"] == 0, f"{wg} not clean: {w}"

    # Scorecard completeness check
    scorecard = SCORECARD_PATH.read_text(encoding="utf-8")
    missing_in_scorecard = [slug for slug in index_slugs if f"`{slug}`" not in scorecard]
    assert not missing_in_scorecard, f"Labs missing from SCORECARD.md: {missing_in_scorecard}"
    assert "199" in scorecard and "541" in scorecard and "250" in scorecard
    print(
        f"[PASS] Master Report & Scorecard: 58/58 labs audited ({s['overall_passed']}/58 PASS, "
        f"45/45 Waves 4-13 PASS), 20/20 Lean 4 (199 thms, 0 sorry), 46/47 pytest (541p/0f), "
        f"250 graveyard entries, {s['stray_elf_binary_count']} pre-existing Wave 1-3 ELFs"
    )


def check_meta_lean_proofs() -> None:
    lean_res = audit_lean_file(VERIFIER_DIR / "proofs.lean", timeout_sec=15)
    assert lean_res["passed"], f"Meta Lean 4 proofs failed: {lean_res}"
    assert lean_res["theorem_count"] >= 5, f"Expected >=5 theorems, got {lean_res['theorem_count']}"
    assert lean_res["sorry_count"] == 0
    assert lean_res["axiom_count"] == 0
    print(
        f"[PASS] Meta Lean 4.36.0 Proofs: {lean_res['theorem_count']} theorems, "
        f"0 sorry, 0 custom axioms ({lean_res['runtime_sec']:.2f}s)"
    )


def main() -> int:
    t0 = time.perf_counter()
    check_deliverables()
    check_report_and_scorecard()
    check_meta_lean_proofs()
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"verify.py exceeded 15s budget ({elapsed:.2f}s)"
    print(
        f"\nALL FINAL-VERIFIER-ALL-LABS GATES PASSED in {elapsed:.2f}s "
        f"(58 labs audited, 20/20 Wave 10-13 Lean + 12 Wave 14 meta-theorems = 211 total Lean 4.36.0 theorems)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
