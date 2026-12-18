"""Unit and invariant tests for final-verifier-all-labs (Wave 14 Master Sweep)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

VERIFIER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = VERIFIER_DIR.parent
sys.path.insert(0, str(VERIFIER_DIR))

from run_master_audit import (  # noqa: E402
    audit_lean_file,
    find_stray_elf_binaries,
    parse_index_labs,
    strip_lean_comments,
    validate_claim_json,
    validate_ledger,
)


def test_strip_lean_comments_handles_line_nested_and_strings() -> None:
    src = (
        "-- sorry axiom fake\n"
        "/- outer /- nested sorry -/ still comment axiom foo -/\n"
        'def s := "sorry -- not a comment"\n'
        "theorem real_thm : True := trivial\n"
    )
    cleaned = strip_lean_comments(src)
    assert "theorem real_thm" in cleaned
    assert "axiom foo" not in cleaned
    assert "-- sorry" not in cleaned


def test_index_enumeration_finds_exact_58_labs_excluding_self() -> None:
    labs = parse_index_labs(REPO_ROOT / "knowledge" / "INDEX.md")
    assert len(labs) == 58
    slugs = [x["slug"] for x in labs]
    assert "final-verifier-all-labs" not in slugs
    assert len(set(slugs)) == 58


def test_verification_report_totals_and_wave_sums() -> None:
    report = json.loads((VERIFIER_DIR / "verification_report.json").read_text(encoding="utf-8"))
    s = report["summary"]
    assert s["total_labs"] == 58
    assert len(report["labs"]) == 58
    assert s["valid_claim_json_count"] == 58
    assert s["valid_ledger_count"] == 58
    assert s["readme_count"] == 58
    assert s["lean_files_present"] == 20
    assert s["lean_files_passed"] == 20
    assert s["total_lean_theorems"] == 199
    assert s["total_lean_sorries"] == 0
    assert s["total_lean_custom_axioms"] == 0
    assert s["pytest_suites_present"] == 47
    assert s["pytest_suites_passed"] == 46
    assert s["pytest_suites_failed"] == 0
    assert s["total_pytest_tests_passed"] == 541
    assert s["total_ledger_graveyard_entries"] == 250
    assert sum(w["total"] for w in s["by_wave"].values()) == 58
    assert sum(w["lean_theorems"] for w in s["by_wave"].values()) == 199


def test_scorecard_lists_all_58_labs() -> None:
    labs = parse_index_labs(REPO_ROOT / "knowledge" / "INDEX.md")
    scorecard = (VERIFIER_DIR / "SCORECARD.md").read_text(encoding="utf-8")
    for entry in labs:
        assert f"`{entry['slug']}`" in scorecard


def test_own_meta_lean_proofs_typecheck_zero_sorry() -> None:
    res = audit_lean_file(VERIFIER_DIR / "proofs.lean", timeout_sec=15)
    assert res["passed"] is True
    assert res["exit_code"] == 0
    assert res["theorem_count"] >= 5
    assert res["sorry_count"] == 0
    assert res["axiom_count"] == 0


def test_own_hygiene_claim_and_ledger() -> None:
    assert find_stray_elf_binaries(VERIFIER_DIR) == []
    claim = validate_claim_json(VERIFIER_DIR / "claim.json", "final-verifier-all-labs")
    assert claim["canonical_v1_complete"] is True
    assert claim["not_promising_count"] >= 3
    ledger = validate_ledger(REPO_ROOT / "knowledge" / "ledgers" / "final-verifier-all-labs.md")
    assert ledger["strict_schema_v2"] is True
    assert ledger["graveyard_kind_entries"] >= 3
