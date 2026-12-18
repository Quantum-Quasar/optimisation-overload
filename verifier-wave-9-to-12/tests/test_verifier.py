"""Unit and invariant tests for verifier-wave-9-to-12."""

from __future__ import annotations

import json
import sys
from pathlib import Path

VERIFIER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = VERIFIER_DIR.parent
sys.path.insert(0, str(VERIFIER_DIR))

from run_verifier import (  # noqa: E402
    audit_lean_file,
    find_stray_elf_binaries,
    strip_lean_comments,
    validate_claim_json,
    validate_ledger,
)
from verify import (  # noqa: E402
    check_composition_invariants,
    check_deliverables,
    check_meta_lean_proofs,
    check_verification_report,
)


def test_strip_lean_comments_handles_line_and_nested_blocks() -> None:
    src = """
    -- sorry axiom fake_theorem
    /- outer comment sorry
       /- nested comment axiom foo -/
       still comment sorry
    -/
    theorem real_thm : 1 + 1 = 2 := by decide
    def msg := "-- not a comment sorry"
    """
    stripped = strip_lean_comments(src)
    assert "theorem real_thm" in stripped
    assert "fake_theorem" not in stripped
    assert "nested comment" not in stripped
    # Only the string literal remains, not comment tokens
    assert "outer comment" not in stripped


def test_own_claim_json_canonical_v1() -> None:
    audit = validate_claim_json(VERIFIER_DIR / "claim.json", "verifier-wave-9-to-12")
    assert audit["valid_json"] is True
    assert audit["canonical_v1_complete"] is True
    assert audit["schema_dialect"] == "canonical_v1"
    assert audit["not_promising_count"] >= 2


def test_own_ledger_schema_valid() -> None:
    ledger = validate_ledger(REPO_ROOT / "knowledge" / "ledgers" / "verifier-wave-9-to-12.md")
    assert ledger["valid"] is True
    assert ledger["graveyard_kind_entries"] >= 2


def test_no_stray_elf_binaries() -> None:
    assert find_stray_elf_binaries(VERIFIER_DIR) == []


def test_meta_lean_proofs_zero_sorry_zero_axiom() -> None:
    res = audit_lean_file(VERIFIER_DIR / "proofs.lean", timeout_sec=20)
    assert res["passed"] is True
    assert res["exit_code"] == 0
    assert res["theorem_count"] >= 5
    assert res["sorry_count"] == 0
    assert res["axiom_count"] == 0


def test_verification_report_counts_and_wave_breakdown() -> None:
    report = json.loads((VERIFIER_DIR / "verification_report.json").read_text(encoding="utf-8"))
    s = report["summary"]
    assert s["total_labs"] == 19
    assert s["lean_files_passed"] == 15
    assert s["total_lean_theorems"] == 145
    assert s["total_lean_sorries"] == 0
    assert s["total_lean_custom_axioms"] == 0
    assert s["pytest_suites_passed_count"] == 19
    assert s["total_pytest_tests_passed"] == 223
    assert s["stray_elf_binary_count"] == 0
    # Verify Lean theorem sum across per-lab entries equals summary total
    per_lab_sum = sum(r["lean"]["theorem_count"] for r in report["labs"] if r["expect_lean"])
    assert per_lab_sum == s["total_lean_theorems"] == 145


def test_end_to_end_verify_gates() -> None:
    check_deliverables()
    check_verification_report()
    check_meta_lean_proofs()
    check_composition_invariants()
