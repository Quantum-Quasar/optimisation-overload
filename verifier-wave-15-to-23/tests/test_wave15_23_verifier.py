"""Unit and consistency tests for `verifier-wave-15-to-23`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

VERIFIER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = VERIFIER_DIR.parent
sys.path.insert(0, str(VERIFIER_DIR))

from run_wave15_23_audit import (  # noqa: E402
    INDEX_PATH,
    REPORT_PATH,
    SCORECARD_PATH,
    audit_lean_file,
    build_report,
    find_stray_elf_binaries,
    parse_index_labs,
    strip_lean_comments,
    validate_claim_json,
    validate_ledger,
)


def test_strip_lean_comments_nested_and_strings() -> None:
    src = """
    -- sorry axiom Mathlib
    /- outer /- nested sorry -/ still comment axiom -/
    def msg : String := "sorry -- not a comment"
    theorem ok : 1 + 1 = 2 := by decide
    """
    stripped = strip_lean_comments(src)
    assert "theorem ok" in stripped
    assert '"sorry -- not a comment"' in stripped
    assert stripped.count("sorry") == 1  # only inside string literal
    assert "axiom" not in stripped


def test_index_enumeration_108_total_and_45_wave15_23() -> None:
    labs = parse_index_labs(INDEX_PATH)
    assert len(labs) == 108
    w15_23 = [x for x in labs if 64 <= x["index"] <= 108]
    assert len(w15_23) == 45
    assert w15_23[0]["slug"] == "fp4-hybrid-bwd-quant"
    assert w15_23[-1]["slug"] == "causal-speculative-verification-tree"


def test_fresh_static_audit_matches_stored_live_report() -> None:
    fresh = build_report(run_full_lean=False, run_all_70_live=False, workers=1, verbose=False)
    stored = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert fresh["summary"]["overall_passed"] == 45
    assert fresh["summary"]["overall_failed"] == 0
    assert fresh["summary"]["canonical_v1_claim_count"] == 45
    assert fresh["summary"]["valid_schema_v2_ledger_count"] == 45
    assert fresh["summary"]["stray_elf_binary_count"] == 0
    assert fresh["global_lean_corpus"]["total_modules"] == 70
    assert fresh["global_lean_corpus"]["static_passed_modules"] == 70
    assert fresh["global_lean_corpus"]["total_theorems"] == 845
    assert fresh["global_lean_corpus"]["total_sorries"] == 0
    assert fresh["global_lean_corpus"]["total_custom_axioms"] == 0
    assert fresh["global_lean_corpus"]["total_mathlib_imports"] == 0

    assert stored["mode"] == "full_45_live_lean"
    assert stored["summary"]["wave15_23_lean_live_checked"] == 45
    assert stored["summary"]["wave15_23_lean_passed"] == 45
    assert stored["summary"]["total_claims_count"] == fresh["summary"]["total_claims_count"] == 289
    assert stored["summary"]["total_not_promising_claims"] == fresh["summary"]["total_not_promising_claims"] == 181
    assert stored["summary"]["total_ledger_graveyard_entries"] == fresh["summary"]["total_ledger_graveyard_entries"] == 182


def test_wave_rollup_exact_sums() -> None:
    stored = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    by_wave = stored["summary"]["by_wave"]
    assert len(by_wave) == 9
    assert sum(w["total"] for w in by_wave.values()) == 45
    assert sum(w["passed"] for w in by_wave.values()) == 45
    assert sum(w["total_claims"] for w in by_wave.values()) == 289
    assert sum(w["not_promising_claims"] for w in by_wave.values()) == 181
    assert sum(w["graveyard_kind_entries"] for w in by_wave.values()) == 182
    assert sum(w["lean_theorems"] for w in by_wave.values()) == 593
    assert sum(w["stray_elf_count"] for w in by_wave.values()) == 0


def test_own_metadata_hygiene_and_scorecard() -> None:
    assert find_stray_elf_binaries(VERIFIER_DIR) == []
    claim = validate_claim_json(VERIFIER_DIR / "claim.json", "verifier-wave-15-to-23")
    assert claim["canonical_v1_complete"]
    assert claim["not_promising_count"] >= 3

    ledger = validate_ledger(REPO_ROOT / "knowledge" / "ledgers" / "verifier-wave-15-to-23.md")
    assert ledger["strict_schema_v2"]
    assert ledger["graveyard_kind_entries"] >= 3

    scorecard = SCORECARD_PATH.read_text(encoding="utf-8")
    assert "45 / 45 PASS" in scorecard
    assert "70 / 70 PASS" in scorecard
    assert "845" in scorecard


def test_own_lean_meta_proofs_pass_live() -> None:
    res = audit_lean_file(VERIFIER_DIR / "proofs.lean", run_live=True, timeout_sec=45)
    assert res["passed"]
    assert res["exit_code"] == 0
    assert res["theorem_count"] >= 8
    assert res["sorry_count"] == 0
    assert res["axiom_count"] == 0
    assert res["mathlib_import_count"] == 0
