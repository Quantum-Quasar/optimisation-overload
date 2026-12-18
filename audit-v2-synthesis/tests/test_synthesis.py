"""Unit and accounting-parity tests for audit-v2-synthesis (Wave 14)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = LAB_DIR.parent
sys.path.insert(0, str(LAB_DIR))

import build_synthesis  # noqa: E402


def test_repo_stats_matches_live_scan() -> None:
    saved = json.loads((LAB_DIR / "repo_stats.json").read_text(encoding="utf-8"))
    live = build_synthesis.build_stats()
    assert saved["totals"] == live["totals"]
    assert len(saved["labs"]) == 58


def test_audit_section_100_percent_coverage() -> None:
    saved = json.loads((LAB_DIR / "repo_stats.json").read_text(encoding="utf-8"))
    cov = saved["audit_section_coverage"]
    assert len(cov) == 25
    for sec, info in cov.items():
        assert info["lab_count"] >= 1, f"Audit section {sec} has 0 labs"
    assert saved["totals"]["audit_coverage_pct"] == 100.0


def test_all_34_novel_algorithms_verified_and_documented() -> None:
    saved = json.loads((LAB_DIR / "repo_stats.json").read_text(encoding="utf-8"))
    synth_md = (LAB_DIR / "AUDIT_V2_SYNTHESIS.md").read_text(encoding="utf-8")
    assert len(saved["novel_algorithms"]) == 34
    for algo in saved["novel_algorithms"]:
        assert algo["verified_in_repo"], f"{algo['name']} not found in repo"
        assert algo["name"] in synth_md, f"{algo['name']} missing from AUDIT_V2_SYNTHESIS.md"


def test_lean_proof_corpus_integrity() -> None:
    saved = json.loads((LAB_DIR / "repo_stats.json").read_text(encoding="utf-8"))
    t = saved["totals"]
    assert t["lean_modules"] == 20
    assert t["lean_theorems"] == 199
    assert t["lean_sorries"] == 0
    assert t["lean_axioms"] == 0

    w14 = build_synthesis.parse_lean_file(LAB_DIR / "proofs.lean")
    assert w14["theorems"] == 9
    assert w14["sorries"] == 0
    assert w14["axioms"] == 0
    assert t["lean_theorems"] + w14["theorems"] == 208


def test_verdict_accounting_and_falsification_ratio() -> None:
    saved = json.loads((LAB_DIR / "repo_stats.json").read_text(encoding="utf-8"))
    t = saved["totals"]
    assert t["ledger_promising"] + t["ledger_mixed"] + t["ledger_not_promising"] == t["ledger_total_pathways"]
    assert t["ledger_total_pathways"] == 468
    assert t["ledger_not_promising"] / t["ledger_total_pathways"] >= 0.45


def test_canonical_claim_json_and_ledger() -> None:
    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "audit-v2-synthesis"
    assert any(c["verdict"] == "NOT_PROMISING" for c in claim["claims"])

    ledger = (REPO_ROOT / "knowledge" / "ledgers" / "audit-v2-synthesis.md").read_text(encoding="utf-8")
    assert "## Pathway Verdict Summary" in ledger
    assert "## Reusable Verified Primitives" in ledger
    assert "## Structured Graveyard / Failure Reports" in ledger
