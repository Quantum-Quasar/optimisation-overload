"""Unit and accounting-parity tests for audit-v3-synthesis (Wave 24)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = LAB_DIR.parent
sys.path.insert(0, str(LAB_DIR))

import build_synthesis_v3  # noqa: E402


def test_repo_stats_v3_matches_live_scan() -> None:
    saved = json.loads((LAB_DIR / "repo_stats_v3.json").read_text(encoding="utf-8"))
    live = build_synthesis_v3.build_stats()
    assert saved["totals"] == live["totals"]
    assert saved["wave_15_to_23_domains"] == live["wave_15_to_23_domains"]
    assert len(saved["labs"]) == 108


def test_wave_partition_conservation() -> None:
    saved = json.loads((LAB_DIR / "repo_stats_v3.json").read_text(encoding="utf-8"))
    t = saved["totals"]
    assert t["wave_1_to_13_labs"] == 58
    assert t["wave_14_labs"] == 5
    assert t["wave_15_to_23_labs"] == 45
    assert t["wave_1_to_13_labs"] + t["wave_14_labs"] + t["wave_15_to_23_labs"] == 108
    assert t["committed_labs"] == 108
    assert t["ledger_count"] == 108


def test_audit_section_100_percent_coverage() -> None:
    saved = json.loads((LAB_DIR / "repo_stats_v3.json").read_text(encoding="utf-8"))
    cov = saved["audit_section_coverage"]
    assert len(cov) == 25
    for sec, info in cov.items():
        assert info["lab_count"] >= 1, f"Audit section {sec} has 0 labs"
    assert saved["totals"]["audit_coverage_pct"] == 100.0


def test_all_45_wave_15_to_23_labs_documented_in_synthesis() -> None:
    synth_md = (LAB_DIR / "AUDIT_V3_SYNTHESIS.md").read_text(encoding="utf-8")
    all_45 = [slug for slugs in build_synthesis_v3.WAVE_15_23_DOMAINS.values() for slug in slugs]
    assert len(all_45) == 45
    assert len(set(all_45)) == 45
    for slug in all_45:
        assert slug in synth_md, f"Missing {slug} in AUDIT_V3_SYNTHESIS.md"


def test_eight_workloads_and_top_10_frontiers_present() -> None:
    synth_md = (LAB_DIR / "AUDIT_V3_SYNTHESIS.md").read_text(encoding="utf-8")
    for sec in [
        "### 3.1 Frontier Pre-Training",
        "### 3.2 Geo-Distributed WAN Training",
        "### 3.3 High-Throughput LLM Serving",
        "### 3.4 Long-Context / Ultra-Long",
        "### 3.5 Post-Training & RLVR",
        "### 3.6 Embodied / VLA Robotics",
        "### 3.7 Confidential TEE & Sovereign Cloud",
        "### 3.8 Scientific / Biomolecular AI & Formal Verification",
        "## 4. Top 10 Open Research Frontiers for 2028+",
    ]:
        assert sec in synth_md, f"Missing section: {sec}"


def test_lean_proof_corpus_integrity() -> None:
    saved = json.loads((LAB_DIR / "repo_stats_v3.json").read_text(encoding="utf-8"))
    t = saved["totals"]
    assert t["lean_modules"] == 70
    assert t["lean_theorems"] == 845
    assert t["lean_sorries"] == 0
    assert t["lean_axioms"] == 0

    w24 = build_synthesis_v3.parse_lean_file(LAB_DIR / "proofs.lean")
    assert w24["theorems"] == 10
    assert w24["sorries"] == 0
    assert w24["axioms"] == 0
    assert t["lean_modules"] + 1 == 71
    assert t["lean_theorems"] + w24["theorems"] == 855


def test_verdict_accounting_and_majority_falsification() -> None:
    saved = json.loads((LAB_DIR / "repo_stats_v3.json").read_text(encoding="utf-8"))
    t = saved["totals"]
    assert t["ledger_promising"] + t["ledger_mixed"] + t["ledger_not_promising"] == t["ledger_total_pathways"]
    assert t["ledger_total_pathways"] == 785
    assert t["ledger_promising"] == 309
    assert t["ledger_mixed"] == 74
    assert t["ledger_not_promising"] == 402
    assert t["ledger_not_promising"] * 2 > t["ledger_total_pathways"]
    assert t["graveyard_entries"] == 401
    assert t["reusable_primitives"] == 375


def test_canonical_claim_json_and_ledger() -> None:
    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "audit-v3-synthesis"
    assert any(c["verdict"] == "NOT_PROMISING" for c in claim["claims"])

    ledger = (REPO_ROOT / "knowledge" / "ledgers" / "audit-v3-synthesis.md").read_text(encoding="utf-8")
    assert "## Pathway Verdict Summary" in ledger
    assert "## Reusable Verified Primitives" in ledger
    assert "## Structured Graveyard / Failure Reports" in ledger
