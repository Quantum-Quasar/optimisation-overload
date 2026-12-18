#!/usr/bin/env python3
"""Deterministic verification script for audit-v3-synthesis (Wave 24).

Checks (zero fragile wall-clock assertions):
1. Live recomputation parity of build_synthesis_v3.build_stats() vs repo_stats_v3.json.
2. Exact 108-lab count (58 W1-13 + 5 W14 + 45 W15-23), 108 ledgers, 25/25 (100%)
   audit section coverage, and 70 committed Lean 4 modules (845 theorems, 0 sorry, 0 axioms).
3. AUDIT_V3_SYNTHESIS.md completeness: all 4 required sections, all 45 Wave 15-23 labs,
   all 8 executive production workloads, and Top 10 2028+ frontiers.
4. Canonical v1 claim.json schema and ledger format compliance.
5. Lean 4.36.0 compilation of audit-v3-synthesis/proofs.lean (10 theorems, 0 sorry, 0 axioms).
6. Zero stray ELF binaries inside audit-v3-synthesis/.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
sys.path.insert(0, str(LAB_DIR))

import build_synthesis_v3  # noqa: E402


def check_lean() -> tuple[int, int, int]:
    lean_path = LAB_DIR / "proofs.lean"
    assert lean_path.exists(), "Missing audit-v3-synthesis/proofs.lean"
    info = build_synthesis_v3.parse_lean_file(lean_path)
    assert info["theorems"] >= 8, f"Expected >=8 Lean theorems, got {info['theorems']}"
    assert info["sorries"] == 0, f"Found {info['sorries']} sorry in proofs.lean"
    assert info["axioms"] == 0, f"Found {info['axioms']} custom axioms in proofs.lean"

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proc = subprocess.run(
        [lean_bin, str(lean_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return info["theorems"], info["sorries"], info["axioms"]


def check_no_elf_binaries() -> None:
    for fp in LAB_DIR.rglob("*"):
        if fp.is_file():
            with fp.open("rb") as f:
                magic = f.read(4)
            assert magic != b"\x7fELF", f"Stray ELF binary detected: {fp}"


def main() -> None:
    # 1. Recompute stats live and verify exact parity with repo_stats_v3.json
    stats_path = LAB_DIR / "repo_stats_v3.json"
    assert stats_path.exists(), "Missing audit-v3-synthesis/repo_stats_v3.json"
    saved = json.loads(stats_path.read_text(encoding="utf-8"))
    live = build_synthesis_v3.build_stats()
    assert saved["totals"] == live["totals"], "repo_stats_v3.json totals drifted from live scan"
    assert saved["wave_15_to_23_domains"] == live["wave_15_to_23_domains"], (
        "wave_15_to_23_domains drifted from live scan"
    )

    t = live["totals"]
    assert t["committed_labs"] == 108, f"Expected 108 committed labs, got {t['committed_labs']}"
    assert t["wave_1_to_13_labs"] == 58
    assert t["wave_14_labs"] == 5
    assert t["wave_15_to_23_labs"] == 45
    assert t["ledger_count"] == 108, f"Expected 108 ledgers, got {t['ledger_count']}"
    assert t["audit_sections_covered"] == t["audit_sections_total"] == 25, (
        f"Expected 25/25 audit sections, got {t['audit_sections_covered']}/{t['audit_sections_total']}"
    )
    assert t["lean_modules"] == 70, f"Expected 70 committed Lean 4 modules, got {t['lean_modules']}"
    assert t["lean_theorems"] == 845, f"Expected 845 committed Lean theorems, got {t['lean_theorems']}"
    assert t["lean_sorries"] == 0, f"Committed Lean 4 modules have {t['lean_sorries']} sorry"
    assert t["lean_axioms"] == 0, f"Committed Lean 4 modules have {t['lean_axioms']} custom axioms"
    assert (
        t["ledger_promising"] + t["ledger_mixed"] + t["ledger_not_promising"]
        == t["ledger_total_pathways"]
    )
    assert t["ledger_total_pathways"] == 785
    assert t["ledger_not_promising"] * 2 > t["ledger_total_pathways"]

    # 2. Check AUDIT_V3_SYNTHESIS.md completeness
    synth_md = (LAB_DIR / "AUDIT_V3_SYNTHESIS.md").read_text(encoding="utf-8")
    for heading in [
        "## 1. Master Repository v3 Scorecard",
        "## 2. Complete Wave 15–23 Frontier Breakthrough Catalog",
        "## 3. Updated 8-Workload Executive Production Playbook (2027–2028)",
        "## 4. Top 10 Open Research Frontiers for 2028+",
        "### 3.1 Frontier Pre-Training",
        "### 3.2 Geo-Distributed WAN Training",
        "### 3.3 High-Throughput LLM Serving",
        "### 3.4 Long-Context / Ultra-Long",
        "### 3.5 Post-Training & RLVR",
        "### 3.6 Embodied / VLA Robotics",
        "### 3.7 Confidential TEE & Sovereign Cloud",
        "### 3.8 Scientific / Biomolecular AI & Formal Verification",
    ]:
        assert heading in synth_md, f"Missing required section in AUDIT_V3_SYNTHESIS.md: {heading}"

    all_45 = [slug for slugs in build_synthesis_v3.WAVE_15_23_DOMAINS.values() for slug in slugs]
    assert len(all_45) == 45
    for slug in all_45:
        assert slug in synth_md, f"Wave 15-23 frontier lab missing from AUDIT_V3_SYNTHESIS.md: {slug}"

    # 3. Check claim.json canonical v1 schema
    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "audit-v3-synthesis"
    assert len(claim["claims"]) >= 4
    assert any(c["verdict"] == "NOT_PROMISING" for c in claim["claims"])

    # 4. Check ledger exists & follows SCHEMA.md headings
    ledger_path = REPO_ROOT / "knowledge" / "ledgers" / "audit-v3-synthesis.md"
    assert ledger_path.exists(), "Missing knowledge/ledgers/audit-v3-synthesis.md"
    ltxt = ledger_path.read_text(encoding="utf-8")
    for req in [
        "## Pathway Verdict Summary",
        "## Reusable Verified Primitives",
        "## Structured Graveyard / Failure Reports",
    ]:
        assert req in ltxt, f"Ledger missing section: {req}"

    # 5. Verify Lean 4.36.0 proofs
    w24_thms, w24_sorries, w24_axioms = check_lean()
    total_lean_modules = t["lean_modules"] + 1
    total_lean_thms = t["lean_theorems"] + w24_thms
    assert w24_sorries == 0 and w24_axioms == 0
    assert total_lean_modules == 71
    assert total_lean_thms == 855

    # 6. Check zero stray ELF binaries
    check_no_elf_binaries()

    print("PASS: audit-v3-synthesis verification complete")
    print(f"  Committed labs:        {t['committed_labs']} (+1 Wave 24 = 109)")
    print(f"  Total repo lines:      {t['grand_total_repo_lines']:,} (code={t['code_lines']:,})")
    print(f"  Audit coverage:        {t['audit_sections_covered']}/{t['audit_sections_total']} (100.0%)")
    print(f"  Ledger pathways:       {t['ledger_total_pathways']} ({t['ledger_promising']} PROMISING, {t['ledger_mixed']} MIXED, {t['ledger_not_promising']} NOT PROMISING | {t['falsification_rate_pct']}% falsified)")
    print(f"  Graveyard / Primitives:{t['graveyard_entries']} graveyard | {t['reusable_primitives']} primitives")
    print(f"  Wave 15-23 catalog:    45/45 frontier labs verified in AUDIT_V3_SYNTHESIS.md")
    print(f"  Lean 4.36.0 corpus:    {total_lean_modules} modules, {total_lean_thms} theorems (0 sorry, 0 custom axioms)")


if __name__ == "__main__":
    main()
