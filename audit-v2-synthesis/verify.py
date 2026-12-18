#!/usr/bin/env python3
"""Deterministic verification script for audit-v2-synthesis (Wave 14).

Checks:
1. Live recomputation parity of build_synthesis.build_stats() vs repo_stats.json.
2. Exact 58-lab count, 25/25 (100%) audit section coverage, 20 existing Lean 4
   modules with 0 sorry / 0 custom axioms, and 34/34 novel algorithms verified.
3. AUDIT_V2_SYNTHESIS.md completeness (all 4 required sections & all 34 algos).
4. Canonical claim.json schema and ledger format compliance.
5. Lean 4.36.0 compilation of audit-v2-synthesis/proofs.lean (0 sorry, 0 axioms).
6. Zero stray ELF binaries inside audit-v2-synthesis/.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
sys.path.insert(0, str(LAB_DIR))

import build_synthesis  # noqa: E402


def check_lean() -> tuple[int, int, int]:
    lean_path = LAB_DIR / "proofs.lean"
    assert lean_path.exists(), "Missing audit-v2-synthesis/proofs.lean"
    info = build_synthesis.parse_lean_file(lean_path)
    assert info["theorems"] >= 5, f"Expected >=5 Lean theorems, got {info['theorems']}"
    assert info["sorries"] == 0, f"Found {info['sorries']} sorry in proofs.lean"
    assert info["axioms"] == 0, f"Found {info['axioms']} custom axioms in proofs.lean"

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proc = subprocess.run(
        [lean_bin, str(lean_path)],
        capture_output=True,
        text=True,
        timeout=20,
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
    t0 = time.perf_counter()

    # 1. Recompute stats live and verify exact parity with repo_stats.json
    stats_path = LAB_DIR / "repo_stats.json"
    assert stats_path.exists(), "Missing audit-v2-synthesis/repo_stats.json"
    saved = json.loads(stats_path.read_text(encoding="utf-8"))
    live = build_synthesis.build_stats()
    assert saved["totals"] == live["totals"], "repo_stats.json totals drifted from live scan"

    t = live["totals"]
    assert t["committed_labs"] == 58, f"Expected 58 committed labs, got {t['committed_labs']}"
    assert t["audit_sections_covered"] == t["audit_sections_total"] == 25, (
        f"Expected 25/25 audit sections, got {t['audit_sections_covered']}/{t['audit_sections_total']}"
    )
    assert t["lean_modules"] == 20, f"Expected 20 prior Lean 4 modules, got {t['lean_modules']}"
    assert t["lean_sorries"] == 0, f"Prior Lean 4 modules have {t['lean_sorries']} sorry"
    assert t["lean_axioms"] == 0, f"Prior Lean 4 modules have {t['lean_axioms']} custom axioms"
    assert t["novel_algorithms_verified_in_repo"] == t["novel_algorithms_cataloged"] == 34, (
        "Not all 34 novel algorithms verified in repo"
    )
    assert t["ledger_promising"] + t["ledger_mixed"] + t["ledger_not_promising"] == t["ledger_total_pathways"]

    # 2. Check AUDIT_V2_SYNTHESIS.md completeness
    synth_md = (LAB_DIR / "AUDIT_V2_SYNTHESIS.md").read_text(encoding="utf-8")
    for heading in [
        "## 1. Master Scorecard",
        "## 2. Catalog of All 34 Novel Research-Grade Algorithms",
        "## 3. Executive Production Playbook by Workload",
        "## 4. Top 10 Open Research Frontiers",
    ]:
        assert heading in synth_md, f"Missing required section in AUDIT_V2_SYNTHESIS.md: {heading}"
    for algo in live["novel_algorithms"]:
        assert algo["name"] in synth_md, f"Novel algorithm missing from AUDIT_V2_SYNTHESIS.md: {algo['name']}"

    # 3. Check claim.json canonical v1 schema
    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "audit-v2-synthesis"
    assert len(claim["claims"]) >= 4

    # 4. Check ledger exists & follows SCHEMA.md headings
    ledger_path = REPO_ROOT / "knowledge" / "ledgers" / "audit-v2-synthesis.md"
    assert ledger_path.exists(), "Missing knowledge/ledgers/audit-v2-synthesis.md"
    ltxt = ledger_path.read_text(encoding="utf-8")
    for req in [
        "## Pathway Verdict Summary",
        "## Reusable Verified Primitives",
        "## Structured Graveyard / Failure Reports",
    ]:
        assert req in ltxt, f"Ledger missing section: {req}"

    # 5. Verify Lean 4 proofs
    w14_thms, w14_sorries, w14_axioms = check_lean()
    total_lean_modules = t["lean_modules"] + 1
    total_lean_thms = t["lean_theorems"] + w14_thms

    # 6. Check no ELF binaries
    check_no_elf_binaries()

    dt = time.perf_counter() - t0
    print("PASS: audit-v2-synthesis verification complete")
    print(f"  Committed labs:        {t['committed_labs']} (+1 Wave 14 = 59)")
    print(f"  Audit coverage:        {t['audit_sections_covered']}/{t['audit_sections_total']} (100.0%)")
    print(f"  Ledger pathways:       {t['ledger_total_pathways']} ({t['ledger_promising']} PROMISING, {t['ledger_mixed']} MIXED, {t['ledger_not_promising']} NOT PROMISING)")
    print(f"  Novel algorithms:      {t['novel_algorithms_verified_in_repo']}/34 verified in repo & AUDIT_V2_SYNTHESIS.md")
    print(f"  Lean 4.36.0 corpus:    {total_lean_modules} modules, {total_lean_thms} theorems (0 sorry, 0 custom axioms)")
    print(f"  Elapsed:               {dt:.2f}s")


if __name__ == "__main__":
    main()
