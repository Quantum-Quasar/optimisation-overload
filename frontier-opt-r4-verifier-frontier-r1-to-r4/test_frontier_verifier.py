"""Pytest suite for `frontier-opt-r4-verifier-frontier-r1-to-r4`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    audit_lean_file_live,
    discover_frontier_r1_to_r3_labs,
    resolve_lean_binary,
    run_frontier_audit,
    scan_repo_wide_integrity,
    scan_stray_elf_binaries,
    strip_lean_comments,
)


def test_comment_stripping_handles_nested_blocks() -> None:
    """Nested block and line comments mentioning forbidden tokens must be stripped."""
    src = """
    -- zero sorry, zero import Mathlib, zero axiom
    /- outer
       /- inner sorry axiom bad : False -/
       import Mathlib
    -/
    theorem ok_thm : 2 + 2 = 4 := by decide
    """
    stripped = strip_lean_comments(src)
    assert "sorry" not in stripped
    assert "Mathlib" not in stripped
    assert "axiom" not in stripped
    assert "theorem ok_thm" in stripped


def test_elf_scan_ignores_filename_substring(tmp_path: Path) -> None:
    """A text file whose filename contains 'elf' must not trigger a false positive."""
    clean = tmp_path / "self-elf-report.md"
    clean.write_text("ELF mentioned in markdown prose\n", encoding="utf-8")
    assert scan_stray_elf_binaries(tmp_path) == []
    assert scan_stray_elf_binaries(LAB_DIR) == []


def test_own_lean_proofs_compile_and_have_at_least_10_theorems() -> None:
    """Own proofs.lean must compile with Lean 4, have >=10 theorems, and 0 forbidden tokens."""
    lean_bin = resolve_lean_binary()
    res = audit_lean_file_live(LAB_DIR / "proofs.lean", lean_bin=lean_bin)
    assert res["compiled"] is True, res["stderr"]
    assert res["theorem_count"] >= 10
    assert res["sorry_count"] == 0
    assert res["mathlib_count"] == 0
    assert res["axiom_count"] == 0


def test_discovers_exactly_30_frontier_r1_to_r3_labs() -> None:
    """Discovery must find exactly 10 labs in each of Round 1, Round 2, and Round 3."""
    rounds = discover_frontier_r1_to_r3_labs(REPO_ROOT)
    assert len(rounds["round_1"]) == 10
    assert len(rounds["round_2"]) == 10
    assert len(rounds["round_3"]) == 10
    all_labs = rounds["round_1"] + rounds["round_2"] + rounds["round_3"]
    assert len(all_labs) == 30
    assert len(set(all_labs)) == 30


def test_repo_wide_integrity_clean() -> None:
    """Repo-wide read-only scan must find >=165 clean labs, 0 sorry/Mathlib/axiom, 0 ELFs."""
    rw = scan_repo_wide_integrity(REPO_ROOT)
    assert rw["all_repo_clean"] is True, rw["issues"]
    assert rw["repo_labs_with_lean"] >= 165
    assert rw["repo_labs_clean"] == rw["repo_labs_with_lean"]
    assert rw["repo_sorry_total"] == 0
    assert rw["repo_mathlib_total"] == 0
    assert rw["repo_axiom_total"] == 0
    assert rw["repo_stray_elf_total"] == 0
    assert rw["repo_lean_theorems_total"] >= 1750


def test_frontier_phase1_live_lean_all_30_pass() -> None:
    """Live Lean 4 compilation + docs + zero-ELF sweep passes across all 30 Frontier R1-R3 labs."""
    report = run_frontier_audit(repo_root=REPO_ROOT, write_json=False, run_verify_scripts=False)
    ft = report["frontier_totals"]
    assert ft["labs_total"] == 30
    assert ft["labs_passed"] == 30
    assert ft["lean_passed"] == 30
    assert ft["lean_sorry_total"] == 0
    assert ft["lean_mathlib_total"] == 0
    assert ft["lean_axiom_total"] == 0
    assert ft["stray_elf_total"] == 0
    assert ft["lean_theorems_total"] == 383


def test_frontier_audit_summary_json_integrity() -> None:
    """Persisted frontier_audit_summary.json must satisfy schema, 30/30 pass, and conservation."""
    path = LAB_DIR / "frontier_audit_summary.json"
    assert path.is_file(), "frontier_audit_summary.json missing; run sim.py or verify.py first"
    data = json.loads(path.read_text(encoding="utf-8"))
    ft = data["frontier_totals"]
    rs = data["round_summaries"]
    rw = data["repo_wide_summary"]

    assert data["all_passed"] is True
    assert ft["labs_total"] == 30
    assert ft["labs_passed"] == 30
    assert ft["verify_passed"] == 30
    assert ft["lean_theorems_total"] == sum(v["lean_theorems_total"] for v in rs.values())
    assert ft["lean_theorems_total"] == sum(r["lean"]["theorem_count"] for r in data["labs"])
    assert rw["all_repo_clean"] is True
    assert len(data["labs"]) == 30
