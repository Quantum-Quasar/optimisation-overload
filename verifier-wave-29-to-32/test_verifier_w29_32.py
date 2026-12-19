"""Pytest suite for `verifier-wave-29-to-32` (Wave 33).

Verifies audit helper correctness, comment-stripping immunity, filename-stripped ELF
hygiene, own Lean 4 proof compilation, nested meta-verifier report validation, and
live Wave 29-32 audit report integrity.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from audit import (  # noqa: E402
    ALL_W29_32_LABS,
    WAVE_MAP,
    audit_lean_file,
    resolve_lean_binary,
    run_wave_29_32_audit,
    scan_stray_elf_binaries,
    strip_lean_comments,
    validate_nested_meta_report,
)


def test_comment_stripping_prevents_false_positives() -> None:
    """Line and nested block comments mentioning sorry/Mathlib/axiom must be stripped."""
    src = """
    -- zero sorry, zero import Mathlib, zero axiom
    /- outer block comment
       /- nested comment with sorry and axiom bad : False -/
       import Mathlib
    -/
    theorem clean_thm : 1 + 1 = 2 := by decide
    """
    stripped = strip_lean_comments(src)
    assert "sorry" not in stripped
    assert "Mathlib" not in stripped
    assert "axiom" not in stripped
    assert "theorem clean_thm" in stripped


def test_filename_stripped_elf_scan_no_false_positives(tmp_path: Path) -> None:
    """A text file whose name contains 'elf' must NOT be flagged; real ELF magic MUST be flagged."""
    benign = tmp_path / "self-speculative-elf-notes.txt"
    benign.write_text("plain text mentioning ELF in prose\n", encoding="utf-8")
    assert scan_stray_elf_binaries(tmp_path) == []

    fake_elf = tmp_path / "stray_binary.bin"
    fake_elf.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
    flagged = scan_stray_elf_binaries(tmp_path)
    assert str(fake_elf) in flagged
    assert str(benign) not in flagged


def test_own_lean_proofs_pure_init_and_compile() -> None:
    """Own proofs.lean must compile with Lean 4, have >=8 theorems, and 0 forbidden tokens."""
    lean_bin = resolve_lean_binary()
    res = audit_lean_file(LAB_DIR / "proofs.lean", lean_bin=lean_bin)
    assert res["compiled"] is True, res["stderr"]
    assert res["theorem_count"] >= 8
    assert res["sorry_count"] == 0
    assert res["mathlib_count"] == 0
    assert res["axiom_count"] == 0


def test_wave_partition_has_20_unique_labs() -> None:
    """Wave map must partition exactly 20 unique Wave 29-32 labs (5 per wave)."""
    assert len(WAVE_MAP) == 4
    for wave_name, labs in WAVE_MAP.items():
        assert len(labs) == 5, f"{wave_name} should have 5 labs"
    assert len(ALL_W29_32_LABS) == 20
    assert len(set(ALL_W29_32_LABS)) == 20


def test_nested_meta_verifier_report_validation() -> None:
    """Nested meta-verifier `verifier-wave-25-to-28` must have a valid passing audit_report.json."""
    res = validate_nested_meta_report(REPO_ROOT / "verifier-wave-25-to-28")
    assert res["exists"] is True
    assert res["passed"] is True
    assert res["mode"] == "audit_report_json"


def test_live_lean_and_hygiene_sweep_all_20_labs() -> None:
    """Live Phase 1 sweep (Lean 4 compilation, docs, zero-ELF) passes across all 20 labs."""
    report = run_wave_29_32_audit(
        repo_root=REPO_ROOT,
        write_json=False,
        run_verify_scripts=False,
    )
    gt = report["grand_totals"]
    assert report["all_passed"] is True
    assert gt["labs_total"] == 20
    assert gt["labs_passed"] == 20
    assert gt["lean_passed"] == 20
    assert gt["readme_present"] == 20
    assert gt["graveyard_present"] == 20
    assert gt["lean_sorry_total"] == 0
    assert gt["lean_mathlib_total"] == 0
    assert gt["lean_axiom_total"] == 0
    assert gt["stray_elf_total"] == 0
    assert gt["lean_theorems_total"] == 210


def test_audit_report_json_integrity_and_conservation() -> None:
    """Persisted audit_report.json must satisfy schema, 20/20 pass, and theorem conservation."""
    report_path = LAB_DIR / "audit_report.json"
    assert report_path.is_file(), "audit_report.json missing; run audit.py or verify.py first"
    data = json.loads(report_path.read_text(encoding="utf-8"))
    gt = data["grand_totals"]
    ws = data["wave_summaries"]

    assert data["all_passed"] is True
    assert gt["labs_total"] == 20
    assert gt["labs_passed"] == 20
    assert gt["verify_passed"] == 20
    assert gt["lean_theorems_total"] == sum(w["lean_theorems_total"] for w in ws.values())
    assert gt["lean_theorems_total"] == sum(r["lean"]["theorem_count"] for r in data["labs"])
    assert len(data["labs"]) == 20
