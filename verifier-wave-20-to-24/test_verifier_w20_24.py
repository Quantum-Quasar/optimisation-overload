"""Pytest suite for `verifier-wave-20-to-24` (Wave 25).

Run with:
    python3 -m pytest verifier-wave-20-to-24/test_verifier_w20_24.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from audit import (
    ALL_W20_24_LABS,
    WAVE_MAP,
    audit_lean_file,
    resolve_lean_binary,
    run_wave_20_24_audit,
    scan_stray_elf_binaries,
    strip_lean_comments,
)


def test_comment_stripping_prevents_false_positives() -> None:
    sample = """
    -- import Mathlib
    /- block comment with /- nested sorry -/ and axiom foo : Prop -/
    theorem clean_thm : 2 + 2 = 4 := rfl
    """
    stripped = strip_lean_comments(sample)
    assert "sorry" not in stripped
    assert "Mathlib" not in stripped
    assert "axiom" not in stripped
    assert "theorem clean_thm" in stripped


def test_filename_stripped_elf_scan_no_false_positives() -> None:
    # Verify own directory and a path with 'elf' substring if present both return 0 false positives
    assert scan_stray_elf_binaries(LAB_DIR) == []
    self_spec = REPO_ROOT / "self-speculative-layer-skipping"
    if self_spec.is_dir():
        assert scan_stray_elf_binaries(self_spec) == []


def test_own_lean_proofs_pure_init_and_compile() -> None:
    lean_bin = resolve_lean_binary()
    res = audit_lean_file(LAB_DIR / "proofs.lean", lean_bin=lean_bin)
    assert res["compiled"] is True
    assert res["sorry_count"] == 0
    assert res["mathlib_count"] == 0
    assert res["axiom_count"] == 0
    assert res["theorem_count"] >= 8


def test_wave_partition_has_25_unique_labs() -> None:
    assert len(WAVE_MAP) == 5
    for wn, labs in WAVE_MAP.items():
        assert len(labs) == 5, f"{wn} should have 5 labs"
    assert len(ALL_W20_24_LABS) == 25
    assert len(set(ALL_W20_24_LABS)) == 25


def test_live_lean_and_hygiene_sweep_all_25_labs() -> None:
    # Fast live sweep of Lean 4 compilation + doc + ELF checks across all 25 labs
    report = run_wave_20_24_audit(repo_root=REPO_ROOT, write_json=False, run_verify_scripts=False)
    gt = report["grand_totals"]
    assert report["all_passed"] is True
    assert gt["labs_total"] == 25
    assert gt["labs_passed"] == 25
    assert gt["lean_passed"] == 25
    assert gt["readme_present"] == 25
    assert gt["graveyard_present"] == 25
    assert gt["lean_sorry_total"] == 0
    assert gt["lean_mathlib_total"] == 0
    assert gt["lean_axiom_total"] == 0
    assert gt["stray_elf_total"] == 0
    assert gt["lean_theorems_total"] == 245


def test_audit_report_json_integrity_and_conservation() -> None:
    report_path = LAB_DIR / "audit_report.json"
    assert report_path.is_file()
    data = json.loads(report_path.read_text(encoding="utf-8"))
    gt = data["grand_totals"]
    ws = data["wave_summaries"]
    assert data["all_passed"] is True
    assert gt["labs_passed"] == 25
    assert gt["verify_passed"] == 25
    assert sum(w["lean_theorems_total"] for w in ws.values()) == gt["lean_theorems_total"] == 245
    assert sum(r["lean"]["theorem_count"] for r in data["labs"]) == gt["lean_theorems_total"]
    assert all(r["passed"] and r["verify"]["passed"] and r["lean"]["compiled"] for r in data["labs"])


def test_required_verifier_docs_present() -> None:
    assert (LAB_DIR / "README.md").is_file()
    assert (LAB_DIR / "graveyard.md").is_file()
    gy_text = (LAB_DIR / "graveyard.md").read_text(encoding="utf-8")
    assert gy_text.count("`breaks_at`") >= 3
