"""Pytest suite for `verifier-wave-25-to-28` (Wave 29).

Run with:
    python3 -m pytest verifier-wave-25-to-28/test_verifier_w25_28.py -v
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
    ALL_W25_28_LABS,
    META_VERIFIER_LABS,
    WAVE_MAP,
    audit_lean_file,
    resolve_lean_binary,
    run_wave_25_28_audit,
    scan_stray_elf_binaries,
    strip_lean_comments,
    validate_nested_meta_report,
)


def test_comment_stripping_prevents_false_positives() -> None:
    sample = """
    -- import Mathlib
    /- outer /- nested sorry -/ axiom bogus : Prop -/
    theorem clean_thm : 3 + 4 = 7 := rfl
    """
    stripped = strip_lean_comments(sample)
    assert "sorry" not in stripped
    assert "Mathlib" not in stripped
    assert "axiom" not in stripped
    assert "theorem clean_thm" in stripped


def test_filename_stripped_elf_scan_no_false_positives() -> None:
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


def test_wave_partition_has_20_unique_labs() -> None:
    assert len(WAVE_MAP) == 4
    for wn, labs in WAVE_MAP.items():
        assert len(labs) == 5, f"{wn} should have 5 labs"
    assert len(ALL_W25_28_LABS) == 20
    assert len(set(ALL_W25_28_LABS)) == 20
    assert "verifier-wave-20-to-24" in META_VERIFIER_LABS


def test_nested_meta_verifier_report_validation() -> None:
    res = validate_nested_meta_report(REPO_ROOT / "verifier-wave-20-to-24")
    assert res["mode"] == "audit_report_json"
    assert res["passed"] is True
    assert res["returncode"] == 0


def test_live_lean_and_hygiene_sweep_all_20_labs() -> None:
    report = run_wave_25_28_audit(repo_root=REPO_ROOT, write_json=False, run_verify_scripts=False)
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
    assert gt["lean_theorems_total"] == 217


def test_audit_report_json_integrity_and_conservation() -> None:
    report_path = LAB_DIR / "audit_report.json"
    assert report_path.is_file()
    data = json.loads(report_path.read_text(encoding="utf-8"))
    gt = data["grand_totals"]
    ws = data["wave_summaries"]
    assert data["all_passed"] is True
    assert gt["labs_passed"] == 20
    assert gt["verify_passed"] == 20
    assert sum(w["lean_theorems_total"] for w in ws.values()) == gt["lean_theorems_total"] == 217
    assert sum(r["lean"]["theorem_count"] for r in data["labs"]) == gt["lean_theorems_total"]
    assert all(r["passed"] and r["verify"]["passed"] and r["lean"]["compiled"] for r in data["labs"])
