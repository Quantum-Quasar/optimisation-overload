"""Unit and parity tests for `verifier-wave-17-to-19` (Wave 20).

Run with:
    python3 -m pytest verifier-wave-17-to-19/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = LAB_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from audit_w17_19 import (
    ALL_W17_19_LABS,
    audit_lean_file,
    resolve_lean_binary,
    run_wave_17_19_audit,
    scan_stray_elf_binaries,
    strip_lean_comments,
    validate_claim_json,
)


def test_strip_lean_comments_ignores_commented_sorry_and_mathlib() -> None:
    src = """
    -- import Mathlib
    /- nested /- sorry -/ axiom fake : Prop -/
    theorem real_thm : 1 + 1 = 2 := rfl
    """
    stripped = strip_lean_comments(src)
    assert "sorry" not in stripped
    assert "Mathlib" not in stripped
    assert "axiom" not in stripped
    assert "theorem real_thm" in stripped


def test_elf_scan_no_false_positive_on_self_speculative_path() -> None:
    target = REPO_ROOT / "self-speculative-layer-skipping"
    assert target.is_dir()
    assert scan_stray_elf_binaries(target) == []


def test_own_lean_proofs_compile_cleanly() -> None:
    lean_bin = resolve_lean_binary()
    res = audit_lean_file(LAB_DIR / "proofs.lean", lean_bin=lean_bin)
    assert res["compiled"]
    assert res["sorry_count"] == 0
    assert res["mathlib_count"] == 0
    assert res["axiom_count"] == 0
    assert res["theorem_count"] >= 6


def test_full_wave_17_19_audit_all_15_pass() -> None:
    report = run_wave_17_19_audit(repo_root=REPO_ROOT, write_json=False)
    gt = report["grand_totals"]
    assert report["all_passed"]
    assert gt["labs_total"] == len(ALL_W17_19_LABS) == 15
    assert gt["labs_passed"] == 15
    assert gt["stray_elf_total"] == 0
    assert gt["lean_sorry_total"] == 0
    assert gt["lean_mathlib_total"] == 0
    assert gt["lean_axiom_total"] == 0
    assert gt["lean_theorems_total"] == 138
    assert gt["claims_total"] == 95
    assert gt["PROMISING"] + gt["MIXED"] + gt["NOT_PROMISING"] == gt["claims_total"]
    assert gt["graveyard_total"] == 57


def test_saved_audit_json_and_own_claim_schema() -> None:
    audit_path = LAB_DIR / "wave_17_19_audit.json"
    assert audit_path.is_file()
    data = json.loads(audit_path.read_text(encoding="utf-8"))
    assert data["all_passed"] is True
    assert data["grand_totals"]["labs_passed"] == 15
    assert data["grand_totals"]["lean_theorems_total"] == 138

    claim_check = validate_claim_json(LAB_DIR / "claim.json", expected_lab="verifier-wave-17-to-19")
    assert claim_check["valid"], claim_check["errors"]
