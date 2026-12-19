"""Unit and integration tests for `verifier-wave-15-to-16`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = LAB_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from audit_w15_16 import (  # noqa: E402
    ALL_W15_16_LABS,
    analyze_lean_source,
    check_lean_file,
    resolve_lean_binary,
    run_wave_15_16_audit,
    scan_stray_elf_binaries,
    strip_lean_comments,
    validate_claim_json,
    validate_ledger,
)


def test_strip_lean_comments_line_and_nested_block() -> None:
    src = """
    -- sorry import Mathlib axiom fake
    /- outer comment
       /- nested sorry axiom fake2 -/
       still in comment: import Mathlib
    -/
    theorem real_thm : 1 + 1 = 2 := by decide
    def msg : String := "sorry is inside a string literal"
    """
    stripped = strip_lean_comments(src)
    assert "import Mathlib" not in stripped
    assert "axiom fake" not in stripped
    assert "theorem real_thm" in stripped
    assert '"sorry is inside a string literal"' in stripped


def test_analyze_lean_source_ignores_comments_and_catches_real_violations() -> None:
    clean_src = """
    /-! Zero sorry, zero import Mathlib, zero axiom -/
    -- sorry
    theorem ok1 : True := trivial
    lemma ok2 : 2 = 2 := rfl
    """
    clean = analyze_lean_source(clean_src)
    assert clean["theorem_count"] == 2
    assert clean["sorry_count"] == 0
    assert clean["mathlib_import_count"] == 0
    assert clean["custom_axiom_count"] == 0

    bad_src = """
    import Mathlib.Data.Nat.Basic
    axiom magic : False
    theorem bad_thm : False := by sorry
    """
    bad = analyze_lean_source(bad_src)
    assert bad["theorem_count"] == 1
    assert bad["sorry_count"] == 1
    assert bad["mathlib_import_count"] == 1
    assert bad["custom_axiom_count"] == 1


def test_validate_claim_json_positive_and_negative(tmp_path: Path) -> None:
    good = {
        "schema_version": "1.0",
        "lab": "demo-lab",
        "audit_section": "Sec 1.1",
        "verify_command": "python3 demo-lab/verify.py",
        "exactness_contract": "Exact parity",
        "claims": [
            {
                "id": "C1",
                "pathway": "Test pathway",
                "verdict": "PROMISING",
                "metric": "2.0x speedup",
                "regime": "CPU",
            }
        ],
    }
    p_good = tmp_path / "good.json"
    p_good.write_text(json.dumps(good), encoding="utf-8")
    res_good = validate_claim_json(p_good, "demo-lab")
    assert res_good["valid"] is True
    assert res_good["total_claims"] == 1
    assert res_good["verdict_counts"] == {"PROMISING": 1, "MIXED": 0, "NOT_PROMISING": 0}

    bad = dict(good)
    bad["schema_version"] = "2.0"
    bad["claims"] = [{"id": "C1", "pathway": "x", "verdict": "INVALID", "metric": "m", "regime": "r"}]
    p_bad = tmp_path / "bad.json"
    p_bad.write_text(json.dumps(bad), encoding="utf-8")
    res_bad = validate_claim_json(p_bad, "demo-lab")
    assert res_bad["valid"] is False
    assert len(res_bad["errors"]) >= 2


def test_scan_stray_elf_binaries_detects_elf_magic(tmp_path: Path) -> None:
    (tmp_path / "clean.txt").write_text("hello", encoding="utf-8")
    assert scan_stray_elf_binaries(tmp_path) == []

    sub = tmp_path / "bin"
    sub.mkdir()
    (sub / "stray").write_bytes(b"\x7fELF\x02\x01\x01\x00")
    found = scan_stray_elf_binaries(tmp_path)
    assert found == ["bin/stray"]


def test_full_wave_15_16_audit_passes_with_invariants(tmp_path: Path) -> None:
    out_json = tmp_path / "audit.json"
    report = run_wave_15_16_audit(repo_root=REPO_ROOT, output_json=out_json)
    assert report["all_passed"] is True
    assert out_json.is_file()

    s = report["summary"]
    assert s["labs_total"] == 10
    assert s["labs_passed"] == 10
    assert s["claim_json_valid"] == 10
    assert s["required_files_passed"] == 10
    assert s["ledgers_valid"] == 10
    assert s["lean_passed"] == 10
    assert s["total_stray_elf_binaries"] == 0
    assert s["total_lean_sorries"] == 0
    assert s["total_lean_mathlib_imports"] == 0
    assert s["total_lean_custom_axioms"] == 0

    v = s["claims_by_verdict"]
    assert v["PROMISING"] + v["MIXED"] + v["NOT_PROMISING"] == s["total_claims"]
    assert s["total_lean_theorems"] >= 101
    assert s["total_claims"] >= 67
    assert s["total_graveyard_entries"] >= 40

    w15 = report["wave_breakdown"]["wave_15"]
    w16 = report["wave_breakdown"]["wave_16"]
    assert w15["total_lean_theorems"] + w16["total_lean_theorems"] == s["total_lean_theorems"]
    assert w15["total_claims"] + w16["total_claims"] == s["total_claims"]
    assert w15["total_graveyard_entries"] + w16["total_graveyard_entries"] == s["total_graveyard_entries"]


def test_own_deliverables_and_lean4_proofs() -> None:
    lean_bin = resolve_lean_binary()
    own_lean = check_lean_file(LAB_DIR / "proofs.lean", lean_bin)
    assert own_lean["pass"] is True
    assert own_lean["theorem_count"] >= 6
    assert own_lean["sorry_count"] == 0
    assert own_lean["mathlib_import_count"] == 0
    assert own_lean["custom_axiom_count"] == 0

    own_claim = validate_claim_json(LAB_DIR / "claim.json", "verifier-wave-15-to-16")
    assert own_claim["valid"] is True

    own_ledger = validate_ledger(REPO_ROOT / "knowledge" / "ledgers" / "verifier-wave-15-to-16.md")
    assert own_ledger["valid"] is True

    assert scan_stray_elf_binaries(LAB_DIR) == []

    saved_audit = LAB_DIR / "wave_15_16_audit.json"
    assert saved_audit.is_file()
    data = json.loads(saved_audit.read_text(encoding="utf-8"))
    assert len(data["labs"]) == len(ALL_W15_16_LABS)
    assert [g["id"] for g in data["composition_guardrails"]] == ["C19", "C20", "C21", "C22"]
