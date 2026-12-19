"""Pytest suite for the Round 5-13 Meta-Verifier & Full-Repository Auditor."""

import json
from pathlib import Path

import sim
import verify


def test_own_lean4_proofs_compile_pure_init() -> None:
    count = verify.verify_own_lean_proofs()
    assert count >= 14


def test_comment_stripper_ignores_comments_and_nested_blocks() -> None:
    sample = """
    -- sorry axiom import Mathlib
    /- outer comment
       /- nested comment with sorry and import Mathlib -/
       still in outer comment: axiom bad : False
    -/
    theorem ok : 1 + 1 = 2 := by decide
    """
    stripped = sim.strip_lean_comments(sample)
    assert "sorry" not in stripped
    assert "Mathlib" not in stripped
    assert "axiom" not in stripped
    assert "theorem ok" in stripped


def test_audit_lean_catches_real_sorry_axiom_mathlib(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.lean"
    bad_file.write_text(
        "import Mathlib\n"
        "axiom bad_ax : False\n"
        "theorem t1 : True := by sorry\n",
        encoding="utf-8",
    )
    res = sim.audit_lean_file(bad_file)
    assert res["sorry_count"] == 1
    assert res["axiom_count"] == 1
    assert res["mathlib_count"] == 1
    assert res["purity_defects"] == 3
    assert res["theorem_count"] == 1


def test_elf_binary_detector_catches_magic_header(tmp_path: Path) -> None:
    clean_file = tmp_path / "script.py"
    clean_file.write_text("print('hi')\n", encoding="utf-8")
    assert sim.find_elf_binaries(tmp_path) == []

    fake_elf = tmp_path / "stray_bin"
    fake_elf.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 16)
    found = sim.find_elf_binaries(tmp_path)
    assert found == ["stray_bin"]


def test_all_9_rounds_have_10_labs_total_90() -> None:
    report = sim.run_repository_audit(write_report=True)
    for r in range(5, 14):
        s = report["rounds_r5_to_r13"][f"R{r}"]
        assert s["lab_count"] == 10
        assert s["passing_labs"] == 10
    assert report["r5_to_r13_totals"]["lab_count"] == 90
    assert report["r5_to_r13_totals"]["passing_labs"] == 90


def test_zero_purity_defects_across_all_90_labs() -> None:
    report = sim.run_repository_audit(write_report=False)
    tot = report["r5_to_r13_totals"]
    assert tot["purity_defects"] == 0
    assert tot["missing_file_count"] == 0
    assert tot["min_theorems"] >= 10
    assert tot["total_theorems"] >= 900


def test_zero_stray_elfs_across_entire_repository() -> None:
    report = sim.run_repository_audit(write_report=False)
    inv = report["full_repo_inventory"]
    assert inv["repo_stray_elf_count"] == 0
    assert inv["total_purity_defects_all_labs"] == 0
    assert inv["frontier_r1_r13_labs"] == 130


def test_audit_report_json_schema() -> None:
    sim.run_repository_audit(write_report=True)
    assert sim.REPORT_PATH.exists()
    data = json.loads(sim.REPORT_PATH.read_text(encoding="utf-8"))
    for key in (
        "repo_root",
        "rounds_r5_to_r13",
        "r5_to_r13_totals",
        "full_repo_inventory",
        "labs_r5_to_r13",
    ):
        assert key in data
    assert len(data["rounds_r5_to_r13"]) == 9
    assert len(data["labs_r5_to_r13"]) == 90


def test_audit_determinism() -> None:
    r1 = sim.run_repository_audit(write_report=False)
    r2 = sim.run_repository_audit(write_report=False)
    assert r1 == r2
