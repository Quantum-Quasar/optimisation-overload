"""Pytest suite for verifier-wave-33-to-36-final-audit (Wave 36, Lab 5)."""

from __future__ import annotations

import pathlib

from sim import (
    LAB_DIR,
    WAVES_33_35,
    analyze_lean_source,
    audit_full_repo,
    audit_waves_33_35,
    count_stray_elfs,
    strip_lean_comments,
)
from verify import verify_own_lean


def test_own_lean4_proofs_compile_cleanly():
    n_thms = verify_own_lean()
    assert n_thms == 11


def test_comment_stripper_ignores_docstrings_and_catches_real_violations():
    clean_src = "/- Zero sorry, zero axiom, no import Mathlib -/\n-- no sorry here\ntheorem ok : 1 = 1 := rfl\n"
    stripped = strip_lean_comments(clean_src)
    assert "sorry" not in stripped
    assert "axiom" not in stripped
    assert "Mathlib" not in stripped

    dirty_src = "import Mathlib\naxiom bad : False\ntheorem cheat : False := by sorry\n"
    stripped_dirty = strip_lean_comments(dirty_src)
    assert "sorry" in stripped_dirty
    assert "axiom" in stripped_dirty
    assert "import Mathlib" in stripped_dirty


def test_elf_detector_catches_elf_magic_and_ignores_text(tmp_path: pathlib.Path):
    txt = tmp_path / "readme.txt"
    txt.write_text("hello world", encoding="utf-8")
    assert count_stray_elfs(tmp_path) == 0

    fake_elf = tmp_path / "a.out"
    fake_elf.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 16)
    assert count_stray_elfs(tmp_path) == 1


def test_waves_33_35_registry_structure():
    assert len(WAVES_33_35["Wave 33"]) == 5
    assert len(WAVES_33_35["Wave 34"]) == 5
    assert len(WAVES_33_35["Wave 35"]) == 4
    all_labs = [l for labs in WAVES_33_35.values() for l in labs]
    assert len(all_labs) == len(set(all_labs)) == 14


def test_waves_33_35_live_lean_and_purity_audit():
    results = audit_waves_33_35(run_lean=True, max_workers=4)
    assert len(results) == 14
    assert all(r.passed for r in results), [r.lab for r in results if not r.passed]
    assert sum(r.theorem_count for r in results) == 145
    assert sum(r.sorry_count for r in results) == 0
    assert sum(r.mathlib_count for r in results) == 0
    assert sum(r.axiom_count for r in results) == 0
    assert sum(r.stray_elfs for r in results) == 0


def test_full_repo_static_integrity_zero_violations():
    repo = audit_full_repo()
    assert repo.total_labs_with_lean >= 125
    assert repo.total_theorems >= 1200
    assert repo.total_sorry == 0
    assert repo.total_mathlib == 0
    assert repo.total_axioms == 0
    assert repo.total_stray_elfs == 0


def test_own_directory_has_zero_stray_elfs_and_clean_lean():
    th, so, ml, ax = analyze_lean_source(LAB_DIR / "proofs.lean")
    assert th >= 8 and so == 0 and ml == 0 and ax == 0
    assert count_stray_elfs(LAB_DIR) == 0
