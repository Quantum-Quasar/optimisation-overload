"""
Full verification suite for verifier-wave-33-to-36-final-audit (Wave 36, Lab 5).
Verifies:
  1. Own Lean 4 meta-verification proofs (proofs.lean: >=8 pure Init theorems,
     0 sorry, 0 Mathlib, 0 custom axioms).
  2. Live Lean 4 compilation + purity + file completeness + zero stray ELFs
     for all 14 completed labs across Waves 33-35.
  3. Full repository-wide static integrity audit (0 sorry, 0 Mathlib, 0 axioms,
     0 stray ELFs across all labs with proofs.lean).
Exits 0 on PASS.
"""

from __future__ import annotations

import pathlib
import sys
import time

from sim import (
    LAB_DIR,
    analyze_lean_source,
    audit_full_repo,
    audit_waves_33_35,
    compile_lean_file,
    count_stray_elfs,
)


def verify_own_lean() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    th, so, ml, ax = analyze_lean_source(proofs_path)
    assert so == 0, f"Own proofs.lean contains {so} sorry(s)"
    assert ml == 0, f"Own proofs.lean contains {ml} Mathlib import(s)"
    assert ax == 0, f"Own proofs.lean contains {ax} custom axiom(s)"
    assert th >= 8, f"Expected >=8 theorems in own proofs.lean, got {th}"
    ok, _ = compile_lean_file(proofs_path)
    assert ok, "Own proofs.lean failed Lean 4 compilation"
    assert count_stray_elfs(LAB_DIR) == 0, "Found stray ELF binary in own lab directory"
    return th


def main() -> int:
    t0 = time.perf_counter()
    own_thms = verify_own_lean()

    w_results = audit_waves_33_35(run_lean=True, max_workers=4)
    assert len(w_results) == 14, f"Expected 14 Wave 33-35 labs, got {len(w_results)}"
    failed = [r.lab for r in w_results if not r.passed]
    assert not failed, f"Failed Wave 33-35 labs: {failed}"

    w_thms = sum(r.theorem_count for r in w_results)
    w_tests = sum(r.test_functions for r in w_results)
    assert w_thms == 145, f"Expected 145 Wave 33-35 theorems, got {w_thms}"

    repo = audit_full_repo()
    assert repo.total_labs_with_lean >= 125, f"Unexpectedly low repo lab count: {repo.total_labs_with_lean}"
    assert repo.total_theorems >= 1200, f"Unexpectedly low repo theorem count: {repo.total_theorems}"
    assert repo.total_sorry == 0, f"Repository-wide sorry count non-zero: {repo.total_sorry}"
    assert repo.total_mathlib == 0, f"Repository-wide Mathlib import count non-zero: {repo.total_mathlib}"
    assert repo.total_axioms == 0, f"Repository-wide custom axiom count non-zero: {repo.total_axioms}"
    assert repo.total_stray_elfs == 0, f"Repository-wide stray ELF count non-zero: {repo.total_stray_elfs}"

    dt = time.perf_counter() - t0
    print(f"[PASS] Own Lean 4 meta-proofs: {own_thms} pure Init theorems (0 sorry, 0 Mathlib, 0 axioms)")
    print(
        f"[PASS] Waves 33-35 live audit: {len(w_results)}/{len(w_results)} PASS | "
        f"{w_thms} Lean 4 theorems | {w_tests} pytest tests | 0 violations | 0 stray ELFs"
    )
    print(
        f"[PASS] Full repo static integrity: {repo.total_labs_with_lean} labs | "
        f"{repo.total_theorems} total Lean 4 theorems | "
        f"{repo.total_test_functions} pytest tests | 0 sorry / 0 Mathlib / 0 axioms / 0 ELFs"
    )
    print(f"[PASS] All verifier-wave-33-to-36-final-audit checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
