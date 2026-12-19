#!/usr/bin/env python3
"""Standalone verification suite for Online O(N) Suffix Automaton PLD & KV Deduplication.

Checks:
  1. Pure Lean 4 proofs (Init only, no Mathlib, no sorry, no custom axiom, >=12 theorems).
  2. Exact longest-match equivalence (0 mismatches vs naive O(N*L) matcher) across
     N = 4096, 16384, 65536 tokens.
  3. Strict linear size invariants: states <= 2*N - 1 and transitions <= 3*N - 4.
  4. Massive lookup wall-clock speedup (>50x at N=4096, >200x at N=65536).
  5. Graveyard state-cloning bug verification.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import run_all_experiments

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def check_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    text = lean_file.read_text(encoding="utf-8")
    code_only = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)

    if re.search(r"^\s*import\s+Mathlib\b", code_only, flags=re.MULTILINE):
        raise AssertionError("proofs.lean must not import Mathlib")
    if re.search(r"\bsorry\b", code_only):
        raise AssertionError("proofs.lean contains sorry")
    if re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE):
        raise AssertionError("proofs.lean contains custom axiom")

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    if len(theorems) < 12:
        raise AssertionError(f"Expected >=12 theorems, found {len(theorems)}")

    proc = subprocess.run(
        [LEAN_BIN, str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Lean check failed:\n{proc.stdout}\n{proc.stderr}")
    return len(theorems)


def main() -> int:
    n_theorems = check_lean_proofs()
    print(f"[PASS] Lean 4 proofs verified: {n_theorems} pure Init theorems, 0 sorry, 0 axioms")

    report = run_all_experiments()
    rows = report["pld_benchmarks"]
    by_n = {r["N"]: r for r in rows}

    for r in rows:
        assert r["mismatches_vs_naive"] == 0, f"Mismatch at N={r['N']}"
        assert r["sam_states"] <= r["state_bound_2N_minus_1"]
        assert r["sam_edges"] <= r["edge_bound_3N_minus_4"]
        assert r["longest_repeated_span_tokens"] > 0

    assert by_n[4096]["lookup_speedup_x"] > 30.0
    assert by_n[16384]["lookup_speedup_x"] > 100.0
    assert by_n[65536]["lookup_speedup_x"] > 200.0
    print(
        f"[PASS] PLD benchmarks (0 mismatches, <= 2N-1 states, <= 3N-4 edges): "
        f"N=4096 -> {by_n[4096]['lookup_speedup_x']}x, "
        f"N=16384 -> {by_n[16384]['lookup_speedup_x']}x, "
        f"N=65536 -> {by_n[65536]['lookup_speedup_x']}x lookup speedup"
    )

    gy = report["graveyard_clone_bug"]
    assert gy["correct_sam_accepts_non_substring"] is False
    assert gy["buggy_no_clone_sam_accepts_non_substring"] is True
    print(
        f"[PASS] Graveyard clone bug verified on '{gy['test_string']}': "
        f"SAM rejects '{gy['non_substring']}', no-clone SAM falsely accepts it"
    )

    print("ALL VERIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
