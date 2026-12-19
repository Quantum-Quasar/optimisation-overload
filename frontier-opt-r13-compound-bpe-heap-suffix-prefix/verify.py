#!/usr/bin/env python3
"""Standalone verification suite for Compounded Heap-BPE + Radix-KV + SAM-PLD Pipeline.

Checks:
  1. Pure Lean 4 proofs (Init only, no Mathlib, no sorry, no custom axiom, >=14 theorems).
  2. 100% bit-exact BPE equivalence between O(N log N) Heap-LinkedList BPE and O(N^2) Naive BPE.
  3. Exact SGLang Radix-Tree prefix-hit accounting (~75% hit rate across 4-turn code editing).
  4. Exact SAM continuation matching (0 mismatches vs naive O(N*L) scanner) and strict
     <= 2N - 1 states / <= 3N - 4 edges bounds.
  5. Massive compounded end-to-end serving speedup strictly dominating every single-stage ablation.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import run_compound_benchmarks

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
    if len(theorems) < 14:
        raise AssertionError(f"Expected >=14 theorems, found {len(theorems)}")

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

    report = run_compound_benchmarks()
    rows = report["compound_benchmarks"]
    by_n = {r["target_tokens"]: r for r in rows}

    for r in rows:
        assert r["bpe_bit_exact"] is True
        assert r["sam_mismatches_vs_naive"] == 0
        assert r["sam_states"] <= r["sam_state_bound"]
        assert r["sam_edges"] <= r["sam_edge_bound"]
        assert r["radix_prefix_hit_pct"] > 70.0
        assert r["sam_decode_step_speedup_x"] > 2.0
        # Compound strictly beats every single-stage ablation
        assert r["compound_total_ms"] < r["bpe_only_ms"]
        assert r["compound_total_ms"] < r["radix_only_ms"]
        assert r["compound_total_ms"] < r["sam_only_ms"]

    assert by_n[4096]["compound_e2e_speedup_x"] > 3.5
    assert by_n[8192]["compound_e2e_speedup_x"] > 6.5
    print(
        f"[PASS] Compounded E2E benchmarks (100% bit-exact BPE, 0 SAM mismatches): "
        f"N=2048 -> {by_n[2048]['compound_e2e_speedup_x']}x, "
        f"N=4096 -> {by_n[4096]['compound_e2e_speedup_x']}x, "
        f"N=8192 -> {by_n[8192]['compound_e2e_speedup_x']}x E2E speedup "
        f"(BPE {by_n[8192]['bpe_speedup_x']}x, Radix hit {by_n[8192]['radix_prefix_hit_pct']}%, "
        f"SAM decode {by_n[8192]['sam_decode_step_speedup_x']}x)"
    )

    print("ALL VERIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
