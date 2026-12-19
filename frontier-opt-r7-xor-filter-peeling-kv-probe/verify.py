#!/usr/bin/env python3
"""
Verification suite for Graf-Lemire Xor Filters (3-Hypergraph Peeling Construction).
Checks:
  1. Pure Lean 4 Init proofs (no Mathlib, no sorry, no custom axioms, >=10 theorems).
  2. 0% false negatives for both Xor8 and Xor16 across 50,000 KV-prefix keys.
  3. Empirical FPR < 2^{-8} (Xor8) and < 2^{-16} (Xor16).
  4. Strict memory dominance (~14.7% reduction vs optimal Bloom filter) and
     strictly 3 memory accesses vs k=8 / k=16 Bloom probes.
  5. Clean PeelingFailureError detection below the 1.222 orientability threshold.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import run_benchmark

LEAN_BIN = "/home/spark/.elan/bin/lean"
ROOT = pathlib.Path(__file__).resolve().parent


def check_lean_proofs() -> int:
    proofs_path = ROOT / "proofs.lean"
    src = proofs_path.read_text(encoding="utf-8")

    # Strip block and line comments before checking forbidden constructs
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
    no_comments = re.sub(r"--.*", "", no_block)

    assert "import Mathlib" not in no_comments, "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", no_comments), "sorry forbidden"
    assert not re.search(r"\baxiom\b", no_comments), "custom axiom forbidden"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", no_comments, flags=re.M)
    assert len(theorems) >= 10, f"Expected >=10 theorems, found {len(theorems)}"

    res = subprocess.run(
        [LEAN_BIN, str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"Lean compilation failed:\n{res.stdout}\n{res.stderr}")
    return len(theorems)


def main() -> None:
    t0 = time.perf_counter()

    n_thms = check_lean_proofs()
    print(f"[PASS] Lean 4 proofs verified ({n_thms} public Init theorems, 0 sorry, 0 custom axioms)")

    rows, sub_thresh_failed = run_benchmark()
    assert len(rows) == 2, "Expected Xor8 and Xor16 benchmark rows"
    r8, r16 = rows

    # Zero false negatives
    assert r8.xor_fn_rate == 0.0, f"Xor8 had false negatives: {r8.xor_fn_rate}"
    assert r16.xor_fn_rate == 0.0, f"Xor16 had false negatives: {r16.xor_fn_rate}"

    # Exact FPR bounds (< 2^{-8} and < 2^{-16})
    assert r8.xor_fpr < 2.0 ** (-8), f"Xor8 FPR {r8.xor_fpr:.6f} >= 2^-8"
    assert r16.xor_fpr < 2.0 ** (-16), f"Xor16 FPR {r16.xor_fpr:.6f} >= 2^-16"

    # Memory savings (~14.7% lower than Bloom's 1.44*k)
    assert r8.memory_savings_pct > 14.0, f"Xor8 memory savings too low: {r8.memory_savings_pct:.2f}%"
    assert r16.memory_savings_pct > 14.0, f"Xor16 memory savings too low: {r16.memory_savings_pct:.2f}%"

    # Always 3 memory accesses vs k=8 and k=16
    assert r8.xor_probes_pos == 3 and r8.bloom_probes_pos == 8
    assert r16.xor_probes_pos == 3 and r16.bloom_probes_pos == 16

    # Sub-threshold peeling failure cleanly detected
    assert sub_thresh_failed, "Expected PeelingFailureError at load_factor=1.10 < 1.222"

    print(
        f"[PASS] Xor8:  {r8.xor_bits_per_key:.3f} vs {r8.bloom_bits_per_key:.3f} b/k "
        f"({r8.memory_savings_pct:.2f}% mem saved), FN=0.0%, FPR={r8.xor_fpr:.6f} < 2^-8, "
        f"probes=3 vs {r8.bloom_probes_pos}"
    )
    print(
        f"[PASS] Xor16: {r16.xor_bits_per_key:.3f} vs {r16.bloom_bits_per_key:.3f} b/k "
        f"({r16.memory_savings_pct:.2f}% mem saved), FN=0.0%, FPR={r16.xor_fpr:.6f} < 2^-16, "
        f"probes=3 vs {r16.bloom_probes_pos}"
    )
    print(f"[PASS] Sub-threshold 3-hypergraph peeling cliff (c/n=1.10 < 1.222) cleanly detected")
    print(f"[PASS] All verification gates passed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
