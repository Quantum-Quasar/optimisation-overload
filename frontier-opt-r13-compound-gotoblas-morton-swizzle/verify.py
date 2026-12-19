#!/usr/bin/env python3
"""
Standalone verification suite for the Compounded Morton Z-Order + GotoBLAS 5-Loop GEPP
+ CuTe XOR Bank-Conflict-Free Swizzle GEMM Super-Kernel.
Checks:
  1. Pure Lean 4 Init proofs (no Mathlib, no sorry, no custom axioms, >= 14 theorems).
  2. Exact FP64 GEMM equivalence (< 1e-12) across all 4 variants for N = 128, 256.
  3. Exact Morton Z-order roundtrip bijection.
  4. Zero shared-memory bank conflicts for Compounded All-3 (vs 32-way unswizzled conflicts)
     and exact 32x SMEM stall cycle collapse.
  5. Monotonic ablation dominance: Compounded All-3 strictly beats Naive, +Morton, and
     +GotoBLAS on total stall cycles, TLB misses, and bank conflicts.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import time

from sim import run_gemm_ablation

LEAN_BIN = "/home/spark/.elan/bin/lean"
ROOT = pathlib.Path(__file__).resolve().parent


def check_lean_proofs() -> int:
    proofs_path = ROOT / "proofs.lean"
    src = proofs_path.read_text(encoding="utf-8")

    no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
    no_comments = re.sub(r"--.*", "", no_block)

    assert "import Mathlib" not in no_comments, "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", no_comments), "sorry forbidden"
    assert not re.search(r"\baxiom\b", no_comments), "custom axiom forbidden"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", no_comments, flags=re.M)
    assert len(theorems) >= 14, f"Expected >= 14 public theorems, found {len(theorems)}"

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

    for n in (128, 256):
        rows, morton_ok = run_gemm_ablation(n, seed=42 + n)
        assert morton_ok, f"Morton bijection failed at N={n}"
        naive, morton, goto, comp = rows

        for r in rows:
            assert r.max_abs_err < 1e-12, f"{r.variant} exceeded 1e-12 error: {r.max_abs_err}"

        # Zero bank conflicts & exact 32x SMEM stall collapse
        assert comp.bank_conflicts == 0, f"Expected 0 bank conflicts, got {comp.bank_conflicts}"
        assert naive.bank_conflicts > 0
        assert naive.smem_cycles == 32 * comp.smem_cycles

        # Strict compounded dominance over all individual ablations
        assert comp.total_stall_cycles < goto.total_stall_cycles < morton.total_stall_cycles < naive.total_stall_cycles
        assert comp.l2_misses <= goto.l2_misses < naive.l2_misses
        assert comp.tlb_misses < goto.tlb_misses < naive.tlb_misses
        assert comp.speedup_vs_naive > 20.0

        print(
            f"[PASS] N={n}: MaxErr={comp.max_abs_err:.2e} (<1e-12), BankConf=0 (32x SMEM cut), "
            f"L2Miss {naive.l2_misses}->{comp.l2_misses} ({naive.l2_misses / comp.l2_misses:.1f}x), "
            f"TLBMiss {naive.tlb_misses}->{comp.tlb_misses} ({naive.tlb_misses / comp.tlb_misses:.1f}x), "
            f"Compounded Speedup={comp.speedup_vs_naive:.2f}x"
        )

    print(f"[PASS] All verification gates passed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
