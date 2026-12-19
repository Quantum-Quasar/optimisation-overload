#!/usr/bin/env python3
"""Standalone verification suite for Montgomery REDC & Division-Free NTT Kernels.

Checks:
  1. Pure Lean 4 proofs (Init only, no Mathlib, no sorry, no custom axiom, >=12 theorems).
  2. Exact Montgomery REDC congruence, range bound < 2q, and exponentiation across edge cases.
  3. Bit-exact NTT polynomial multiplication agreement (0 mismatches vs naive % q NTT and
     O(N^2) schoolbook convolution) across N = 1024, 4096, 16384 and primes q = 998244353, 12289.
  4. Strictly 0 hardware integer divisions in the Montgomery NTT inner loop, plus wall-clock
     and hardware-cycle speedups.
  5. Graveyard failure modes (even modulus rejection, 32-bit overflow corruption).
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

    # 1. REDC edge cases
    for key, info in report["redc_edge_cases"].items():
        assert info["edge_cases_passed"] is True, f"REDC edge case failed for {key}"
        assert info["t_max_redc_lazy_lt_2q"] is True, f"REDC < 2q bound failed for {key}"
    print("[PASS] REDC edge-case audit passed for q=998244353 and q=12289 (range < 2q)")

    # 2. NTT benchmarks
    by_cfg = {(r["q"], r["N_fft"]): r for r in report["ntt_benchmarks"]}
    for row in report["ntt_benchmarks"]:
        assert row["mont_inner_divisions"] == 0, f"Non-zero divisions: {row}"
        assert row["naive_ntt_divisions"] > 0
        assert row["mismatches_vs_naive_ntt"] == 0
        if row["mismatches_vs_schoolbook"] is not None:
            assert row["mismatches_vs_schoolbook"] == 0
        assert row["hw_cycle_speedup_vs_naive_ntt_x"] > 3.5

    r4k = by_cfg[(998244353, 4096)]
    r16k = by_cfg[(998244353, 16384)]
    assert r4k["wall_speedup_vs_schoolbook_x"] > 2.0, (
        f"Expected wall speedup > 2.0 vs schoolbook at N=4096, got {r4k['wall_speedup_vs_schoolbook_x']}"
    )
    assert r16k["hw_cycle_speedup_vs_schoolbook_x"] > 600.0
    print(
        f"[PASS] NTT exactness & speedups: 0 mismatches across all configs, "
        f"0 inner divisions (eliminated {r16k['naive_ntt_divisions']} divs at N=16384), "
        f"N=16384 wall speedup={r16k['wall_speedup_vs_naive_ntt_x']}x vs naive NTT, "
        f"HW cycle speedup={r16k['hw_cycle_speedup_vs_naive_ntt_x']}x vs naive NTT / "
        f"{r16k['hw_cycle_speedup_vs_schoolbook_x']}x vs schoolbook"
    )

    # 3. Graveyard checks
    gy = report["graveyard"]
    assert gy["even_modulus_12288_rejected"] is True
    assert gy["no_2w_widening_corruption_rate"] > 0.95
    print(
        f"[PASS] Graveyard verified: even modulus rejected={gy['even_modulus_12288_rejected']}, "
        f"32-bit overflow corruption={gy['no_2w_widening_corruption_rate']*100:.1f}%"
    )

    print("ALL VERIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
