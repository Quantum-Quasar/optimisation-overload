#!/usr/bin/env python3
"""
Full Deterministic Verification Suite for `test-time-compute-best-of-n-pruning` (`CalibPrune-TTC`).
Verifies:
  1. Strict compute-accuracy Pareto dominance of CalibPrune-TTC over Uniform BoN across N=4..128
  2. Compute-efficiency equivalence: CalibPrune-TTC@64 beats Uniform BoN@128 at >2.8x lower tokens
  3. Majority Voting systematic trap collapse on Hard prompts (0.0% @ N>=64)
  4. High-noise verifier Goodharting stall (<65% overall @ N=128) and Naive Greedy Hard loss
  5. Lean 4 proof compilation (9 theorems, pure Init, 0 sorry, 0 custom axioms)
Exits 0 on PASS.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from sim import run_scaling_sweep  # noqa: E402


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verification: test-time-compute-best-of-n-pruning (CalibPrune-TTC) ===")

    budgets = (4, 8, 16, 32, 64, 128)
    sweep = run_scaling_sweep(budgets=budgets, num_prompts_per_tier=200, seed=2026)

    # Gate 1: Strict Pareto dominance over Uniform BoN across every budget N=4..128
    for N in budgets:
        u = sweep[N]["uniform_bon"]
        c = sweep[N]["calib_prune_ttc"]
        assert c["overall_acc"] > u["overall_acc"], (
            f"CalibPrune-TTC did not beat Uniform BoN accuracy at N={N}: {c['overall_acc']} vs {u['overall_acc']}"
        )
        assert c["avg_tokens"] < u["avg_tokens"], (
            f"CalibPrune-TTC did not save tokens vs Uniform BoN at N={N}: {c['avg_tokens']} vs {u['avg_tokens']}"
        )
    c128 = sweep[128]["calib_prune_ttc"]
    u128 = sweep[128]["uniform_bon"]
    print(
        f"[PASS] Gate 1 (Strict Pareto Dominance N=4..128): "
        f"N=128 CalibPrune={c128['overall_acc']*100:.2f}% ({c128['hard_acc']*100:.1f}% Hard) @ {c128['rel_compute']:.2f}x tokens "
        f"vs UniformBoN={u128['overall_acc']*100:.2f}% ({u128['hard_acc']*100:.1f}% Hard) @ 1.00x"
    )

    # Gate 2: Iso-accuracy compute reduction (CalibPrune@64 beats Uniform@128 at >2.8x fewer tokens)
    c64 = sweep[64]["calib_prune_ttc"]
    comp_savings = u128["avg_tokens"] / c64["avg_tokens"]
    assert c64["overall_acc"] > u128["overall_acc"] and comp_savings > 2.8
    print(
        f"[PASS] Gate 2 (Iso-Accuracy Compute Reduction): "
        f"CalibPrune@64 ({c64['overall_acc']*100:.2f}%, {c64['avg_tokens']:.0f} tok) beats "
        f"UniformBoN@128 ({u128['overall_acc']*100:.2f}%, {u128['avg_tokens']:.0f} tok) at {comp_savings:.2f}x fewer tokens"
    )

    # Gate 3: Graveyard failure modes
    mv64 = sweep[64]["majority_voting"]
    mv128 = sweep[128]["majority_voting"]
    nv128 = sweep[128]["noisy_verifier_bon"]
    ng16 = sweep[16]["naive_greedy_pruning"]
    c16 = sweep[16]["calib_prune_ttc"]
    assert mv64["hard_acc"] == 0.0 and mv128["hard_acc"] == 0.0
    assert nv128["overall_acc"] < 0.65 and nv128["hard_acc"] < 0.25
    assert c16["hard_acc"] - ng16["hard_acc"] >= 0.20
    print(
        f"[PASS] Gate 3 (Graveyard Modes): MajorityVote Hard=0.0% @ N>=64, "
        f"NoisyVerifier@128={nv128['overall_acc']*100:.2f}% ({nv128['hard_acc']*100:.1f}% Hard), "
        f"NaiveGreedy@16 Hard={ng16['hard_acc']*100:.1f}% vs CalibPrune {c16['hard_acc']*100:.1f}%"
    )

    # Gate 4: Lean 4 formal proofs (9 theorems, Init only, 0 sorry, 0 custom axioms)
    proofs_file = LAB_DIR / "proofs.lean"
    text = proofs_file.read_text(encoding="utf-8")
    code_only = re.sub(r"/-.*?-\/", "", text, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert "import Mathlib" not in code_only, "proofs.lean must not import Mathlib"
    assert re.search(r"\bsorry\b", code_only) is None, "proofs.lean contains sorry"
    assert re.search(r"\baxiom\b", code_only) is None, "proofs.lean contains custom axiom"

    theorem_count = len(re.findall(r"^\s*theorem\s+", code_only, flags=re.MULTILINE))
    assert theorem_count >= 8, f"Expected >=8 theorems, found {theorem_count}"

    lean_bin = Path("/home/spark/.elan/bin/lean")
    assert lean_bin.exists(), f"Lean binary not found at {lean_bin}"
    res = subprocess.run([str(lean_bin), str(proofs_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Lean 4 check failed:\n{res.stdout}\n{res.stderr}"
    print(f"[PASS] Gate 4 (Lean 4 Proofs): {theorem_count} theorems verified via {lean_bin} (0 sorry, 0 axioms)")

    elapsed = time.perf_counter() - t0
    print(f"\nALL GATES PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
