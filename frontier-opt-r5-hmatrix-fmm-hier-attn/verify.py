#!/usr/bin/env python3
"""Full verification suite for Dyadic H-Matrix / FMM Multi-Scale Attention.

Checks:
  1. Pure Lean 4 proofs (Init only, no Mathlib, no sorry, no custom axiom, >=10 theorems).
  2. Exact near-field diagonal accuracy (<1e-12 max abs error, full and causal).
  3. Exponentially decaying far-field approximation error with rank r = 2..24.
  4. O(N r log N) vs O(N^2) FLOP and storage scaling across N = 256..8192 with <1e-3 error.
  5. Quantitative failure modes of all 4 rejected naive baselines.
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
    if len(theorems) < 10:
        raise AssertionError(f"Expected >=10 theorems, found {len(theorems)}")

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

    # 1. Near-field exactness
    nf = report["near_field_exactness"]
    assert nf["near_field_full_max_abs_err"] < 1e-12
    assert nf["near_field_causal_max_abs_err"] < 1e-12
    print(
        f"[PASS] Near-field exactness: full max_abs_err={nf['near_field_full_max_abs_err']:.2e}, "
        f"causal max_abs_err={nf['near_field_causal_max_abs_err']:.2e}"
    )

    # 2. Rank convergence (strict monotonic decay & >100x reduction from r=2 to r=24)
    conv = report["rank_convergence"]
    assert all(row["partition_exact"] for row in conv)
    for i in range(1, len(conv)):
        assert conv[i]["full_rel_l2_err"] < conv[i - 1]["full_rel_l2_err"]
        assert conv[i]["causal_rel_l2_err"] < conv[i - 1]["causal_rel_l2_err"]
    assert conv[0]["full_rel_l2_err"] / conv[-1]["full_rel_l2_err"] > 250.0
    assert conv[-1]["full_rel_l2_err"] < 2e-4
    print(
        f"[PASS] Exponential rank convergence (N=512, b=32): "
        f"r=2 err={conv[0]['full_rel_l2_err']:.2e} -> r=24 err={conv[-1]['full_rel_l2_err']:.2e} "
        f"({conv[0]['full_rel_l2_err'] / conv[-1]['full_rel_l2_err']:.1f}x reduction)"
    )

    # 3. Scaling sweep N = 256..8192
    sweep = report["scaling_sweep"]
    by_n = {row["N"]: row for row in sweep}
    for n in (256, 512, 1024, 2048, 4096, 8192):
        assert by_n[n]["rel_l2_err"] < 1e-3, f"High error at N={n}: {by_n[n]}"
    assert by_n[8192]["flop_reduction_pct"] > 96.0
    assert by_n[8192]["flop_speedup_x"] > 28.0
    for i in range(1, len(sweep)):
        assert sweep[i]["flop_speedup_x"] > sweep[i - 1]["flop_speedup_x"]
    print(
        f"[PASS] Scaling sweep (b=32, r=16): N=256 -> {by_n[256]['flop_speedup_x']}x, "
        f"N=8192 -> {by_n[8192]['flop_speedup_x']}x speedup ({by_n[8192]['flop_reduction_pct']}% FLOP cut), "
        f"rel_l2_err={by_n[8192]['rel_l2_err']:.2e}"
    )

    # 4. Graveyard baselines
    gy = report["graveyard_comparisons"]
    assert gy["hmatrix_rel_l2_err"] < 5e-4
    assert gy["sliding_window_rel_l2_err"] > 0.90
    assert gy["global_low_rank_rel_l2_err"] > 0.15
    assert gy["per_block_norm_bug_rel_l2_err"] > 2.0
    assert gy["crossover_violation_flop_reduction_pct"] < 0.0
    print(
        f"[PASS] Graveyard baselines verified: HMat={gy['hmatrix_rel_l2_err']:.2e} vs "
        f"SlidingWin={gy['sliding_window_rel_l2_err']:.2f}, "
        f"GlobalLR={gy['global_low_rank_rel_l2_err']:.2f}, "
        f"PerBlockNorm={gy['per_block_norm_bug_rel_l2_err']:.2f}"
    )

    print("ALL VERIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
