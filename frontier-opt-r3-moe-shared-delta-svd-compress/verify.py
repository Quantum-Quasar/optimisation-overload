#!/usr/bin/env python3
"""Full verification suite for SharedBase-DeltaSVD MoE factorization.

Checks:
  1. Pure Lean 4 proofs (Init only, no Mathlib, no sorry, no custom axiom, >=10 theorems).
  2. Exact algebraic equivalence (<1e-12 max abs error) for both unit-sum softmax
     and non-unit sigmoid routing gates.
  3. FLOP, active decode HBM bandwidth, and parameter compression sweeps across
     k in {2,4,6,8}, E in {8,16,32,64}, and rank r, plus crossover violation regime.
  4. Correlated-expert SVD approximation quality vs naive independent SVD and
     arbitrary first-expert base.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import (
    dense_moe_flops,
    factored_moe_flops,
    flop_crossover_max_rank,
    run_all_experiments,
)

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

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", text, flags=re.MULTILINE)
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

    # 1. Exact algebraic equivalence
    eq = report["exact_equivalence"]
    assert eq["softmax_max_abs_err"] < 1e-12, f"Softmax max abs err too high: {eq}"
    assert eq["softmax_rel_l2_err"] < 1e-12, f"Softmax rel L2 err too high: {eq}"
    assert eq["sigmoid_scaled_max_abs_err"] < 1e-12, f"Sigmoid scaled err too high: {eq}"
    # Verify graveyard #1: dropping gate-sum scaling on non-unit gates fails catastrophically
    assert eq["sigmoid_unscaled_bug_rel_l2_err"] > 0.5, (
        f"Expected unscaled sigmoid bug rel L2 err > 0.5, got {eq['sigmoid_unscaled_bug_rel_l2_err']}"
    )
    print(
        f"[PASS] Exact algebraic equivalence: softmax max_abs_err={eq['softmax_max_abs_err']:.2e}, "
        f"sigmoid_scaled max_abs_err={eq['sigmoid_scaled_max_abs_err']:.2e}"
    )

    # 2. Scaling sweep & crossover checks
    sweep = report["scaling_sweep"]
    by_cfg = {(row["E"], row["k"], row["r"]): row for row in sweep}

    # Check 3x-6x+ parameter compression and strong FLOP/HBM savings
    r_16_4_256 = by_cfg[(16, 4, 256)]
    assert r_16_4_256["flop_reduction_pct"] == 62.5
    assert r_16_4_256["hbm_bw_savings_pct"] == 62.5
    assert 5.0 <= r_16_4_256["param_compression_x"] <= 6.0

    r_64_8_256 = by_cfg[(64, 8, 256)]
    assert r_64_8_256["flop_reduction_pct"] == 75.0
    assert r_64_8_256["flop_speedup"] == 4.0
    assert r_64_8_256["param_compression_x"] > 7.0

    # Check graveyard #2: crossover violation regime increases FLOPs
    r_viol = by_cfg[(16, 2, 1280)]
    assert r_viol["r"] > r_viol["flop_crossover_rmax"]
    assert r_viol["flop_reduction_pct"] < 0.0
    assert factored_moe_flops(2, 1280, 4096, 4096) > dense_moe_flops(2, 4096, 4096)
    assert flop_crossover_max_rank(2, 4096, 4096) == 1024.0
    print(
        f"[PASS] Scaling sweep: E=16,k=4,r=256 -> {r_16_4_256['flop_reduction_pct']}% FLOP/HBM cut, "
        f"{r_16_4_256['param_compression_x']}x compression; "
        f"E=64,k=8,r=256 -> {r_64_8_256['flop_reduction_pct']}% FLOP/HBM cut, "
        f"{r_64_8_256['param_compression_x']}x compression"
    )

    # 3. Correlated-expert SVD approximation checks
    svd_rows = {row["rank"]: row for row in report["svd_approximation"]}
    r16 = svd_rows[16]
    assert r16["shared_mean_frob_err"] < 0.10
    assert r16["shared_mean_cos_sim"] > 0.995
    # Verify graveyard #3: naive independent SVD fails badly (>0.80 Frobenius error)
    assert r16["naive_ind_frob_err"] > 0.80
    assert r16["naive_ind_cos_sim"] < 0.60
    # Verify graveyard #4: first-expert base has ~1.87x higher Frobenius error at r=16
    assert r16["first_base_frob_err"] > 1.5 * r16["shared_mean_frob_err"]
    print(
        f"[PASS] SVD approximation (r=16, 5.333x compression): "
        f"SharedBase-DeltaSVD frob_err={r16['shared_mean_frob_err']}, cos={r16['shared_mean_cos_sim']} "
        f"vs Naive Ind SVD frob_err={r16['naive_ind_frob_err']}, cos={r16['naive_ind_cos_sim']}"
    )

    print("ALL VERIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
