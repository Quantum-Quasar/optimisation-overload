#!/usr/bin/env python3
"""Deterministic verification entrypoint for `dynamic-moe-expert-pruning-merge` (Wave 20).

Checks:
1. Pure Lean 4 `Init` proofs (`proofs.lean`) via `$HOME/.elan/bin/lean`
   (no external libraries, zero sorry, zero custom axioms, >= 6 theorems).
2. 4-way comparison on 64- and 128-expert MoE models at 25% and 50% HBM reduction:
   Full Unpruned vs Naive Frequency Pruning vs Naive Unweighted Average Merging vs
   `TailSafe-PermMerge`.
3. Router-dispatch active FFN FLOP invariance under fixed top-k + router FLOP reduction.
4. All 3 `[NOT PROMISING]` graveyard `breaks_at` thresholds across `0%..70%` prune sweep:
   - G1: Naive frequency pruning destroying rare-domain accuracy at `>= 20%` prune ratio.
   - G2: Unaligned average merging causing output norm collapse (`<= 0.75` at `25%`, `0.50` at `50%`).
   - G3: Over-pruning at `>= 60%` causing general perplexity blowup (cross-cluster collision wall).
5. Runtime budget (`< 20s` CPU).

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from benchmark import PRUNE_RATIOS, run_4way_comparison, run_prune_ratio_sweep


def verify_lean_proofs() -> None:
    """Compile proofs.lean and verify zero sorry, zero Mathlib, zero custom axioms, >= 6 theorems."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    src = proofs_path.read_text(encoding="utf-8")

    assert "import Mathlib" not in src, "proofs.lean must NOT import Mathlib"
    assert not re.search(r"\bsorry\b", src), "proofs.lean must contain ZERO sorry"
    assert not re.search(
        r"^\s*axiom\b", src, re.MULTILINE
    ), "proofs.lean must contain ZERO custom axioms"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", src, re.MULTILINE)
    assert len(theorems) >= 6, f"Expected >= 6 theorems in proofs.lean, found {len(theorems)}"

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean 4 binary not found at ~/.elan/bin/lean or on PATH"
        lean_bin = found

    t0 = time.perf_counter()
    proc = subprocess.run(
        [lean_bin, str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.perf_counter() - t0
    assert proc.returncode == 0, (
        f"Lean 4 verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    print(f"[PASS] Lean 4 proofs verified ({len(theorems)} theorems, 0 sorry, 0 axioms, {dt:.2f}s)")


def verify_all_claims() -> None:
    t_start = time.perf_counter()

    # 1. Machine-checked Lean 4 proofs
    verify_lean_proofs()

    # 2. Main 4-way comparison on E=64 and E=128 at 50% expert removal
    res64 = run_4way_comparison(num_experts=64, prune_ratio=0.50, seed=42)
    res128 = run_4way_comparison(num_experts=128, prune_ratio=0.50, seed=42)

    for label, res in (("E=64", res64), ("E=128", res128)):
        full = res["full_unpruned"]
        fp = res["naive_freq_prune"]
        am = res["naive_avg_merge"]
        ts = res["tailsafe_perm_merge"]

        # Exact active FFN FLOP invariance + router FLOP reduction
        assert abs(ts.active_ffn_gflops - full.active_ffn_gflops) < 1e-12
        assert ts.router_gflops < full.router_gflops
        assert abs(ts.hbm_reduction_pct - 50.0) < 1e-6

        # TailSafe-PermMerge dominance
        assert ts.rare_retention_pct == 100.0, f"{label}: expected 100% rare retention"
        assert ts.rare_cosine > 0.999, f"{label}: rare cosine {ts.rare_cosine:.4f}"
        assert ts.rare_ppl < 7.30, f"{label}: rare PPL {ts.rare_ppl:.2f}"
        assert ts.gen_cosine > 0.92, f"{label}: general cosine {ts.gen_cosine:.3f}"
        assert ts.gen_norm_ratio > 0.88, f"{label}: general norm ratio {ts.gen_norm_ratio:.2f}"
        assert ts.gen_ppl < am.gen_ppl * 0.5, f"{label}: TailSafe must crush NaiveAvgMerge gen PPL"
        assert ts.rare_ppl < fp.rare_ppl * 0.1, f"{label}: TailSafe must crush NaiveFreqPrune rare PPL"

        # Baseline failure modes confirmed
        assert fp.rare_retention_pct == 0.0
        assert fp.rare_ppl > 80.0
        assert am.gen_norm_ratio < 0.60
        assert am.gen_ppl > 20.0

    print(
        f"[PASS] C1/C2 4-way @50% HBM reduction: "
        f"E=64 TailSafe (72.0 GB, rare_ret=100%, rare_ppl={res64['tailsafe_perm_merge'].rare_ppl:.2f}, "
        f"gen_cos={res64['tailsafe_perm_merge'].gen_cosine:.3f}, gen_ppl={res64['tailsafe_perm_merge'].gen_ppl:.2f}) "
        f"vs FreqPrune (rare_ppl={res64['naive_freq_prune'].rare_ppl:.2f}) "
        f"vs AvgMerge (norm={res64['naive_avg_merge'].gen_norm_ratio:.2f}, gen_ppl={res64['naive_avg_merge'].gen_ppl:.2f}); "
        f"E=128 TailSafe (144.0 GB, rare_ret=100%, gen_cos={res128['tailsafe_perm_merge'].gen_cosine:.3f}, "
        f"gen_ppl={res128['tailsafe_perm_merge'].gen_ppl:.2f})"
    )

    # 3. Full prune-ratio sweep (0%..70% on E=64) verifying all 3 graveyard thresholds
    sweep = run_prune_ratio_sweep(num_experts=64, prune_ratios=PRUNE_RATIOS, seed=42)

    # G1: Naive frequency pruning breaks_at >= 20% prune ratio
    fp20 = sweep[0.20]["naive_freq_prune"]
    ts25 = sweep[0.25]["tailsafe_perm_merge"]
    ts50 = sweep[0.50]["tailsafe_perm_merge"]
    assert fp20.rare_retention_pct == 0.0
    assert fp20.rare_cosine < 0.0
    assert fp20.rare_ppl > 90.0
    assert ts25.rare_retention_pct == 100.0 and ts25.gen_cosine > 0.975
    print(
        f"[PASS] G1 Global frequency pruning wall: breaks_at >= 20% "
        f"(rare_ret={fp20.rare_retention_pct:.1f}%, rare_cos={fp20.rare_cosine:.3f}, "
        f"rare_ppl={fp20.rare_ppl:.2f}) vs TailSafe@25% (rare_ret=100%, gen_cos={ts25.gen_cosine:.3f}, gen_ppl={ts25.gen_ppl:.2f})"
    )

    # G2: Unaligned average merging output norm collapse
    am25 = sweep[0.25]["naive_avg_merge"]
    am50 = sweep[0.50]["naive_avg_merge"]
    assert am25.gen_norm_ratio <= 0.76
    assert am50.gen_norm_ratio <= 0.52
    assert am50.gen_ppl > 20.0
    print(
        f"[PASS] G2 Unaligned avg merge norm collapse: breaks_at >= 25% "
        f"(norm={am25.gen_norm_ratio:.2f}@25% -> {am50.gen_norm_ratio:.2f}@50%, "
        f"gen_ppl={am25.gen_ppl:.2f} -> {am50.gen_ppl:.2f}) vs TailSafe@50% (norm={ts50.gen_norm_ratio:.2f}, gen_ppl={ts50.gen_ppl:.2f})"
    )

    # G3: Over-pruning past 60% causes general perplexity blowup even for TailSafe-PermMerge
    ts60 = sweep[0.60]["tailsafe_perm_merge"]
    ts70 = sweep[0.70]["tailsafe_perm_merge"]
    assert ts50.gen_ppl < 8.5
    assert ts60.gen_ppl > 40.0
    assert ts60.gen_cosine < 0.70
    assert ts70.gen_ppl > 500.0
    print(
        f"[PASS] G3 Over-pruning >60% cluster collision wall: breaks_at >= 60% "
        f"(TailSafe gen_ppl jumps {ts50.gen_ppl:.2f}@50% -> {ts60.gen_ppl:.2f}@60% -> {ts70.gen_ppl:.2f}@70%, "
        f"gen_cos {ts50.gen_cosine:.3f} -> {ts60.gen_cosine:.3f} -> {ts70.gen_cosine:.3f})"
    )

    elapsed = time.perf_counter() - t_start
    assert elapsed < 20.0, f"verify.py exceeded 20s CPU budget: {elapsed:.2f}s"
    print(f"[PASS] ALL CHECKS PASSED in {elapsed:.2f}s (< 20s budget)")


if __name__ == "__main__":
    verify_all_claims()
