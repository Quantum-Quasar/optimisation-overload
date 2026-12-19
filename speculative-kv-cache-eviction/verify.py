#!/usr/bin/env python3
"""Deterministic verification entrypoint for `speculative-kv-cache-eviction` (Wave 17).

Checks:
1. Pure Lean 4 `Init` proofs (`proofs.lean`) via `$HOME/.elan/bin/lean` (0 sorry, 0 Mathlib, 0 axioms).
2. Exact rejection-sampling distribution preservation (`TVD(p_spec, p_target) < 1e-13`) across all policies and contexts.
3. Context sweep (16K..256K): Full-FP16+EAGLE-3 vs Independent Eviction vs Naive H2O vs SharedEvict-SpecKV vs Unguarded INT2.
4. All 4 `[NOT PROMISING]` graveyard `breaks_at` thresholds.
5. Runtime budget (<20s CPU).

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

from simulator import CONTEXT_LENGTHS, run_context_sweep, run_graveyard_sweeps


def verify_lean_proofs() -> None:
    """Compile proofs.lean and verify zero sorry, zero Mathlib, zero custom axioms, >= 6 theorems."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    src = proofs_path.read_text(encoding="utf-8")

    assert "import Mathlib" not in src, "proofs.lean must NOT import Mathlib"
    assert not re.search(r"\bsorry\b", src), "proofs.lean must contain ZERO sorry"
    assert not re.search(r"^\s*axiom\b", src, re.MULTILINE), "proofs.lean must contain ZERO custom axioms"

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

    # 2. Full 16K..256K context sweep
    sweep = run_context_sweep(context_lengths=CONTEXT_LENGTHS, seed=42, num_trials=24)

    max_rej_tvd = 0.0
    for ctx, pols in sweep.items():
        for name, res in pols.items():
            max_rej_tvd = max(max_rej_tvd, res.exact_rej_tvd)
            assert res.exact_rej_tvd < 1e-13, (
                f"Exact rejection-sampling parity violated for {name}@{ctx}: {res.exact_rej_tvd}"
            )
    print(f"[PASS] Exact rejection-sampling preservation: max TVD = {max_rej_tvd:.2e} (< 1e-13)")

    # 3. Verify SharedEvict-SpecKV (C1) across 16K..256K
    r64_full = sweep[65536]["full_fp16"]
    r64_shared = sweep[65536]["shared_evict"]
    r256_full = sweep[262144]["full_fp16"]
    r256_shared = sweep[262144]["shared_evict"]
    r256_indep = sweep[262144]["independent"]
    r256_naive = sweep[262144]["naive_h2o"]

    for ctx in CONTEXT_LENGTHS:
        rs = sweep[ctx]["shared_evict"]
        rf = sweep[ctx]["full_fp16"]
        assert rs.jaccard_draft_target == 1.0, f"Expected J=1.0 for SharedEvict@{ctx}"
        assert rs.needle_recall == 1.0, f"Expected 100% needle recall for SharedEvict@{ctx}"
        assert rs.sink_recall == 1.0, f"Expected 100% sink recall for SharedEvict@{ctx}"
        assert rs.score_pollution_displaced == 0, f"Expected 0 pollution for SharedEvict@{ctx}"
        assert rs.fits_single_h100, f"SharedEvict@{ctx} must fit single 80GB H100"
        assert rs.alpha >= rf.alpha - 0.02, (
            f"SharedEvict@{ctx} alpha={rs.alpha:.3f} drifted below Full-FP16 {rf.alpha:.3f}"
        )
        assert rs.latency.tok_per_s > rf.latency.tok_per_s, (
            f"SharedEvict@{ctx} tok/s ({rs.latency.tok_per_s:.1f}) must beat Full-FP16 ({rf.latency.tok_per_s:.1f})"
        )

    assert not r256_full.fits_single_h100, "Full-FP16@256K (80GB KV + 35GB weights) must exceed single H100"
    assert r256_shared.memory_savings_ratio > 100.0, (
        f"Expected >100x KV savings at 256K, got {r256_shared.memory_savings_ratio:.1f}x"
    )
    assert r256_shared.latency.tok_per_s > 2.4 * r256_full.latency.tok_per_s, (
        "SharedEvict-SpecKV@256K should beat Full-FP16+EAGLE-3 by >2.4x tok/s"
    )
    print(
        f"[PASS] C1 SharedEvict-SpecKV: "
        f"64K {r64_shared.latency.tok_per_s:.1f} vs {r64_full.latency.tok_per_s:.1f} tok/s "
        f"({r64_shared.memory_savings_ratio:.1f}x KV savings, alpha={r64_shared.alpha:.3f}); "
        f"256K {r256_shared.latency.tok_per_s:.1f} vs {r256_full.latency.tok_per_s:.1f} tok/s "
        f"({r256_shared.memory_savings_ratio:.1f}x KV savings, 100% needle, H100=True vs OOM)"
    )

    # 4. Verify all 4 graveyard `breaks_at` thresholds
    g = run_graveyard_sweeps(seed=42, num_trials=24)

    # G1 / C2: Independent draft/target eviction divergence
    assert g.indep_breaks_at_jaccard < 0.35, f"Unexpected G1 breaks_at J={g.indep_breaks_at_jaccard}"
    assert g.indep_speedup_at_break < 1.0, "G1 must trigger speedup inversion (<1.0x)"
    assert r256_indep.alpha < r256_indep.latency.alpha_star_same_kv, (
        "Independent eviction@256K must collapse below alpha*"
    )
    assert r256_indep.latency.speedup_vs_same_kv_ar < 1.0, (
        "Independent eviction@256K must suffer speedup inversion (<1.0x)"
    )
    print(
        f"[PASS] C2 Graveyard (Independent Eviction): breaks_at J <= {g.indep_breaks_at_jaccard:.3f} "
        f"(alpha={g.indep_alpha_at_break:.3f} < a*={g.indep_alpha_star:.3f}); "
        f"256K J={r256_indep.jaccard_draft_target:.3f}, alpha={r256_indep.alpha:.3f}, "
        f"spd={r256_indep.latency.speedup_vs_same_kv_ar:.2f}x"
    )

    # G2 / C3: Over-eviction below critical sink + needle + recent budget
    assert g.over_evict_breaks_at_pages == g.critical_pages - 1, (
        f"Expected exact pigeonhole break at {g.critical_pages - 1}, got {g.over_evict_breaks_at_pages}"
    )
    assert g.safe_budget_needle_recall == 1.0
    assert g.over_evict_needle_recall_at_break < 1.0
    print(
        f"[PASS] C3 Graveyard (Over-Eviction): breaks_at B = {g.over_evict_breaks_at_pages} pages "
        f"({g.over_evict_breaks_at_tokens} tok) < B_crit = {g.critical_pages} pages "
        f"({g.critical_tokens} tok), needle recall drops 100.0% -> {g.over_evict_needle_recall_at_break*100:.1f}%, "
        f"oracle TVD={g.over_evict_oracle_tvd_at_break:.3f}"
    )

    # G3 / C4: Acceptance-rate speedup inversion (Unguarded INT2 KIVI)
    assert g.unguarded_int2_64k_alpha < g.unguarded_int2_64k_alpha_star
    assert g.unguarded_int2_64k_speedup_same_kv < 1.0
    assert g.unguarded_int2_256k_speedup_same_kv < 1.0
    print(
        f"[PASS] C4 Graveyard (Speedup Inversion / Unguarded INT2): breaks_at alpha < a* = "
        f"{g.inversion_breaks_at_alpha:.3f}; 64K alpha={g.unguarded_int2_64k_alpha:.3f} "
        f"({g.unguarded_int2_64k_speedup_same_kv:.2f}x), 256K alpha={g.unguarded_int2_256k_alpha:.3f} "
        f"({g.unguarded_int2_256k_speedup_same_kv:.2f}x)"
    )

    # G4 / C5: Naive H2O rejected-branch score pollution
    assert g.naive_h2o_64k_displaced > 30
    assert g.naive_h2o_64k_needle_recall < 0.25
    assert r256_naive.latency.speedup_vs_same_kv_ar < 1.0
    print(
        f"[PASS] C5 Graveyard (Naive H2O Score Pollution): breaks_at >= {g.pollution_breaks_at_steps} "
        f"decode steps; 64K displaced={g.naive_h2o_64k_displaced}, needle={g.naive_h2o_64k_needle_recall*100:.1f}%, "
        f"alpha={g.naive_h2o_64k_alpha:.3f}, 256K spd={r256_naive.latency.speedup_vs_same_kv_ar:.2f}x"
    )

    elapsed = time.perf_counter() - t_start
    assert elapsed < 20.0, f"verify.py exceeded 20s budget: {elapsed:.2f}s"
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s (<20s budget).")


if __name__ == "__main__":
    verify_all_claims()
