#!/usr/bin/env python3
"""Deterministic verification entrypoint for `self-speculative-layer-skipping` (Wave 19).

Checks:
1. Pure Lean 4 `Init` proofs (`proofs.lean`) via `$HOME/.elan/bin/lean` (0 sorry, 0 Mathlib, 0 axioms).
2. Exact rejection-sampling distribution preservation (`TVD(p_spec, p_target) < 1e-13`) across all policies and batch sizes.
3. Batch-size sweep (B=1..256): AR baseline vs Naive Uniform Skip vs EAGLE-3 vs Static SensSkip vs Novel SensSkip-KVSync.
4. Zero-extra-weight HBM concurrency advantage (2.0x max batch on single 80GB H100 vs EAGLE-3).
5. All 3 `[NOT PROMISING]` graveyard `breaks_at` thresholds.
6. Runtime budget (<20s CPU).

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

from model_roofline import Llama70BHWConfig
from simulator import BATCH_SIZES, run_batch_sweep, run_graveyard_sweeps


def verify_lean_proofs() -> None:
    """Compile proofs.lean and verify zero sorry, zero Mathlib, zero custom axioms, >= 6 theorems."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    src = proofs_path.read_text(encoding="utf-8")

    assert not re.search(r"^\s*import\s+Mathlib\b", src, re.MULTILINE), "proofs.lean must NOT import Mathlib"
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
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
    dt = time.perf_counter() - t0
    assert proc.returncode == 0, f"Lean 4 failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    print(f"[PASS] Lean 4 proofs verified ({len(theorems)} theorems, 0 sorry, 0 axioms, {dt:.2f}s)")


def verify_all_claims() -> None:
    t_start = time.perf_counter()

    # 1. Lean 4 proofs
    verify_lean_proofs()

    # 2. Batch sweep + exact rejection-sampling parity
    hw = Llama70BHWConfig()
    sweep = run_batch_sweep(batch_sizes=BATCH_SIZES, seed=42)

    max_rej_tvd = 0.0
    for b, pols in sweep.items():
        for name, res in pols.items():
            max_rej_tvd = max(max_rej_tvd, res.exact_rej_tvd)
            assert res.exact_rej_tvd < 1e-13, (
                f"Exact rejection-sampling parity violated for {name}@B={b}: {res.exact_rej_tvd}"
            )
    print(f"[PASS] Exact rejection-sampling preservation: max TVD = {max_rej_tvd:.2e} (< 1e-13)")

    # 3. Verify SensSkip-KVSync (C1) across all batch sizes and HBM headroom
    max_b_self = hw.max_batch_size(0.0)
    max_b_eagle = hw.max_batch_size(hw.eagle3_draft_weights_gb)
    assert max_b_self == 12 and max_b_eagle == 6, (
        f"Unexpected H100 80GB 4K max batch: self={max_b_self}, eagle3={max_b_eagle}"
    )

    r_b1_sens = sweep[1]["sens_kvsync"]
    r_b1_naive = sweep[1]["naive_uniform"]
    r_b1_eagle = sweep[1]["eagle3"]
    r_b128_sens = sweep[128]["sens_kvsync"]
    r_b128_stat = sweep[128]["static_sens"]
    r_b256_sens = sweep[256]["sens_kvsync"]
    r_b256_stat = sweep[256]["static_sens"]

    assert r_b1_sens.extra_weights_gb == 0.0
    assert r_b1_sens.missing_kv_layers_per_tok == 0
    assert r_b1_sens.kv_drift_tvd_32steps == 0.0
    assert r_b1_sens.speedup_vs_ar > 1.60, f"Expected >1.60x at B=1, got {r_b1_sens.speedup_vs_ar:.2f}x"
    assert r_b1_sens.speedup_vs_ar > 3.5 * r_b1_naive.speedup_vs_ar

    for b in BATCH_SIZES:
        rs = sweep[b]["sens_kvsync"]
        assert rs.speedup_vs_ar >= 1.0, f"SensSkip-KVSync regressed below AR at B={b}: {rs.speedup_vs_ar:.3f}x"
        assert rs.extra_weights_gb == 0.0
        assert rs.kv_drift_tvd_32steps == 0.0

    # Dynamic controller must adapt gamma downward as batch increases
    assert sweep[1]["sens_kvsync"].gamma > sweep[64]["sens_kvsync"].gamma
    assert r_b128_sens.speedup_vs_ar > r_b128_stat.speedup_vs_ar
    assert r_b256_sens.speedup_vs_ar > r_b256_stat.speedup_vs_ar

    print(
        f"[PASS] C1 SensSkip-KVSync: B=1 {r_b1_sens.speedup_vs_ar:.2f}x ({r_b1_sens.sys_tok_per_s:.1f} tok/s, "
        f"alpha={r_b1_sens.alpha:.3f}, +0.0 GB); B=128 {r_b128_sens.speedup_vs_ar:.2f}x vs Static {r_b128_stat.speedup_vs_ar:.2f}x; "
        f"H100-80GB max batch 4K ctx: {max_b_self} vs EAGLE-3 {max_b_eagle} (2.0x concurrency)"
    )

    # 4. Verify EAGLE-3 trade-off (C2)
    assert r_b1_eagle.speedup_vs_ar > 3.0 and r_b1_eagle.extra_weights_gb == 3.8
    print(
        f"[PASS] C2 EAGLE-3 Trade-off: B=1 {r_b1_eagle.speedup_vs_ar:.2f}x ({r_b1_eagle.sys_tok_per_s:.1f} tok/s, "
        f"alpha={r_b1_eagle.alpha:.3f}), costs +{r_b1_eagle.extra_weights_gb:.1f} GB HBM (halves max batch 12->6 on 80GB H100)"
    )

    # 5. Verify all 3 graveyard `breaks_at` thresholds
    g = run_graveyard_sweeps(seed=42)

    # G1 / C3: Boundary layer skipping & naive uniform skipping
    assert g.boundary_1each_alpha < 0.60
    assert g.boundary_4each_alpha < 0.30
    assert g.boundary_4each_b1_speedup < 0.35
    assert g.naive_uniform_b1_alpha < 0.40
    assert g.naive_uniform_b1_speedup < 0.50
    print(
        f"[PASS] C3 Graveyard (Boundary / Naive Uniform Skip): 1-each alpha={g.boundary_1each_alpha:.3f}, "
        f"4-each alpha={g.boundary_4each_alpha:.3f} ({g.boundary_4each_b1_speedup:.2f}x); "
        f"Naive Uniform s=0.50 alpha={g.naive_uniform_b1_alpha:.3f}, B=1 {g.naive_uniform_b1_speedup:.2f}x, B=128 {g.naive_uniform_b128_speedup:.2f}x"
    )

    # G2 / C4: Dropping KV backfill for skipped layers
    assert g.no_backfill_breaks_at_step <= 5
    assert g.no_backfill_tvd_at_break > 0.10
    assert g.no_backfill_tvd_32steps > 0.30
    assert g.fused_backfill_tvd_32steps == 0.0
    print(
        f"[PASS] C4 Graveyard (Dropped KV Backfill): breaks_at step {g.no_backfill_breaks_at_step} "
        f"(TVD={g.no_backfill_tvd_at_break:.3f} > 0.10), reaches TVD={g.no_backfill_tvd_32steps:.3f} at step 32 "
        f"vs Fused Backfill TVD={g.fused_backfill_tvd_32steps:.3f}"
    )

    # G3 / C5: High-batch speedup inversion (B >= B*)
    assert g.static_sens_b_star < 96
    assert g.static_sens_speedup_at_b_star < 1.0
    assert g.static_sens_speedup_at_b128 < 1.0
    assert g.static_sens_speedup_at_b256 < 0.90
    assert g.sens_kvsync_speedup_at_b128 > 1.20
    assert g.sens_kvsync_speedup_at_b256 > 1.10
    print(
        f"[PASS] C5 Graveyard (High-Batch Speedup Inversion): Static SensSkip breaks_at B*={g.static_sens_b_star} "
        f"({g.static_sens_speedup_at_b_star:.3f}x), inverts to {g.static_sens_speedup_at_b128:.2f}x (B=128) & "
        f"{g.static_sens_speedup_at_b256:.2f}x (B=256); SensSkip-KVSync stays {g.sens_kvsync_speedup_at_b128:.2f}x / {g.sens_kvsync_speedup_at_b256:.2f}x"
    )

    elapsed = time.perf_counter() - t_start
    assert elapsed < 20.0, f"verify.py exceeded 20s budget: {elapsed:.2f}s"
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s (<20s budget).")


if __name__ == "__main__":
    verify_all_claims()
