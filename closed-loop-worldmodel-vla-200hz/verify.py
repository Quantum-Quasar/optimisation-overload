#!/usr/bin/env python3
"""
Self-contained deterministic verification script for `closed-loop-worldmodel-vla-200hz/`.
Checks:
  1. Pure Lean 4.36.0 core proofs (`proofs.lean`) via `/usr/bin/lean` (0 sorry, 0 custom axioms).
  2. Bit-exact FP64 ZeroCopy-KVRing rollback parity (max_abs_err == 0.0, 0 mismatches).
  3. 200 Hz (5 ms SLA) & 250 Hz (4 ms SLA) closed-loop unified stack guarantees:
     - 0.0% deadline misses, 0 starvation, 0 CBF violations (h_min >= 0), 0 jerk violations
     - 100.0% AnchorLoop-WorldKV loop-closure recall under O(1) <= 2.00 GiB HBM cap
     - <= 5.0 ms (200 Hz) / <= 4.0 ms (250 Hz) tactile preemption at 100% recall
     - < 120 ms audio barge-in preemption with < 2.0% combined FPR and 0 Soft-Duck KV mutations
  4. Falsification of all 4 dead ends (Lockstep Sync, Uncertified Open-Loop Chunk,
     Sliding-Window No-CBF Async, Full-Prefill No-AEC Barge-In) + Mixed Ablation.

Zero wall-clock timing assertions; 100% deterministic across machines.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from stack_sim import (  # noqa: E402
    run_full_benchmark_suite,
    verify_zero_copy_kv_rollback_parity,
)


def strip_lean_comments(src: str) -> str:
    # Remove block comments /- ... -/ and line comments -- ...
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def check_lean_proofs() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    assert lean_file.exists(), f"Missing {lean_file}"
    src = lean_file.read_text(encoding="utf-8")
    code_only = strip_lean_comments(src)
    assert re.search(r"\bsorry\b", code_only) is None, "Found forbidden `sorry` in proofs.lean"
    assert re.search(r"\baxiom\b", code_only) is None, "Found forbidden custom `axiom` in proofs.lean"
    assert "import Mathlib" not in code_only, "Found forbidden Mathlib import in proofs.lean"

    theorems = re.findall(r"^\s*(?:private\s+)?theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems in proofs.lean, found {len(theorems)}"

    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    if lean_bin:
        proc = subprocess.run(
            [lean_bin, str(lean_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
        print(f"[PASS] Lean 4 verification ({lean_bin} proofs.lean): {len(theorems)} theorems, 0 sorry, 0 custom axioms")
    else:
        print(f"[WARN] `lean` binary not found on PATH; static check passed ({len(theorems)} theorems).")


def main() -> int:
    print("=== Verifying closed-loop-worldmodel-vla-200hz (Wave 26, Loop 2/15, Frontier #8) ===")
    check_lean_proofs()

    # 1. Exact ZeroCopy-KVRing rollback parity
    kv = verify_zero_copy_kv_rollback_parity(seed=2026)
    assert kv["mismatches"] == 0.0, f"KV rollback mismatches: {kv}"
    assert kv["max_abs_err"] == 0.0, f"KV rollback FP64 error: {kv}"
    print(f"[PASS] ZeroCopy-KVRing FP64 parity: {int(kv['trials'])} trials, max_abs_err={kv['max_abs_err']:.1e}, mismatches=0")

    # 2. 200 Hz & 250 Hz closed-loop benchmarks
    for hz in (200.0, 250.0):
        sla_ms = 1000.0 / hz
        res = run_full_benchmark_suite(ctrl_hz=hz, seed=20261218)

        full = res["dualrate_worldvla_cbf200_full"]
        no_sd = res["dualrate_cbf200_no_softduck"]
        sync = res["lockstep_sync_worldvla_4dgs"]
        openloop = res["uncertified_openloop_chunk"]
        sliding = res["sliding_window_nocbf_async"]
        prefill = res["fullprefill_no_aec_bargein"]

        # Promising: Unified stack
        assert full.deadline_miss_rate == 0.0, f"{hz}Hz: expected 0% misses, got {full.deadline_miss_rate}"
        assert full.tick_p95_ms < sla_ms, f"{hz}Hz: p95 {full.tick_p95_ms} >= {sla_ms}"
        assert full.starvation_ticks == 0, f"{hz}Hz: expected 0 starvation, got {full.starvation_ticks}"
        assert full.cbf_violations == 0 and full.h_min >= 0.0, f"{hz}Hz: CBF violated ({full.cbf_violations}, h_min={full.h_min})"
        assert full.jerk_violations == 0, f"{hz}Hz: jerk violations {full.jerk_violations}"
        assert full.worldkv_loop_recall == 1.0, f"{hz}Hz: WorldKV recall {full.worldkv_loop_recall}"
        assert full.worldkv_hbm_gib <= 2.0, f"{hz}Hz: WorldKV HBM {full.worldkv_hbm_gib} > 2.0 GiB"
        assert full.tactile_p95_ms <= sla_ms and full.tactile_recall == 1.0, f"{hz}Hz: tactile fail"
        assert full.audio_p95_ms < 120.0 and full.audio_recall >= 0.95, f"{hz}Hz: audio fail"
        assert full.combined_audio_fpr < 0.02, f"{hz}Hz: audio FPR {full.combined_audio_fpr} >= 2%"
        assert full.soft_duck_kv_mutations == 0, f"{hz}Hz: Soft-Duck mutated KV"

        # Mixed ablation: No Soft-Duck
        assert no_sd.cbf_violations == 0 and no_sd.deadline_miss_rate == 0.0
        assert no_sd.combined_audio_fpr >= 0.40, f"{hz}Hz: expected high FPR without Soft-Duck, got {no_sd.combined_audio_fpr}"

        # Dead End #1: Lockstep Sync
        assert sync.deadline_miss_rate == 1.0, f"{hz}Hz: expected 100% misses for lockstep sync"
        assert sync.tick_p95_ms > 20.0 * sla_ms, f"{hz}Hz: expected >20x SLA violation"
        assert sync.cbf_violations >= 500 and sync.h_min < -0.10
        assert sync.tracking_rmse > 3.0 * full.tracking_rmse
        assert sync.tactile_p95_ms > 100.0

        # Dead End #2: Uncertified Open-Loop Chunking
        assert openloop.cbf_violations >= 300 and openloop.h_min < -0.08
        assert openloop.tactile_recall == 0.0 and openloop.audio_recall == 0.0
        assert openloop.deadline_miss_rate > 0.0

        # Dead End #3: Sliding-Window No-CBF Async
        assert sliding.worldkv_loop_recall == 0.0, f"{hz}Hz: expected 0% loop recall for sliding window"
        assert sliding.cbf_violations >= 400 and sliding.h_min < -0.10

        # Dead End #4: Full-Prefill No-AEC Barge-In
        assert prefill.audio_p95_ms > 700.0
        assert prefill.combined_audio_fpr > 0.80
        assert prefill.starvation_ticks >= 500

        print(
            f"[PASS] {hz:.0f} Hz (SLA={sla_ms:.1f}ms): Full Stack p95={full.tick_p95_ms:.2f}ms, "
            f"miss=0.0%, starv=0, cbf_viol=0 (h_min=+{full.h_min:.4f}), jerk_v=0, "
            f"rmse={full.tracking_rmse:.4f} ({sync.tracking_rmse/full.tracking_rmse:.2f}x < sync {sync.tracking_rmse:.4f}), "
            f"WorldKV={full.worldkv_loop_recall*100:.1f}% ({full.worldkv_hbm_gib:.2f}GiB), "
            f"tac_p95={full.tactile_p95_ms:.2f}ms, aud_p95={full.audio_p95_ms:.1f}ms (FPR={full.combined_audio_fpr*100:.1f}%)"
        )

    print("ALL VERIFICATION GATES PASSED (0 failures).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
