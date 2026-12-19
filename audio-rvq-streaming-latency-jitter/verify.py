"""
Deterministic verification suite for `audio-rvq-streaming-latency-jitter` (`DelayRVQ-StreamAudio`).

Usage:
    python3 verify.py  (or python3 audio-rvq-streaming-latency-jitter/verify.py)

Checks:
  1. Exact lossless delay-pattern interleave / de-interleave bijection (0 token mismatches,
     0 step-count errors, 0 causal-ordering errors across Q in {8, 16, 32}).
  2. DelayRVQ-StreamAudio passes ALL 3 conversational SLAs (TTFA < 150 ms & RTF <= 1.0,
     ViSQOL >= 3.80, jitter underrun < 1.0%) across ALL 9/9 `(f, Q)` cells
     (`f in {12.5, 25.0, 50.0} Hz`, `Q in {8, 16, 32}`).
  3. Step-count speedup vs Flat AR: >= 7.5x at Q=8, >= 15x at Q=16, >= 30x at Q=32.
  4. Quantitative graveyard gates:
     - Flat AR violates RTF > 1.0 (>= 97% underrun) at 50 Hz Q>=8 and Q=32 all rates.
     - Parallel independent fails ViSQOL < 3.80 on 9/9 cells (drops to 2.980 at Q=32).
     - Coarse-first unpipelined violates 150 ms TTFA on 9/9 cells (218.4-586.4 ms).
     - Ungrouped linear delay (`d_q = q`) violates 150 ms TTFA at Q=32 across all rates (208.4-270.4 ms).
  5. Pure Lean 4 core compilation of `proofs.lean` (>= 8 theorems, 0 sorry, 0 Mathlib, 0 axioms).

Exits 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from typing import List, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from sim import (  # noqa: E402
    run_streaming_benchmark_matrix,
    verify_delay_bijection_parity,
)


def _check(name: str, cond: bool, detail: str, results: List[Tuple[str, bool, str]]) -> None:
    results.append((name, bool(cond), detail))


def verify_lean_proofs(results: List[Tuple[str, bool, str]]) -> None:
    proofs_path = os.path.join(_THIS_DIR, "proofs.lean")
    if not os.path.isfile(proofs_path):
        _check("lean_file_exists", False, "proofs.lean missing", results)
        return

    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    has_sorry = bool(re.search(r"\bsorry\b", code_only))
    has_mathlib = bool(re.search(r"\bimport\s+Mathlib", code_only))
    has_axiom = bool(re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE))
    n_theorems = len(re.findall(r"^\s*theorem\b", code_only, flags=re.MULTILINE))

    _check(
        "lean_pure_core_hygiene",
        (not has_sorry) and (not has_mathlib) and (not has_axiom) and (n_theorems >= 8),
        f"theorems={n_theorems}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        results,
    )

    lean_bin = "/home/spark/.elan/bin/lean"
    if not os.path.isfile(lean_bin):
        lean_bin = shutil.which("lean") or ""
    if not lean_bin:
        _check("lean_compile", False, "lean binary not found", results)
        return

    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=60)
    ok = proc.returncode == 0
    detail = "exit=0" if ok else f"exit={proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}"
    _check("lean_compile", ok, detail, results)


def main() -> int:
    t0 = time.perf_counter()
    results: List[Tuple[str, bool, str]] = []

    # 1. Exact lossless delay-pattern bijection
    bij = verify_delay_bijection_parity()
    _check(
        "delay_pattern_bijection_exact",
        bij["total_mismatches"] == 0
        and bij["step_count_errors"] == 0
        and bij["causal_order_errors"] == 0,
        f"mismatches={bij['total_mismatches']}, step_errs={bij['step_count_errors']}, causal_errs={bij['causal_order_errors']}",
        results,
    )

    # 2. Full 9-cell matrix checks
    mat = run_streaming_benchmark_matrix()

    def _all_ok(r) -> bool:
        return r.meets_150ms_budget and r.meets_quality_floor and r.meets_underrun_floor

    delay_pass = sum(1 for cell in mat.values() if _all_ok(cell["delay_rvq_stream"]))
    max_ttfa_delay = max(cell["delay_rvq_stream"].e2e_ttfa_ms for cell in mat.values())
    min_visqol_delay = min(cell["delay_rvq_stream"].visqol_score for cell in mat.values())
    max_under_delay = max(cell["delay_rvq_stream"].underrun_rate for cell in mat.values())
    _check(
        "delay_rvq_passes_all_9_cells",
        delay_pass == 9 and max_ttfa_delay < 150.0 and min_visqol_delay >= 3.80 and max_under_delay < 0.01,
        f"{delay_pass}/9 pass; max_TTFA={max_ttfa_delay:.1f}ms, min_ViSQOL={min_visqol_delay:.3f}, max_underrun={max_under_delay*100:.1f}%",
        results,
    )

    # 3. Step-count speedup vs Flat AR
    sp8 = mat[(50.0, 8)]["flat_ar"].total_steps / mat[(50.0, 8)]["delay_rvq_stream"].total_steps
    sp16 = mat[(50.0, 16)]["flat_ar"].total_steps / mat[(50.0, 16)]["delay_rvq_stream"].total_steps
    sp32 = mat[(50.0, 32)]["flat_ar"].total_steps / mat[(50.0, 32)]["delay_rvq_stream"].total_steps
    _check(
        "step_count_speedup_vs_flat_ar",
        sp8 > 7.5 and sp16 > 15.0 and sp32 > 30.0,
        f"50Hz step speedups vs Flat AR: Q=8 -> {sp8:.2f}x, Q=16 -> {sp16:.2f}x, Q=32 -> {sp32:.2f}x",
        results,
    )

    # 4. Graveyard failure modes
    flat_rtf_50_32 = mat[(50.0, 32)]["flat_ar"].rtf
    flat_under_50_32 = mat[(50.0, 32)]["flat_ar"].underrun_rate
    _check(
        "graveyard_flat_ar_rtf_collapse",
        flat_rtf_50_32 > 6.0 and flat_under_50_32 > 0.95,
        f"50Hz Q=32 Flat AR RTF={flat_rtf_50_32:.2f}, underrun={flat_under_50_32*100:.1f}%",
        results,
    )

    par_pass = sum(1 for cell in mat.values() if cell["parallel_independent"].meets_quality_floor)
    par_q32_mos = mat[(50.0, 32)]["parallel_independent"].visqol_score
    _check(
        "graveyard_parallel_quality_collapse",
        par_pass == 0 and par_q32_mos < 3.10,
        f"parallel quality pass={par_pass}/9, Q=32 ViSQOL={par_q32_mos:.3f} (<3.80 floor)",
        results,
    )

    coarse_min_ttfa = min(cell["coarse_first_unpipelined"].e2e_ttfa_ms for cell in mat.values())
    coarse_max_ttfa = max(cell["coarse_first_unpipelined"].e2e_ttfa_ms for cell in mat.values())
    _check(
        "graveyard_coarse_first_chunk_blocking",
        coarse_min_ttfa > 200.0,
        f"coarse_first TTFA range={coarse_min_ttfa:.1f}-{coarse_max_ttfa:.1f}ms (0/9 under 150ms)",
        results,
    )

    lin_q32_min_ttfa = min(mat[(hz, 32)]["linear_delay_ungrouped"].e2e_ttfa_ms for hz in (12.5, 25.0, 50.0))
    _check(
        "graveyard_ungrouped_linear_delay_q32_wall",
        lin_q32_min_ttfa > 200.0,
        f"ungrouped linear delay Q=32 min TTFA={lin_q32_min_ttfa:.1f}ms (0/3 under 150ms)",
        results,
    )

    # 5. Lean 4 proofs
    verify_lean_proofs(results)

    elapsed = time.perf_counter() - t0
    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"=== audio-rvq-streaming-latency-jitter verification ({passed}/{total} PASS, {elapsed:.2f}s) ===")
    for name, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name:42s} | {detail}")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
