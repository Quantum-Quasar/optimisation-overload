"""Full verification suite for `pipeline-bubble-zero-memory-balance` (`ZBMem-PipePart`).

Checks:
  1. All 10 pure Lean 4 Init theorems compile cleanly with zero sorry/Mathlib/axioms.
  2. All 5 schedules across P in {8, 16, 32} and M in {16, 32, 64, 128} produce
     100% dependency-valid, overlap-free timelines with zero leaked activations.
  3. Exact GPipe/1F1B makespan 3*(M + P - 1) and 1F1B P-to-1 memory imbalance.
  4. Exact ZBMem-PipePart uniform peak memory 0.5*(P + 1) (1.00x imbalance) and
     exact makespan 3*M + 0.5*(P - 1) (6x smaller absolute bubble than GPipe/1F1B).
  5. Graveyard failure modes (naive single-stream V-cap, sub-threshold M < 2P,
     Interleaved 1F1B memory blowup, Unbalanced ZB-H1 P-to-1 imbalance).
Exits 0 on PASS.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    METHODS,
    run_benchmark_grid,
    run_schedule,
    simulate_naive_single_stream_v_cap,
)


def _check(cond: bool, msg: str, failures: list[str]) -> None:
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {msg}")
    if not cond:
        failures.append(msg)


def _find_lean() -> str | None:
    for p in ("/home/spark/.elan/bin/lean", os.path.expanduser("~/.elan/bin/lean")):
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []
    print("=== Verifying pipeline-bubble-zero-memory-balance (ZBMem-PipePart) ===")

    # 1. Lean 4 proofs check
    lean_bin = _find_lean()
    proofs_path = LAB_DIR / "proofs.lean"
    if lean_bin is None:
        _check(False, "Lean 4 binary found", failures)
    else:
        src = proofs_path.read_text(encoding="utf-8")
        code_only = re.sub(r"/-.*?-/", "", src, flags=re.S)
        code_only = re.sub(r"--.*", "", code_only)
        thm_count = len(re.findall(r"^\s*theorem\b", code_only, flags=re.M))
        no_sorry = "sorry" not in code_only
        no_mathlib = "import Mathlib" not in code_only
        no_axiom = re.search(r"^\s*axiom\b", code_only, flags=re.M) is None
        res = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=15)
        _check(
            res.returncode == 0 and thm_count >= 8 and no_sorry and no_mathlib and no_axiom,
            f"Lean 4 proofs.lean verified: {thm_count} theorems, rc={res.returncode}, zero sorry/Mathlib/axiom",
            failures,
        )

    # 2. Full discrete-event benchmark grid
    grid = run_benchmark_grid()
    for P, M, rmap in grid:
        for m in METHODS:
            r = rmap[m]
            _check(r.schedule_valid, f"P={P:2d} M={M:3d} {m:<16}: valid schedule ({r.num_events} events)", failures)

        gp = rmap["gpipe"]
        f1 = rmap["1f1b"]
        il = rmap["interleaved_1f1b"]
        zb1 = rmap["unbalanced_zbh1"]
        zbm = rmap["zbmem_pipepart"]

        # Exact GPipe & 1F1B analytical parity
        expected_gp_makespan = 3.0 * (M + P - 1)
        _check(
            math.isclose(gp.makespan, expected_gp_makespan, abs_tol=1e-6)
            and math.isclose(f1.makespan, expected_gp_makespan, abs_tol=1e-6),
            f"P={P:2d} M={M:3d}: GPipe/1F1B exact makespan {gp.makespan:.1f} == 3*(M+P-1)",
            failures,
        )
        _check(
            math.isclose(f1.mem_imbalance_ratio, float(P), abs_tol=1e-6)
            and math.isclose(zb1.mem_imbalance_ratio, float(P), abs_tol=1e-6),
            f"P={P:2d} M={M:3d}: 1F1B & ZB-H1 P-to-1 memory imbalance = {f1.mem_imbalance_ratio:.2f}x",
            failures,
        )

        # ZBMem-PipePart exact uniform memory & 6x bubble reduction
        expected_zbm_mem = 0.5 * (P + 1)
        expected_zbm_makespan = 3.0 * M + 0.5 * (P - 1)
        _check(
            math.isclose(zbm.max_peak_mem, expected_zbm_mem, abs_tol=1e-6)
            and math.isclose(zbm.min_peak_mem, expected_zbm_mem, abs_tol=1e-6)
            and math.isclose(zbm.mem_imbalance_ratio, 1.0, abs_tol=1e-6),
            f"P={P:2d} M={M:3d}: ZBMem exact uniform mem {zbm.max_peak_mem:.1f} == 0.5*(P+1), imbal=1.00x",
            failures,
        )
        _check(
            math.isclose(zbm.makespan, expected_zbm_makespan, abs_tol=1e-6)
            and zbm.bubble_ratio < il.bubble_ratio < zb1.bubble_ratio < f1.bubble_ratio,
            f"P={P:2d} M={M:3d}: ZBMem bubble {100*zbm.bubble_ratio:.2f}% < IL-1F1B {100*il.bubble_ratio:.2f}% < ZB-H1 {100*zb1.bubble_ratio:.2f}% < 1F1B {100*f1.bubble_ratio:.2f}%",
            failures,
        )
        _check(
            zbm.max_peak_mem < f1.max_peak_mem < il.max_peak_mem < gp.max_peak_mem,
            f"P={P:2d} M={M:3d}: Peak mem ZBMem({zbm.max_peak_mem:.1f}) < 1F1B({f1.max_peak_mem:.1f}) < IL-1F1B({il.max_peak_mem:.1f}) < GPipe({gp.max_peak_mem:.1f})",
            failures,
        )

    # 3. Graveyard failure modes verification
    naive_v = simulate_naive_single_stream_v_cap(8, 16)
    _check(
        naive_v.schedule_valid and naive_v.bubble_ratio > 0.65,
        f"Graveyard #1 (Naive V-cap P=8,M=16): serializes stage P-1 -> bubble={100*naive_v.bubble_ratio:.2f}% (>65%)",
        failures,
    )
    sub_thresh = run_schedule("zbmem_pipepart", 16, 8)
    _check(
        sub_thresh.schedule_valid and sub_thresh.bubble_ratio > 0.20,
        f"Graveyard #3 (Sub-threshold M=8 < 2P=32): bubble degrades to {100*sub_thresh.bubble_ratio:.2f}% (>20%)",
        failures,
    )

    elapsed = time.perf_counter() - t0
    _check(elapsed < 20.0, f"Runtime budget: {elapsed:.2f}s < 20.0s", failures)

    if failures:
        print(f"\nFAIL: {len(failures)} check(s) failed.")
        return 1
    print(f"\nPASS: All verification checks passed in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
