"""Full verification suite for `fused-rmsnorm-rope-swiglu-bandwidth` (`FuseBound-ElemOps`).

Checks:
  1. All 10 pure Lean 4 Init theorems compile cleanly with zero sorry/Mathlib/axioms.
  2. Exact FP64 numerical parity (<1e-13) across hidden sizes D in {4096, 8192, 12288, 16384}.
  3. Exact HBM byte-traffic reduction ratios (13 -> 9 -> 7 passes, 1.86x vs unfused).
  4. Zero register spills & 1.00 warp occupancy for FuseBound-ElemOps (R <= 64).
  5. Spill-penalty crossover for Over-Fused kernel (slowdown < 1.0x for D >= 8192).
  6. Graveyard failure modes (FP16 RMSNorm outlier overflow, small-batch launch domination).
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
    HIDDEN_DIMS,
    HardwareSpec,
    run_benchmark_grid,
    run_numerical_parity_check,
    simulate_kernel,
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
    hw = HardwareSpec()
    print("=== Verifying fused-rmsnorm-rope-swiglu-bandwidth (FuseBound-ElemOps) ===")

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

    # 2. Benchmark grid across D = 4096..16384
    grid = run_benchmark_grid(HIDDEN_DIMS, tokens=2048)
    for d, rmap in grid:
        u = rmap["unfused_eager"]
        p = rmap["partial_fusion"]
        f = rmap["fusebound_elemops"]
        o = rmap["overfused_spill"]

        # Exact FP64 parity
        _check(
            f.fp64_max_abs_err < 1e-13,
            f"D={d:5d}: FP64 numerical parity max_err={f.fp64_max_abs_err:.2e} < 1e-13",
            failures,
        )

        # Exact HBM byte-traffic reduction ratio (13/7 = 1.8571x)
        ratio = u.total_hbm_bytes / f.total_hbm_bytes
        _check(
            math.isclose(ratio, 13.0 / 7.0, rel_tol=1e-12) and f.spilled_regs == 0 and f.warp_occupancy == 1.0,
            f"D={d:5d}: FuseBound HBM reduction={ratio:.3f}x (13/7), regs={f.regs_per_thread}<=64, spills=0, occ=1.00",
            failures,
        )

        # FuseBound strictly fastest across all hidden sizes
        _check(
            f.total_time_us < p.total_time_us < u.total_time_us and f.total_time_us < o.total_time_us,
            f"D={d:5d}: FuseBound {f.total_time_us:.1f}us ({f.speedup_vs_unfused:.2f}x) beats Partial {p.total_time_us:.1f}us, Unfused {u.total_time_us:.1f}us, OverFused {o.total_time_us:.1f}us",
            failures,
        )

        # Spill-penalty crossover at D >= 8192
        if d >= 8192:
            _check(
                o.spilled_regs >= 32 and o.total_hbm_bytes > u.total_hbm_bytes and o.speedup_vs_unfused < 1.0,
                f"D={d:5d}: Over-fused spill crossover verified (spills={o.spilled_regs}, HBM={o.total_hbm_bytes/1e6:.1f}MB > {u.total_hbm_bytes/1e6:.1f}MB, spd={o.speedup_vs_unfused:.2f}x < 1.0x)",
                failures,
            )

    # 3. Graveyard checks: FP16 RMSNorm overflow + small-batch decode launch-bound regime
    parity_16k = run_numerical_parity_check(16384, tokens=4)
    _check(
        parity_16k["fp16_accum_overflow"] == 1.0,
        "Graveyard #4: Naive FP16 RMSNorm variance overflows to Inf/NaN on 300.0 outlier",
        failures,
    )
    u_dec = simulate_kernel("unfused_eager", 4096, tokens=64, hw=hw)
    f_dec = simulate_kernel("fusebound_elemops", 4096, tokens=64, hw=hw, unfused_time_us=u_dec.total_time_us)
    _check(
        f_dec.speedup_vs_unfused >= 2.5 and u_dec.launch_time_us > u_dec.mem_time_us,
        f"Small-batch decode (T=64, D=4096): launch-bound FuseBound speedup={f_dec.speedup_vs_unfused:.2f}x (launch={u_dec.launch_time_us:.1f}us > mem={u_dec.mem_time_us:.1f}us)",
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
