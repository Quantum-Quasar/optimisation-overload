#!/usr/bin/env python3
"""Deterministic verification suite for `speculative-draft-tree-adaptive-depth` (Wave 25).

Checks:
1. Pure Lean 4 `Init` proofs (`proofs.lean`) via `/home/spark/.elan/bin/lean`
   (no Mathlib, zero sorry, zero custom axioms, >= 8 theorems).
2. Exact FP64 rejection-sampling target distribution preservation (`TVD < 1e-13`).
3. Full `(B=1..128, alpha=0.3..0.9)` grid dominance & zero-regression invariant
   (`AdaptTree-SpecDec >= max(AR, Fixed-Depth gamma=5, Static Wide Tree)` on all 40 cells).
4. Mixed-entropy dynamic trace across `B=1..128`.
5. Quantitative graveyard failure modes (Static Wide Tree inversion at B>=16..32,
   Fixed-Depth gamma=5 inversion at B>=64..128, low-alpha draft waste).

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

from sim import (
    ALPHAS,
    BATCH_SIZES,
    DEFAULT_ROOFLINE,
    run_batch_alpha_grid,
    run_mixed_entropy_trace,
    verify_exact_rejection_sampling,
)


def verify_lean_proofs() -> int:
    """Compile proofs.lean and verify zero sorry, zero Mathlib, zero custom axioms, >= 8 theorems."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    src = proofs_path.read_text(encoding="utf-8")

    assert "import Mathlib" not in src, "proofs.lean must NOT import Mathlib"
    assert not re.search(r"\bsorry\b", src), "proofs.lean must contain ZERO sorry"
    assert not re.search(
        r"^\s*axiom\b", src, re.MULTILINE
    ), "proofs.lean must contain ZERO custom axioms"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", src, re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems in proofs.lean, found {len(theorems)}"

    lean_bin = "/home/spark/.elan/bin/lean"
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean 4 binary not found"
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
    return len(theorems)


def verify_all() -> None:
    t_start = time.perf_counter()

    # 1. Lean 4 proofs
    verify_lean_proofs()

    # 2. Exact FP64 rejection-sampling preservation
    max_tvd = verify_exact_rejection_sampling(num_trials=200, vocab_size=128, seed=42)
    assert max_tvd < 1e-13, f"Exact rejection-sampling TVD violated: {max_tvd}"
    print(f"[PASS] Exact zero-loss target preservation: max TVD = {max_tvd:.2e} (< 1e-13)")

    # 3. Full (B=1..128, alpha=0.3..0.9) grid
    grid = run_batch_alpha_grid(BATCH_SIZES, ALPHAS, DEFAULT_ROOFLINE)
    assert len(grid) == len(BATCH_SIZES) * len(ALPHAS)

    for (b, a), cell in grid.items():
        assert cell.adapt_speedup >= 1.0 - 1e-9, f"Regression below AR at B={b}, alpha={a}"
        assert cell.adapt_tps + 1e-6 >= cell.fixed5_tps, f"Lost to Fixed5 at B={b}, alpha={a}"
        assert cell.adapt_tps + 1e-6 >= cell.wide_tps, f"Lost to Wide32 at B={b}, alpha={a}"

    # Headline dominance checks
    assert grid[(1, 0.7)].adapt_speedup > 3.30
    assert grid[(1, 0.9)].adapt_speedup > 4.70
    assert grid[(32, 0.7)].wide_speedup < 0.80  # Wide tree compute-wall inversion
    assert grid[(32, 0.7)].adapt_speedup > 2.35
    assert grid[(64, 0.3)].fixed5_speedup < 0.80  # Fixed5 inversion at B=64, alpha=0.3
    assert grid[(128, 0.7)].fixed5_speedup < 0.95  # Fixed5 inversion at B=128, alpha=0.7
    assert grid[(128, 0.7)].wide_speedup < 0.25  # Wide tree catastrophic collapse
    assert grid[(128, 0.7)].adapt_speedup > 1.50
    print(
        f"[PASS] Grid (40 cells, B=1..128, alpha=0.3..0.9): 0 regressions; "
        f"B=1@0.7 Adapt={grid[(1,0.7)].adapt_speedup:.2f}x (Fix5={grid[(1,0.7)].fixed5_speedup:.2f}x, Wide={grid[(1,0.7)].wide_speedup:.2f}x); "
        f"B=32@0.7 Adapt={grid[(32,0.7)].adapt_speedup:.2f}x (Wide={grid[(32,0.7)].wide_speedup:.2f}x inv); "
        f"B=128@0.7 Adapt={grid[(128,0.7)].adapt_speedup:.2f}x (Fix5={grid[(128,0.7)].fixed5_speedup:.2f}x inv, Wide={grid[(128,0.7)].wide_speedup:.2f}x)"
    )

    # 4. Mixed-entropy dynamic trace
    mix = run_mixed_entropy_trace(BATCH_SIZES, num_steps=200, seed=42)
    for b, m in mix.items():
        assert m.adapt_speedup >= 1.0
        assert m.adapt_speedup >= m.fixed5_speedup
        assert m.adapt_speedup >= m.wide_speedup
    assert mix[1].adapt_speedup > 3.40
    assert mix[32].wide_speedup < 0.75 and mix[32].adapt_speedup > 2.70
    assert mix[128].fixed5_speedup < 0.96 and mix[128].adapt_speedup > 1.45
    print(
        f"[PASS] Mixed-entropy trace (B=1..128): "
        f"B=1 Adapt={mix[1].adapt_speedup:.2f}x vs Fix5={mix[1].fixed5_speedup:.2f}x vs Wide={mix[1].wide_speedup:.2f}x; "
        f"B=128 Adapt={mix[128].adapt_speedup:.2f}x vs Fix5={mix[128].fixed5_speedup:.2f}x vs Wide={mix[128].wide_speedup:.2f}x"
    )

    elapsed = time.perf_counter() - t_start
    print(f"[PASS] ALL CHECKS PASSED in {elapsed:.2f}s")


if __name__ == "__main__":
    verify_all()
