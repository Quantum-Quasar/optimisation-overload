"""Standalone verification script for NVIDIA CuTe Bitwise XOR Swizzle (`frontier-opt-r6-oss-cutlass-xor-swizzle-banks`).

Asserts:
1. Lean 4 proofs (`proofs.lean`): pure Init (0 Mathlib, 0 sorry, 0 custom axioms), >=10 theorems, exit 0.
2. Exact bijection & involution (`swizzle(swizzle(x)) == x`) for CuTe Swizzle<5,0,5> and Swizzle<3,3,3>.
3. 1-way (conflict-free) row & column access on both 32x32 FP32 (32x speedup vs naive 32-way) and
   8x64 BF16 128B WGMMA (8x speedup vs naive 8-way, 100% 128-bit contiguous alignment, 0% SRAM waste).
4. Graveyard failure modes: Naive 32-way conflict, +1 padding +3.125% SRAM waste & 25% 128b-alignment,
   Under-Swizzled <2,0,5> 8-way conflict, and Overlap-Mask <5,0,3> non-involution.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import (
    evaluate_bf16_wgmma_swizzle333,
    evaluate_fp32_32x32_layouts,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def check_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in text.splitlines())

    assert not re.search(r"\bimport\s+Mathlib\b", code_only), "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code_only), "Forbidden sorry found"
    assert not re.search(r"\baxiom\b", code_only), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >= 10 theorems, found {len(theorems)}"

    assert LEAN_BIN.exists(), f"Lean binary not found at {LEAN_BIN}"
    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    print(f"[PASS] Lean 4 pure-Init verification: {len(theorems)} theorems verified, 0 errors.")
    return len(theorems)


def check_bank_conflict_simulator() -> None:
    fp32 = {r.layout_name: r for r in evaluate_fp32_32x32_layouts()}
    naive = fp32["Naive Row-Major (stride=32)"]
    pad1 = fp32["+1 Padded Layout (stride=33)"]
    sw = fp32["CuTe XOR Swizzle<5,0,5> [Ours]"]
    under = fp32["Under-Swizzled <2,0,5> (Graveyard)"]
    overlap = fp32["Overlap-Mask <5,0,3> (Graveyard)"]

    # Naive row-major suffers 32-way bank conflict on transposed read
    assert naive.row_access_max_way == 1
    assert naive.col_access_max_way == 32

    # +1 padded wastes SRAM and breaks 128-bit row-start alignment
    assert pad1.sram_bytes == 4224 and pad1.sram_overhead_pct > 3.1
    assert pad1.aligned_128bit_rows_pct == 25.0

    # CuTe Swizzle<5,0,5>: exact bijection, involution, 0% SRAM waste, 1-way row & col (32x speedup)
    assert sw.is_bijection and sw.is_involution
    assert sw.sram_bytes == 4096 and sw.sram_overhead_pct == 0.0
    assert sw.row_access_max_way == 1 and sw.col_access_max_way == 1
    assert sw.effective_transpose_speedup == 32.0

    # Graveyard checks
    assert under.col_access_max_way == 8
    assert not overlap.is_involution and overlap.col_access_max_way == 4

    # 128B WGMMA Swizzle<3,3,3>: exact bijection, involution, 100% 128-bit contiguous, 1-way row & col
    wgmma = evaluate_bf16_wgmma_swizzle333()
    assert wgmma["is_bijection"] and wgmma["is_involution"] and wgmma["all_128b_contiguous"]
    assert wgmma["naive_col_way"] == 8
    assert wgmma["swizzle_row_way"] == 1 and wgmma["swizzle_col_way"] == 1
    assert wgmma["speedup"] == 8.0

    print(
        f"[PASS] 32-bank simulator verified: Swizzle<5,0,5> 32-way -> 1-way (32.0x, 0% SRAM overhead); "
        f"Swizzle<3,3,3> 8-way -> 1-way (8.0x, 100% 128-bit contiguous)."
    )


def main() -> int:
    t0 = time.perf_counter()
    check_lean_proofs()
    check_bank_conflict_simulator()
    elapsed = time.perf_counter() - t0
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
