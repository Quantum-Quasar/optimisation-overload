"""Standalone verification script for frontier-opt-r10-oss-triton-persistent-tile-sched.

Verifies:
  1. Pure Lean 4 Init compilation of proofs.lean (0 sorry, 0 Mathlib, 0 custom axiom, >=12 theorems)
  2. Exact bijection of Triton GROUP_SIZE_M swizzle across divisible and non-divisible grids
  3. AM-GM perimeter optimality (2 * sqrt(P) <= H + W < 1 + P)
  4. Bit-exact GEMM equivalence across Row-Major, Triton Swizzled, and Persistent schedules
  5. Massive L2 hit-rate increase, HBM traffic collapse, and zero persistent idle SM slots
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import (
    run_benchmark_suite,
    verify_bit_exact_gemm,
    verify_swizzle_bijection,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def _strip_lean_comments(src: str) -> str:
    out = []
    i = 0
    depth = 0
    n = len(src)
    while i < n:
        if depth == 0 and src[i : i + 2] == "--":
            while i < n and src[i] != "\n":
                i += 1
        elif src[i : i + 2] == "/-":
            depth += 1
            i += 2
        elif depth > 0 and src[i : i + 2] == "-/":
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(src[i])
            i += 1
    return "".join(out)


def verify_lean_proofs() -> None:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    code = _strip_lean_comments(proofs_path.read_text(encoding="utf-8"))

    assert not re.search(r"\bsorry\b", code), "Found `sorry` in proofs.lean"
    assert not re.search(r"\bimport\s+Mathlib\b", code), "Found `import Mathlib` in proofs.lean"
    assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), "Found custom `axiom` in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 public theorems, found {len(theorems)}"

    res = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean compilation failed:\n{res.stdout}\n{res.stderr}"
    print(f"[PASS] Lean 4 proofs compiled cleanly ({len(theorems)} public theorems, 0 sorry/Mathlib/axiom)")


def verify_bijections_and_am_gm() -> None:
    grid_cases = [
        (32, 32, 8),
        (33, 32, 8),
        (31, 17, 8),
        (11, 7, 4),
        (17, 13, 6),
        (5, 9, 8),   # M_tiles < GROUP_SIZE_M
        (1, 16, 4),  # Single-row edge case
        (16, 1, 5),  # Single-col edge case
    ]
    for m_t, n_t, g in grid_cases:
        assert verify_swizzle_bijection(m_t, n_t, g), f"Bijection failed for {(m_t, n_t, g)}"

    # Verify AM-GM perimeter optimality for square waves P = S^2
    for s in [2, 4, 8, 10, 12]:
        p = s * s
        opt_perim = 2 * s
        row_major_perim = 1 + p
        assert opt_perim < row_major_perim
        for h in range(1, p + 1):
            if p % h == 0:
                w = p // h
                assert opt_perim <= h + w
    print(f"[PASS] Exact bijection verified on {len(grid_cases)} grids (incl. partial tails) + AM-GM optimality")


def verify_gemm_and_l2_benchmarks() -> None:
    gemm_errs = verify_bit_exact_gemm(M=352, N=256, K=128, bm=32, bn=32, bk=32, group_size_m=4, num_sms=16)
    assert gemm_errs["row_vs_swiz_max_err"] == 0.0, f"Swizzle not bit-exact: {gemm_errs}"
    assert gemm_errs["row_vs_pers_max_err"] == 0.0, f"Persistent not bit-exact: {gemm_errs}"
    assert gemm_errs["swiz_vs_ref_max_err"] < 1e-12
    print(
        f"[PASS] Bit-exact GEMM equivalence verified "
        f"(row_vs_swiz={gemm_errs['row_vs_swiz_max_err']:.1e}, "
        f"row_vs_pers={gemm_errs['row_vs_pers_max_err']:.1e})"
    )

    suite = run_benchmark_suite()
    for label, rows in suite.items():
        row_m, swiz_m, pers_m = rows
        hbm_reduction = row_m.hbm_gb / pers_m.hbm_gb
        hit_gain_pp = (pers_m.l2_hit_rate - row_m.l2_hit_rate) * 100.0
        assert pers_m.l2_hit_rate > row_m.l2_hit_rate, f"No L2 hit gain on {label}"
        assert pers_m.hbm_gb < row_m.hbm_gb, f"No HBM reduction on {label}"
        assert pers_m.avg_wave_unique_panels < row_m.avg_wave_unique_panels
        assert pers_m.idle_sm_tile_slots == 0
        assert pers_m.sm_utilization == 1.0
        assert swiz_m.idle_sm_tile_slots > 0  # confirms static grid has tail-wave bubbles
        print(
            f"[PASS] {label}: L2 hit {row_m.l2_hit_rate*100:.2f}% -> {pers_m.l2_hit_rate*100:.2f}% "
            f"(+{hit_gain_pp:.2f} pp), HBM {row_m.hbm_gb:.3f} -> {pers_m.hbm_gb:.3f} GB "
            f"({hbm_reduction:.2f}x reduction), idle SM slots {swiz_m.idle_sm_tile_slots} -> 0"
        )


def main() -> int:
    t0 = time.perf_counter()
    verify_lean_proofs()
    verify_bijections_and_am_gm()
    verify_gemm_and_l2_benchmarks()
    print(f"\nALL VERIFICATION CHECKS PASSED in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
