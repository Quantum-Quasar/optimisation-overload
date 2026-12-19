"""
Full verification suite for frontier-opt-r9-goto-blas-gepp-microkernel.
Checks:
  1. Pure Lean 4 compilation (zero Mathlib, zero sorry, zero custom axioms, >=12 theorems)
  2. Exact FP64 parity (< 1e-12) across naive i-j-k, 3-loop tiled, explicit rank-1 5-loop GEPP,
     and vectorized 5-loop GEPP on non-multiple edge dimensions (73x119 @ 119x85)
  3. Optimal m_r = n_r register arithmetic intensity (4.5x over 1x8 rectangular)
  4. HBM traffic collapse (> 100x vs naive i-j-k, > 3x vs 3-loop tiled) and TLB collapse (> 100x vs unpacked)
  5. Panel packing overhead amortization (< 0.1% of compute FLOPs at N = 2048)
  6. Contiguity of packed A_pack and B_pack buffers
Exits 0 on full PASS.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from sim import (
    TrafficReport,
    microkernel_arithmetic_intensity,
    pack_panel_A,
    pack_panel_B,
    run_full_benchmark,
)

ROOT = Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check_lean_proofs() -> int:
    proofs_path = ROOT / "proofs.lean"
    code = _strip_lean_comments(proofs_path.read_text(encoding="utf-8"))

    assert "import Mathlib" not in code, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), "Forbidden custom axiom found"

    public_theorems = re.findall(r"^theorem\s+(\w+)", code, re.MULTILINE)
    assert len(public_theorems) >= 12, f"Expected >=12 theorems, found {len(public_theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(proofs_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compilation failed:\n{proc.stdout}\n{proc.stderr}"
    return len(public_theorems)


def check_panel_contiguity_and_am_gm() -> None:
    rng = np.random.default_rng(7)
    A = rng.standard_normal((53, 64))
    B = rng.standard_normal((64, 71))
    Ap = pack_panel_A(A, m_r=8)
    Bp = pack_panel_B(B, n_r=8)
    assert Ap.flags["C_CONTIGUOUS"] and Bp.flags["C_CONTIGUOUS"]
    assert Ap.shape == (7, 64, 8) and Bp.shape == (9, 64, 8)

    # Optimal m_r = n_r register AI
    ai_8x8 = microkernel_arithmetic_intensity(8, 8)
    ai_1x8 = microkernel_arithmetic_intensity(1, 8)
    ai_4x12 = microkernel_arithmetic_intensity(4, 12)
    assert abs(ai_8x8 - 8.0) < 1e-12
    assert ai_8x8 > ai_4x12 > ai_1x8
    assert abs(ai_8x8 / ai_1x8 - 4.5) < 1e-9


def main() -> int:
    t0 = time.perf_counter()

    n_theorems = check_lean_proofs()
    check_panel_contiguity_and_am_gm()

    rep = run_full_benchmark(seed=42)
    for name, err in rep["parity"].items():
        assert err < 1e-12, f"{name} failed <1e-12 parity: {err:.3e}"

    by_method = {r.method: r for r in rep["traffic_2048"]}
    naive: TrafficReport = by_method["Naive i-j-k (unblocked)"]
    tiled: TrafficReport = by_method["Naive 3-Loop Tiled (bs=64, unpacked)"]
    rect: TrafficReport = by_method["GotoBLAS 5-Loop GEPP (1x8 rect)"]
    sq: TrafficReport = by_method["GotoBLAS 5-Loop GEPP (8x8 square)"]

    hbm_red_vs_naive = naive.hbm_bytes / sq.hbm_bytes
    hbm_red_vs_tiled = tiled.hbm_bytes / sq.hbm_bytes
    tlb_red_vs_tiled = tiled.tlb_misses / sq.tlb_misses
    l2_red_vs_rect = rect.l2_to_l1_bytes / sq.l2_to_l1_bytes

    assert hbm_red_vs_naive > 100.0
    assert hbm_red_vs_tiled > 3.0
    assert tlb_red_vs_tiled > 100.0
    assert abs(l2_red_vs_rect - 4.5) < 0.05
    assert sq.pack_overhead_pct < 0.1
    assert rep["wall_clock_96"]["goto_vs_ijk_speedup"] > 50.0

    elapsed = time.perf_counter() - t0
    print(
        f"PASS | Lean4={n_theorems} theorems | "
        f"Edge parity={rep['parity']['gotoblas_5loop_explicit_rank1']:.2e} | "
        f"HBM={hbm_red_vs_naive:.1f}x less vs ijk ({hbm_red_vs_tiled:.2f}x vs 3-loop) | "
        f"TLB={tlb_red_vs_tiled:.1f}x fewer vs unpacked | "
        f"8x8 AI=8.00 ({l2_red_vs_rect:.2f}x vs 1x8) | Pack={sq.pack_overhead_pct:.3f}% | "
        f"elapsed={elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
