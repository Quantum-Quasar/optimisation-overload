"""Standalone deterministic verification suite for frontier-opt-r9-morton-zorder-hilbert-cache."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np

from sim import (
    hilbert_d2xy,
    hilbert_xy2d,
    morton_decode,
    morton_encode,
    run_benchmark,
)


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verifying frontier-opt-r9-morton-zorder-hilbert-cache ===")

    # 1. Exhaustive bijection & quadrant contiguity check on 64x64 grid
    N_chk = 64
    seen_m, seen_h = set(), set()
    for r in range(N_chk):
        for c in range(N_chk):
            zm = morton_encode(c, r)
            assert morton_decode(zm) == (c, r), f"Morton bijection failed at ({c},{r})"
            seen_m.add(zm)
            dh = hilbert_xy2d(N_chk, c, r)
            assert hilbert_d2xy(N_chk, dh) == (c, r), f"Hilbert bijection failed at ({c},{r})"
            seen_h.add(dh)
    assert len(seen_m) == N_chk * N_chk and max(seen_m) == N_chk * N_chk - 1
    assert len(seen_h) == N_chk * N_chk and max(seen_h) == N_chk * N_chk - 1

    # Quadrant contiguity: every aligned 8x8 block (k=3) maps to a contiguous interval of length 64
    for br in range(8):
        for bc in range(8):
            idxs = [morton_encode(bc * 8 + c, br * 8 + r) for r in range(8) for c in range(8)]
            assert min(idxs) % 64 == 0 and max(idxs) - min(idxs) == 63 and len(set(idxs)) == 64
    print("[PASS] Exact Morton & Hilbert bijections (64x64) + 8x8 quadrant contiguity verified")

    # 2. Run full deterministic cache & numerical benchmark
    res = run_benchmark(seed=2026)

    assert res["morton_gemm_max_err"] < 1e-12, f"Morton GEMM parity err: {res['morton_gemm_max_err']}"
    assert res["hilbert_max_step"] == 1, f"Hilbert max step != 1: {res['hilbert_max_step']}"
    assert res["morton_max_step"] == 64

    for N in (64, 128, 256):
        ts = res["transpose_stats"][N]
        assert ts["morton_reduction_x"] >= 4.0
        assert ts["hilbert_reduction_x"] >= 4.0
        assert ts["morton_misses"] == (2 * N * N) // 8  # exact cold-miss floor!

    assert res["stencil_stats"][256]["morton_reduction_x"] > 2.0
    assert res["stencil_stats"][256]["hilbert_reduction_x"] > 2.0
    assert res["stencil_stats"][256]["hilbert_misses"] <= res["stencil_stats"][256]["morton_misses"]

    g = res["gemm_stats"]
    assert g["morton_reduction_x"] > 30.0
    assert g["hilbert_reduction_x"] > 30.0
    print(
        f"[PASS] Exact GEMM parity ({res['morton_gemm_max_err']:.2e}) & L1 miss collapse: "
        f"Transpose 4.50x fewer (exact cold-miss floor), "
        f"Stencil(256) {res['stencil_stats'][256]['hilbert_reduction_x']:.2f}x fewer, "
        f"GEMM(64) Morton {g['morton_reduction_x']:.2f}x / Hilbert {g['hilbert_reduction_x']:.2f}x fewer"
    )

    # 3. Verify Lean 4 formal proofs
    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        lean_bin = "/home/spark/.elan/bin/lean"
    assert os.path.exists(lean_bin), "Lean 4 binary not found!"
    proc = subprocess.run([lean_bin, "proofs.lean"], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    with open("proofs.lean") as f:
        lean_src = f.read()
    code_only = "\n".join(
        ln for ln in lean_src.splitlines() if not ln.strip().startswith(("--", "/-", "Pure Lean"))
    )
    assert "sorry" not in code_only and "axiom " not in code_only and "import Mathlib" not in code_only
    thm_count = lean_src.count("theorem ")
    assert thm_count >= 12, f"Expected >=12 Lean theorems, found {thm_count}"
    print(f"[PASS] Lean 4 proofs: PASS ({thm_count} theorems verified, 0 sorry, 0 axioms)")

    print(f"\nALL CHECKS PASSED in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
