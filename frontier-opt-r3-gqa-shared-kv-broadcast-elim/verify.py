"""
Verification suite for frontier-opt-r3-gqa-shared-kv-broadcast-elim.
Checks:
  Gate 1: Exact FP64 parity (< 1e-12) across G in {2, 4, 8, 16} for both packed & SRAM-tiled GQA
          and zero redundant KV copy-buffer bytes
  Gate 2: Exact Gx KV HBM read reduction, exact Gx KV arithmetic intensity boost, and H100 roofline speedup
  Gate 3: Real CPU wall-clock speedup (> 3.0x) and eliminated copy-buffer bytes at Llama-3 70B GQA-8 scale
  Gate 4: Pure Lean 4 core formal proofs (>= 10 theorems, 0 sorry, 0 axioms, no Mathlib)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import sim


def strip_lean_comments(src: str) -> str:
    out = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    out = re.sub(r"--[^\n]*", "", out)
    return out


def verify_lean_proofs(lean_path: str) -> int:
    with open(lean_path, "r", encoding="utf-8") as f:
        code = strip_lean_comments(f.read())

    for forbidden in ("import Mathlib", "sorry", "axiom "):
        assert forbidden not in code, f"Forbidden token found in proofs.lean: {forbidden!r}"

    theorems = re.findall(r"\btheorem\s+([A-Za-z0-9_']+)", code)
    assert len(theorems) >= 10, f"Expected >= 10 theorems, found {len(theorems)}"

    lean_bin = "/home/spark/.elan/bin/lean"
    proc = subprocess.run(
        [lean_bin, lean_path],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verification: frontier-opt-r3-gqa-shared-kv-broadcast-elim ===")

    res = sim.run_benchmark(seed=2026)

    # Gate 1: Exact FP64 parity (< 1e-12) & zero copy-buffer overhead
    max_packed = max(r["packed_max_abs_err"] for r in res["parity"])
    max_tiled = max(r["tiled_max_abs_err"] for r in res["parity"])
    assert max_packed < 1e-12, f"Packed parity error too high: {max_packed}"
    assert max_tiled < 1e-12, f"Tiled parity error too high: {max_tiled}"
    for r in res["parity"]:
        assert r["packed_copy_bytes"] == 0
        assert r["tiled_copy_bytes"] == 0
        assert r["naive_copy_bytes"] > 0
    print(
        f"[PASS] Gate 1 (Exact FP64 Parity & Zero Copy): "
        f"packed_max_err={max_packed:.2e}, tiled_max_err={max_tiled:.2e} (<1e-12), "
        f"packed_copy_bytes=0 across G=2..16"
    )

    # Gate 2: Exact Gx KV reduction, AI boost, and H100 roofline speedup
    g8_row = None
    for r in res["roofline"]:
        G = r["G"]
        assert abs(r["kv_reduction_ratio"] - G) < 1e-12
        assert abs(r["ai_boost_kv"] - G) < 1e-12
        assert r["h100_roofline_speedup"] > 0.99 * G
        if G == 8:
            g8_row = r
    assert g8_row is not None
    print(
        f"[PASS] Gate 2 (Roofline & AI Boost): "
        f"GQA-8 KV {g8_row['naive_kv_MB']:.1f}MB->{g8_row['packed_kv_MB']:.1f}MB "
        f"(8.00x, {g8_row['eliminated_kv_MB']:.1f}MB saved), "
        f"AI {g8_row['ai_naive_kv']:.1f}->{g8_row['ai_packed_kv']:.1f} FLOP/B, "
        f"H100 speedup={g8_row['h100_roofline_speedup']:.2f}x"
    )

    # Gate 3: Real CPU wall-clock speedup at Llama-3 70B GQA-8 scale
    cb = res["cpu_bench"]
    assert cb["wall_clock_speedup"] > 3.0, f"Expected >3.0x CPU speedup, got {cb['wall_clock_speedup']:.2f}x"
    assert cb["fp32_max_err"] < 1e-5
    assert abs(cb["eliminated_copy_buffer_MB"] - 448.0) < 1e-6
    print(
        f"[PASS] Gate 3 (Real CPU Wall-Clock): "
        f"Naive={cb['naive_ms']:.2f}ms vs Packed={cb['packed_ms']:.2f}ms "
        f"({cb['wall_clock_speedup']:.2f}x faster, {cb['eliminated_copy_buffer_MB']:.1f}MB copy eliminated)"
    )

    # Gate 4: Lean 4 formal proofs
    here = os.path.dirname(os.path.abspath(__file__))
    n_thm = verify_lean_proofs(os.path.join(here, "proofs.lean"))
    print(f"[PASS] Gate 4 (Lean 4 Proofs): {n_thm} theorems verified via /home/spark/.elan/bin/lean (0 sorry, 0 axioms)")

    elapsed = time.perf_counter() - t0
    print(f"\nALL GATES PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
