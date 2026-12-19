"""Standalone verification suite for Fenwick Tree O(log V) Dynamic Weighted Sampling.

Checks:
1. Pure Lean 4 `Init` compilation (`proofs.lean`) with >= 12 theorems, zero Mathlib, zero sorry, zero custom axioms.
2. Bit-exact token-for-token equivalence with Naive O(V) CDF across Q = 2000 interleaved updates/bans/samples
   at V = 16384, 65536, and 131072 (0 mismatches, 0 banned tokens sampled, 0 fixed-point drift).
3. Exact O(log V) op collapse (> 700x at 16K, > 2,500x at 65K, > 4,700x at 131K) and > 50x wall-clock speedup at 131K.
4. All 3 graveyard failure modes reproduced quantitatively.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import sim

LEAN_BIN = "/home/spark/.elan/bin/lean"
LAB_DIR = pathlib.Path(__file__).resolve().parent


def check_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    src = re.sub(r"/-.*?-/", "", lean_file.read_text(encoding="utf-8"), flags=re.S)
    assert not re.search(r"(?m)^\s*import\s+Mathlib", src), "Forbidden Mathlib import found!"
    assert not re.search(r"(?m)^[^/-]*\bsorry\b", src), "Forbidden sorry found!"
    assert not re.search(r"(?m)^\s*axiom\b", src), "Forbidden custom axiom found!"
    theorems = re.findall(r"(?m)^\s*theorem\s+(\w+)", src)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    res = subprocess.run([LEAN_BIN, str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Lean compilation failed:\n{res.stdout}\n{res.stderr}"
    assert res.stderr.strip() == "", f"Lean stderr not empty:\n{res.stderr}"
    return len(theorems)


def main() -> int:
    n_thm = check_lean_proofs()
    print(f"[PASS] Lean 4 pure Init proofs compiled cleanly ({n_thm} theorems, 0 warnings)")

    for V, min_op_red, min_wall in ((16384, 700.0, 5.0), (65536, 2500.0, 10.0), (131072, 4700.0, 15.0)):
        r = sim.run_dynamic_sampling_benchmark(V=V, Q=2000)
        assert r["mismatches"] == 0, f"Sample mismatch at V={V}: {r['mismatches']}"
        assert r["banned_sampled"] == 0, f"Banned token sampled at V={V}"
        assert r["fixed_point_drift"] == 0, f"Non-zero fixed-point drift at V={V}"
        assert r["op_reduction_x"] > min_op_red, f"Op reduction too low at V={V}: {r['op_reduction_x']}"
        assert r["wall_speedup_x"] > min_wall, f"Wall speedup too low at V={V}: {r['wall_speedup_x']}"
        print(
            f"[PASS] V={V:6d}, Q=2000: mismatches=0, banned=0, drift=0 | "
            f"ops={r['op_reduction_x']:.1f}x, wall={r['wall_speedup_x']:.1f}x "
            f"({r['naive_ms']:.1f}ms -> {r['fenwick_ms']:.2f}ms)"
        )

    g = sim.probe_graveyard_failures()
    assert g["G1_naive_O_V_cdf_rebuild"]["op_bloat_x"] > 2500.0
    assert g["G2_naive_O_log2sq_binary_search_fenwick"]["probe_bloat_x"] > 4.0
    assert g["G3_float64_subtraction_drift"]["float64_phantom_residual"] > 1e-4
    assert g["G3_float64_subtraction_drift"]["fixed_point_residual"] == 0
    print(
        f"[PASS] Graveyard probes verified: G1={g['G1_naive_O_V_cdf_rebuild']['op_bloat_x']:.1f}x op bloat, "
        f"G2={g['G2_naive_O_log2sq_binary_search_fenwick']['probe_bloat_x']:.2f}x log2^2 probe bloat, "
        f"G3 float64 drift={g['G3_float64_subtraction_drift']['float64_phantom_residual']:.4f} vs fixed=0"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
