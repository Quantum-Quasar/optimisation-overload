#!/usr/bin/env python3
"""Full verification suite for L2Swizzle-TileOpt (compiler-polyhedral-tiling-l2-swizzle).

Checks:
1. Pure Lean 4 Init-only formal proofs (`proofs.lean`: >=8 theorems, 0 Mathlib, 0 sorry, 0 axioms).
2. Deterministic 50 MiB H100 L2 cache-trace simulation across 4 GEMM shapes.
3. L2Swizzle-TileOpt strictly achieves the lowest HBM DRAM traffic and highest L2 hit rate
   on every GEMM shape vs row_major, col_major, and naive_oversized_g.
4. Graveyard failure modes verified (row_major collapse on wide_vocab, col_major collapse on
   tall_prefill, naive_oversized_g thrashing on tall_prefill/massive_12288, skinny 32x512 tile
   2.125x perimeter / 1.91x DRAM penalty vs 128x128 square tile).
"""

import re
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import sim


def verify_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    text = lean_file.read_text(encoding="utf-8")
    code = re.sub(r"/-.*?-/", "", text, flags=re.S)
    code = re.sub(r"--.*", "", code)

    assert re.search(r"\bimport\s+Mathlib", code) is None, "Forbidden Mathlib import"
    assert re.search(r"\bsorry\b", code) is None, "Forbidden sorry in proofs.lean"
    assert re.search(r"\baxiom\b", code) is None, "Forbidden custom axiom in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.M)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"

    lean_bin = Path("/home/spark/.elan/bin/lean")
    assert lean_bin.exists(), f"Lean binary not found at {lean_bin}"
    proc = subprocess.run([str(lean_bin), str(lean_file)], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()

    num_theorems = verify_lean_proofs()
    print(f"[PASS] Lean 4 Init-only proofs: {num_theorems} theorems verified (0 Mathlib, 0 sorry, 0 axioms)")

    data = sim.run_all_benchmarks()
    shapes = data["shapes"]
    diag = data["rect_diagnostic"]

    for sname, sdata in shapes.items():
        opt = sdata["l2swizzle_tileopt"]
        rm = sdata["row_major"]
        cm = sdata["col_major"]
        ov = sdata["naive_oversized_g"]

        assert opt["dram_traffic_mb"] < rm["dram_traffic_mb"], f"Failed to beat row_major on {sname}"
        assert opt["dram_traffic_mb"] < cm["dram_traffic_mb"], f"Failed to beat col_major on {sname}"
        assert opt["dram_traffic_mb"] < ov["dram_traffic_mb"], f"Failed to beat naive_oversized_g on {sname}"
        assert opt["l2_hit_rate"] > rm["l2_hit_rate"]
        assert opt["l2_hit_rate"] > cm["l2_hit_rate"]
        assert opt["l2_hit_rate"] > ov["l2_hit_rate"]
        assert opt["l2_hit_rate"] > 0.899

        print(
            f"[PASS] {sname:<24} | G*={opt['group_m']:>2} | L2_Hit={opt['l2_hit_rate']*100:5.2f}% "
            f"| DRAM={opt['dram_traffic_mb']:6.1f} MB ({opt['dram_reduction_vs_row_major']:.2f}x vs RM)"
        )

    # Graveyard checks
    assert shapes["wide_vocab_4096x16384"]["row_major"]["l2_hit_rate"] < 0.70
    assert shapes["tall_prefill_16384x4096"]["col_major"]["l2_hit_rate"] < 0.70
    assert shapes["tall_prefill_16384x4096"]["naive_oversized_g"]["dram_traffic_mb"] > shapes["tall_prefill_16384x4096"]["row_major"]["dram_traffic_mb"]
    assert abs(diag["perimeter_ratio_rect_over_sq"] - 2.125) < 1e-9
    assert diag["rect_dram_mb"] / diag["square_dram_mb"] > 1.85
    print(
        f"[PASS] Graveyard probes: wide_vocab RM={shapes['wide_vocab_4096x16384']['row_major']['l2_hit_rate']*100:.2f}%, "
        f"tall_prefill CM={shapes['tall_prefill_16384x4096']['col_major']['l2_hit_rate']*100:.2f}%, "
        f"skinny 32x512 DRAM={diag['rect_dram_mb']:.1f} MB vs square 128x128={diag['square_dram_mb']:.1f} MB "
        f"({diag['rect_dram_mb']/diag['square_dram_mb']:.2f}x)"
    )

    dt = time.perf_counter() - t0
    print(f"[PASS] L2Swizzle-TileOpt verification suite complete in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
