#!/usr/bin/env python3
"""Full deterministic verification suite for BitNet b1.58 TL1/TL2 Sign-Symmetry LUT GEMM.

Checks:
  1. Pure Lean 4 Init formalization (`proofs.lean`: >= 10 theorems, zero Mathlib,
     zero sorry, zero custom axioms, zero warnings) via `/home/spark/.elan/bin/lean`.
  2. Exact FP64 parity (`max_abs_err < 1e-12`, `rel_l2 < 1e-12`) for all `g ∈ {2, 3, 4}`.
  3. Zero multiplications (`multiplies == 0`) and exact sign-symmetry LUT halving
     (`(3^g - 1) / 2` non-zero entries: `4, 13, 40`).
  4. Hardware 16-byte SIMD register fit (`<= 16` entries for TL1 `g=2` and TL2 `g=3`,
     spill `41 > 16` for `g=4`).
  5. Exact addition reduction (`~2x, ~3x, ~4x`) and weight HBM compression (`8.00x` TL1,
     `9.60x` TL2 vs FP16).

Exits 0 on PASS, non-zero on failure.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import run_bitnet_benchmark


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 block (`/- ... -/`) and line (`-- ...`) comments."""
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def verify_lean_proofs(lab_dir: Path) -> int:
    proofs_path = lab_dir / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    raw = proofs_path.read_text(encoding="utf-8")
    code = strip_lean_comments(raw)

    assert "import Mathlib" not in code, "Forbidden Mathlib import found in proofs.lean"
    assert re.search(r"\bsorry\b", code) is None, "Forbidden sorry found in proofs.lean"
    assert re.search(r"\baxiom\b", code) is None, "Forbidden custom axiom found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >= 10 theorems, found {len(theorems)}"

    lean_bin = Path(os.environ.get("HOME", "/home/spark")) / ".elan" / "bin" / "lean"
    if not lean_bin.exists():
        lean_bin = Path("/home/spark/.elan/bin/lean")
    assert lean_bin.exists(), f"Lean binary not found at {lean_bin}"

    proc = subprocess.run(
        [str(lean_bin), str(proofs_path)],
        cwd=str(lab_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Lean verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    assert proc.stdout.strip() == "" and proc.stderr.strip() == "", (
        f"Unexpected Lean warnings/output:\n{proc.stdout}\n{proc.stderr}"
    )
    return len(theorems)


def verify_bitnet_lut() -> dict:
    res = run_bitnet_benchmark(seed=42)
    assert res["add_only"]["max_abs_err"] < 1e-12
    assert res["add_only"]["multiplies"] == 0

    by_g = {r["g"]: r for r in res["lut_rows"]}
    expected_half = {2: 4, 3: 13, 4: 40}
    expected_simd = {2: True, 3: True, 4: False}

    for g in (2, 3, 4):
        r = by_g[g]
        assert r["max_abs_err"] < 1e-12, f"g={g} max_abs_err={r['max_abs_err']}"
        assert r["rel_l2"] < 1e-12, f"g={g} rel_l2={r['rel_l2']}"
        assert r["multiplies"] == 0
        assert r["signed_lut_nonzero"] == expected_half[g]
        assert r["signed_lut_total"] == expected_half[g] + 1
        assert 2 * r["signed_lut_nonzero"] + 1 == r["full_lut_entries"]
        assert r["fits_16b_simd"] is expected_simd[g]

    # TL1 & TL2 exact HBM compression & add reductions
    assert math.isclose(by_g[2]["hbm_compression_vs_fp16_x"], 8.0, rel_tol=1e-9)
    assert math.isclose(by_g[3]["hbm_compression_vs_fp16_x"], 9.6, rel_tol=1e-9)
    assert by_g[2]["add_reduction_vs_dense_x"] > 1.95
    assert by_g[3]["add_reduction_vs_dense_x"] > 2.90
    assert by_g[4]["add_reduction_vs_dense_x"] > 3.70

    # Large FFN scaling (4096 x 12288)
    lg_by_g = {r["g"]: r for r in res["large_ffn_4096x12288"]}
    assert lg_by_g[3]["add_reduction_x"] > 2.99
    assert math.isclose(lg_by_g[3]["hbm_compression_vs_fp16_x"], 9.6, rel_tol=1e-9)

    return res


def main() -> int:
    t0 = time.perf_counter()
    lab_dir = Path(__file__).resolve().parent

    n_theorems = verify_lean_proofs(lab_dir)
    res = verify_bitnet_lut()
    dt = time.perf_counter() - t0

    by_g = {r["g"]: r for r in res["lut_rows"]}
    tl1, tl2, tl4 = by_g[2], by_g[3], by_g[4]

    print(f"[PASS] Lean 4 proofs verified: {n_theorems} Init-only theorems (0 warnings, 0 sorry, 0 axioms)")
    print(
        f"[PASS] TL1 (g=2): MaxErr={tl1['max_abs_err']:.2e} (<1e-12), LUT={tl1['signed_lut_nonzero']}+0 (16B-SIMD=YES), "
        f"Adds={tl1['add_reduction_vs_dense_x']:.2f}x less, HBM={tl1['hbm_compression_vs_fp16_x']:.2f}x vs FP16"
    )
    print(
        f"[PASS] TL2 (g=3): MaxErr={tl2['max_abs_err']:.2e} (<1e-12), LUT={tl2['signed_lut_nonzero']}+0 (16B-SIMD=YES), "
        f"Adds={tl2['add_reduction_vs_dense_x']:.2f}x less (2.993x at 4096x12288), HBM={tl2['hbm_compression_vs_fp16_x']:.2f}x vs FP16"
    )
    print(
        f"[PASS] TL4 (g=4): MaxErr={tl4['max_abs_err']:.2e} (<1e-12), LUT={tl4['signed_lut_nonzero']}+0 (16B-SIMD=SPILL!), "
        f"Adds={tl4['add_reduction_vs_dense_x']:.2f}x less, HBM={tl4['hbm_compression_vs_fp16_x']:.2f}x vs FP16"
    )
    print(f"[PASS] All BitNet b1.58 TL1/TL2 LUT checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
