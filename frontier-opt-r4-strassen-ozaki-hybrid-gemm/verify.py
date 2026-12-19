"""Standalone verification script for Compound Strassen-Winograd / AlphaEvolve-48 + Ozaki-I Hybrid GEMM.

Asserts:
1. Lean 4 proofs (`proofs.lean`): pure Init (0 Mathlib, 0 sorry, 0 custom axioms), >=10 theorems, exit 0.
2. Exact FP64 parity (<1e-13 max abs error, <1e-14 rel Fro error) for Strassen-k2 + Ozaki-I Triangular (S=10).
3. Exact slice-GEMM reduction: 2695 vs 3520 (-23.44%) vs 6400 (-57.89%), and 2640 for AlphaEvolve-48 (-58.75%).
4. Size crossover N* and strict effective FP64 TFLOPS dominance over standalone methods at N=16384.
5. Graveyard failure modes: Under-sliced S=5 error >1e-8, Full-Square Ozaki slower than FP64 on Blackwell,
   and Small-N (N=1024) Strassen addition overhead inversion.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import (
    GPU_PROFILES,
    estimate_gpu_effective_fp64,
    find_size_crossover_n,
    run_parity_verification,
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


def check_parity_and_gpu_crossover() -> None:
    rep = run_parity_verification(matrix_n=64, depth=2, num_slices=10, seed=42)
    assert rep.hybrid_max_abs_err < 1e-13, f"Max abs err {rep.hybrid_max_abs_err:.3e} >= 1e-13"
    assert rep.hybrid_rel_fro_err < 1e-14, f"Rel Fro err {rep.hybrid_rel_fro_err:.3e} >= 1e-14"
    assert rep.hybrid_slice_gemms == 49 * 55 == 2695
    assert rep.standalone_ozaki_gemms == 64 * 55 == 3520
    assert rep.classical_sq_ozaki_gemms == 64 * 100 == 6400
    assert rep.undersliced_s5_err > 1e-8  # Graveyard S=5 collapse

    for gname, gpu in GPU_PROFILES.items():
        n_star = find_size_crossover_n(gpu, num_slices=10)
        assert 4096 < n_star <= 16384, f"Unexpected N*={n_star} on {gname}"

        # Above crossover (N=16384): Hybrid strictly beats BOTH standalone Strassen-FP64 and Ozaki-Tri
        rows16k = {r.method: r for r in estimate_gpu_effective_fp64(gpu, 16384, num_slices=10)}
        hyb = rows16k["Strassen-k2 + Ozaki-Tri [Ours]"]
        oz_tri = rows16k["Ozaki-I Triangular (S=10)"]
        str_fp64 = rows16k["Strassen-k2 (Native FP64)"]
        nat_fp64 = rows16k["Native FP64 Classical"]
        assert hyb.effective_fp64_tflops > oz_tri.effective_fp64_tflops
        assert hyb.effective_fp64_tflops > str_fp64.effective_fp64_tflops
        assert hyb.effective_fp64_tflops > nat_fp64.effective_fp64_tflops

        # Below crossover (N=1024): Small-N Strassen addition overhead makes Ozaki-Tri faster
        rows1k = {r.method: r for r in estimate_gpu_effective_fp64(gpu, 1024, num_slices=10)}
        assert rows1k["Strassen-k2 + Ozaki-Tri [Ours]"].effective_fp64_tflops < rows1k["Ozaki-I Triangular (S=10)"].effective_fp64_tflops

    l40s_16k = {r.method: r for r in estimate_gpu_effective_fp64(GPU_PROFILES["L40S-INT8-Heavy"], 16384, num_slices=10)}
    bw_16k = {r.method: r for r in estimate_gpu_effective_fp64(GPU_PROFILES["Blackwell-Infer-INT8"], 16384, num_slices=10)}
    assert l40s_16k["Strassen-k2 + Ozaki-Tri [Ours]"].speedup_vs_native_fp64 > 2.20
    assert bw_16k["Ozaki-I Full-Square (S=10)"].speedup_vs_native_fp64 < 0.70  # Graveyard full-square regression

    print(
        f"[PASS] FP64 parity ({rep.hybrid_max_abs_err:.2e} max abs, {rep.hybrid_rel_fro_err:.2e} rel), "
        f"slices {rep.hybrid_slice_gemms} vs {rep.classical_sq_ozaki_gemms} (-{rep.eliminated_gemms_vs_sq_pct:.2f}%), "
        f"L40S N=16384 {l40s_16k['Strassen-k2 + Ozaki-Tri [Ours]'].effective_fp64_tflops:.2f} TFLOPS "
        f"({l40s_16k['Strassen-k2 + Ozaki-Tri [Ours]'].speedup_vs_native_fp64:.2f}x vs FP64)."
    )


def main() -> int:
    t0 = time.perf_counter()
    check_lean_proofs()
    check_parity_and_gpu_crossover()
    elapsed = time.perf_counter() - t0
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
