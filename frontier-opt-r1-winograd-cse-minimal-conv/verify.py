"""
Verification suite for frontier-opt-r1-winograd-cse-minimal-conv.
Checks:
  Gate 1: Exact FP64 parity (< 1e-11) vs scipy.signal.correlate2d & CSE transform parity
  Gate 2: Exact multiplication reductions (2.25x, 4.00x), CSE add savings (-25%/-60%), & BLAS speedup
  Gate 3: Vandermonde conditioning monotonicity & FP16 breakdown of integer F(6x6, 3x3)
  Gate 4: Pure Lean 4 core formal proofs (>= 8 theorems, 0 sorry, 0 axioms, no Mathlib)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import sim


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 block comments /- ... -/ and line comments -- ..."""
    out = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    out = re.sub(r"--[^\n]*", "", out)
    return out


def verify_lean_proofs(lean_path: str) -> int:
    with open(lean_path, "r", encoding="utf-8") as f:
        code = strip_lean_comments(f.read())

    for forbidden in ("import Mathlib", "sorry", "axiom "):
        assert forbidden not in code, f"Forbidden token found in proofs.lean: {forbidden!r}"

    theorems = re.findall(r"\btheorem\s+([A-Za-z0-9_']+)", code)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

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
    print("=== Verification: frontier-opt-r1-winograd-cse-minimal-conv ===")

    res = sim.run_benchmark(seed=2026)

    # Gate 1: Exact FP64 parity (< 1e-11) & CSE transform parity (< 1e-12)
    sp = res["scipy_parity"]
    cp = res["cse_parity"]
    assert sp["direct_vs_scipy_max_err"] < 1e-11
    assert sp["f2x2_cse_vs_scipy_max_err"] < 1e-11
    assert sp["f4x4_cse_vs_scipy_max_err"] < 1e-11
    assert cp["f2x2_bt_cse_max_err"] < 1e-12
    assert cp["f4x4_bt_cse_max_err"] < 1e-12
    assert cp["f4x4_g_cse_max_err"] < 1e-12
    assert cp["f4x4_at_cse_max_err"] < 1e-12
    print(
        f"[PASS] Gate 1 (Exact FP64 & CSE Parity): "
        f"F(2x2)={sp['f2x2_cse_vs_scipy_max_err']:.2e}, "
        f"F(4x4)={sp['f4x4_cse_vs_scipy_max_err']:.2e} (<1e-11), "
        f"B^T_CSE={cp['f4x4_bt_cse_max_err']:.2e}"
    )

    # Gate 2: Multiplication reduction, CSE addition savings, and real BLAS GEMM speedup
    ops = res["ops"]
    timing = res["timing"]
    assert abs(ops["f2x2_3x3_cse"]["mult_ratio"] - 2.25) < 1e-9
    assert abs(ops["f4x4_3x3_cse"]["mult_ratio"] - 4.00) < 1e-9
    bt_sparse_ratio = ops["f4x4_3x3_cse"]["bt_adds_cse"] / ops["f4x4_3x3_cse"]["bt_adds_sparse"]
    bt_dense_ratio = ops["f4x4_3x3_cse"]["bt_adds_cse"] / ops["f4x4_3x3_cse"]["bt_adds_dense"]
    assert abs(bt_sparse_ratio - 0.75) < 1e-9
    assert abs(bt_dense_ratio - 0.40) < 1e-9
    assert timing["fp32_rel_l2_f2x2_cse"] < 1e-5
    assert timing["fp32_rel_l2_f4x4_cse"] < 1e-4
    assert timing["gemm_speedup_f4x4_vs_direct"] > 1.30
    print(
        f"[PASS] Gate 2 (FLOP/CSE/BLAS Savings): "
        f"F(2x2)=2.25x mults, F(4x4)=4.00x mults, "
        f"B^T CSE=-25% sparse/-60% dense, "
        f"BLAS GEMM speedup={timing['gemm_speedup_f4x4_vs_direct']:.2f}x"
    )

    # Gate 3: Vandermonde conditioning & FP16 precision degradation
    vm = res["vandermonde"]
    k2 = vm["F(2x2, 3x3)"]["cond_BT"]
    k4 = vm["F(4x4, 3x3)"]["cond_BT"]
    k6f = vm["F(6x6, 3x3) [frac]"]["cond_BT"]
    k6i = vm["F(6x6, 3x3) [int]"]["cond_BT"]
    assert k2 < k4 < k6f < k6i
    assert vm["F(2x2, 3x3)"]["rel_l2_fp64"] < 1e-11
    assert vm["F(4x4, 3x3)"]["rel_l2_fp64"] < 1e-11
    assert vm["F(6x6, 3x3) [int]"]["rel_l2_fp64"] < 1e-11
    assert vm["F(2x2, 3x3)"]["rel_l2_fp16"] < 2e-3
    assert vm["F(4x4, 3x3)"]["rel_l2_fp16"] < 1e-2
    assert vm["F(6x6, 3x3) [int]"]["rel_l2_fp16"] > 0.50
    print(
        f"[PASS] Gate 3 (Vandermonde Conditioning): "
        f"k(B^T) {k2:.2f} < {k4:.2f} < {k6f:.2f} < {k6i:.2f}; "
        f"FP16 RelL2: F(2x2)={vm['F(2x2, 3x3)']['rel_l2_fp16']:.2e}, "
        f"F(4x4)={vm['F(4x4, 3x3)']['rel_l2_fp16']:.2e}, "
        f"F(6x6)[int]={vm['F(6x6, 3x3) [int]']['rel_l2_fp16']:.2e} (collapse)"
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
