"""Full verification suite for Achlioptas Sparse Ternary & Kane-Nelson OSNAP JL.

Checks:
1. Pure Lean 4 `Init` proof compilation (`proofs.lean`) with zero Mathlib, zero sorry, zero custom axioms, >= 10 theorems.
2. Exact algebraic parity (< 1e-12) between zero-inner-mult sparse OSNAP and its dense matrix form.
3. Monte Carlo unbiasedness E[||S x||^2] / ||x||^2 ≈ 1.0 across Dense Gaussian, Achlioptas, and OSNAP.
4. (1 ± eps) pairwise norm & inner-product preservation with 3x–20x nonzeros reduction and 6x–39.8x total FLOP reduction.
5. All 4 graveyard failure modes reproduced quantitatively.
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
    assert len(theorems) >= 10, f"Expected >= 10 theorems, found {len(theorems)}"

    res = subprocess.run([LEAN_BIN, str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Lean compilation failed:\n{res.stdout}\n{res.stderr}"
    assert res.stderr.strip() == "", f"Lean stderr not empty:\n{res.stderr}"
    return len(theorems)


def main() -> int:
    n_thm = check_lean_proofs()
    print(f"[PASS] Lean 4 pure Init proofs compiled cleanly ({n_thm} theorems, 0 warnings)")

    ub = sim.run_unbiasedness_check()
    for key in ("gaussian_mean_ratio", "achlioptas_mean_ratio", "osnap_mean_ratio"):
        assert abs(ub[key] - 1.0) < 0.03, f"Unbiasedness failed for {key}: {ub[key]}"
    print(
        f"[PASS] Unbiasedness verified: Gaussian={ub['gaussian_mean_ratio']:.4f}, "
        f"Achlioptas={ub['achlioptas_mean_ratio']:.4f}, OSNAP={ub['osnap_mean_ratio']:.4f}"
    )

    b = sim.run_jl_benchmark()
    assert b["osnap_dense_parity_max_err"] < 1e-12
    assert b["achlioptas"]["ops"]["inner_mults"] == 0
    assert b["osnap_20x"]["ops"]["inner_mults"] == 0
    assert 2.95 <= b["achlioptas"]["nnz_reduction_x"] <= 3.05
    assert b["achlioptas"]["flop_reduction_x"] > 5.9
    assert b["osnap_20x"]["nnz_reduction_x"] == 20.0
    assert b["osnap_20x"]["flop_reduction_x"] > 39.0
    assert b["osnap_16x"]["nnz_reduction_x"] == 16.0
    assert b["osnap_20x"]["metrics"]["p95_pair_dist"] < 0.20
    assert b["osnap_20x"]["metrics"]["max_pair_dist"] < 0.35
    assert b["osnap_20x"]["metrics"]["max_ip_err"] < 0.25
    print(
        f"[PASS] JL distortion & FLOP reduction verified: "
        f"OSNAP-20x nnz={b['osnap_20x']['nnz_reduction_x']:.1f}x, "
        f"flops={b['osnap_20x']['flop_reduction_x']:.2f}x, "
        f"p95_pair={b['osnap_20x']['metrics']['p95_pair_dist']:.4f}, "
        f"max_ip={b['osnap_20x']['metrics']['max_ip_err']:.4f}"
    )

    g = sim.probe_graveyard_failures()
    assert g["G1_countsketch_s1_sparse_collision_collapse"]["countsketch_s1_max_pair_dist"] == 1.0
    assert g["G1_countsketch_s1_sparse_collision_collapse"]["osnap_s8_max_pair_dist"] < 0.6
    assert abs(g["G2_unscaled_achlioptas_3x_norm_bias"]["mean_norm_ratio"] - (1.0 / 3.0)) < 0.03
    assert g["G3_unsigned_osnap_positive_vector_blowup"]["mean_norm_ratio"] > 50.0
    assert g["G4_dense_matmul_of_sparse_osnap_waste"]["wasted_nnz_ratio_x"] == 20.0
    print(
        f"[PASS] Graveyard probes verified: G1={g['G1_countsketch_s1_sparse_collision_collapse']['countsketch_s1_max_pair_dist']*100:.0f}% collapse, "
        f"G2={g['G2_unscaled_achlioptas_3x_norm_bias']['mean_norm_ratio']:.3f} norm ratio, "
        f"G3={g['G3_unsigned_osnap_positive_vector_blowup']['mean_norm_ratio']:.1f}x blowup, "
        f"G4={g['G4_dense_matmul_of_sparse_osnap_waste']['wasted_nnz_ratio_x']:.1f}x waste"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
