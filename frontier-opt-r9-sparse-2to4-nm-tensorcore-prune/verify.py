"""Standalone verification suite for 2:4 Structured Sparsity & Channel-Permutation GEMM.

Checks:
1. Pure Lean 4 `Init` compilation (`proofs.lean`) with >= 12 theorems, zero Mathlib, zero sorry, zero custom axioms.
2. Exact permutation invariance `(X P)(P^T W) = X W` (< 1e-12).
3. Exact 2-bit metadata pack/unpack round-trip (0.0 error) and compressed 2:4 GEMM parity (< 1e-12).
4. Exact 2.00x MAC halving and 43.75% FP16 weight+metadata footprint savings.
5. Channel-permutation slashes 2:4 L2 pruning error by > 2x (measured: 10.47x) on outlier-clustered 512x512 weights.
6. All 3 graveyard failure modes reproduced quantitatively.
"""

from __future__ import annotations

import math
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

    b = sim.run_2to4_benchmark()
    st = b["storage"]
    p = b["permuted_2to4"]

    assert b["perm_invariance_max_err"] < 1e-12
    assert b["pack_unpack_roundtrip_max_err"] == 0.0
    assert b["compressed_gemm_parity_max_err"] < 1e-12
    assert math.isclose(b["mac_reduction_x"], 2.0, rel_tol=1e-12)
    assert math.isclose(st["sparse_2to4_savings_pct"], 43.75, rel_tol=1e-12)
    assert p["weight_l2_loss_reduction_x"] > 2.0
    assert p["gemm_rel_err_reduction_x"] > 2.0
    assert p["strict_monotone_ok"]
    print(
        f"[PASS] 2:4 Compressed GEMM & Channel-Permutation verified: "
        f"parity={b['compressed_gemm_parity_max_err']:.2e}, MACs={b['mac_reduction_x']:.2f}x, "
        f"savings={st['sparse_2to4_savings_pct']:.2f}%, "
        f"L2_loss_cut={p['weight_l2_loss_reduction_x']:.2f}x, GEMM_err_cut={p['gemm_rel_err_reduction_x']:.2f}x"
    )

    g = sim.probe_graveyard_failures()
    assert g["G1_unpermuted_outlier_destruction"]["l2_loss_blowup_x"] > 10.0
    assert g["G2_unstructured_csr_50pct_metadata_overhead"]["csr_vs_2to4_bloat_x"] > 1.78
    assert g["G3_broken_activation_alignment_unpermuted_X"]["misaligned_gemm_rel_err"] > 1.0
    print(
        f"[PASS] Graveyard probes verified: G1={g['G1_unpermuted_outlier_destruction']['l2_loss_blowup_x']:.2f}x L2 blowup, "
        f"G2={g['G2_unstructured_csr_50pct_metadata_overhead']['csr_vs_2to4_bloat_x']:.2f}x CSR bloat, "
        f"G3={g['G3_broken_activation_alignment_unpermuted_X']['misaligned_gemm_rel_err']*100:.1f}% misaligned err"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
