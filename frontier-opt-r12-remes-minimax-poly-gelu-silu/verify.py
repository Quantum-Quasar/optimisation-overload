"""
Standalone Verification Script for Remez Minimax Polynomial & Rational Padé
Approximation of GELU / SiLU / Exp (`frontier-opt-r12-remes-minimax-poly-gelu-silu`).

Checks:
  1. Pure Lean 4 `proofs.lean` compiles cleanly via `/home/spark/.elan/bin/lean proofs.lean`
     with >= 12 theorems, zero `sorry`, zero custom `axiom`, and zero `Mathlib` imports.
  2. Exact Remez equioscillation convergence (`equiosc_ratio < 1.001`) and exact `n + 1`
     sign alternations across `n + 2` extrema for exp, erf/x, GELU, and SiLU.
  3. > 10x lower L_inf error vs same-degree Taylor (and strict win over Chebyshev truncation).
  4. Even/odd symmetry FMA halving (`len(coeffs_u) - 1 == full_deg // 2`).
  5. < 1e-6 accuracy across full domains for range-reduced exp ([-20, 20]),
     2-segment even-symmetric GELU ([-10, 10]), and range-reduced SiLU ([-20, 20]),
     plus Padé [3/3] < 1e-8 on [-ln(2)/2, ln(2)/2].
  6. Graveyard diagnostics confirm Taylor blowup, Lagrange oscillation, and degree > 40
     needed for un-reduced exp(x) at x = 20.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import RemezResult, run_full_benchmark

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check_lean_proofs() -> int:
    proofs_path = ROOT / "proofs.lean"
    assert proofs_path.exists(), "proofs.lean missing"
    code = strip_lean_comments(proofs_path.read_text(encoding="utf-8"))

    assert not re.search(r"\bimport\s+Mathlib\b", code), "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", code), "sorry forbidden"
    assert not re.search(r"\baxiom\b", code), "custom axiom forbidden"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, str(proofs_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")
    return len(theorems)


def main() -> int:
    n_theorems = check_lean_proofs()
    print(f"[PASS] Lean 4 pure Init proofs compiled cleanly ({n_theorems} theorems, 0 sorry, 0 axioms)")

    res = run_full_benchmark()

    # 1. Equioscillation convergence & sign-alternation check
    for key in ["exp_d4_remez", "exp_d5_remez", "erf_u_remez", "gelu_even_remez", "gelu_seg1", "gelu_seg2", "silu_even_remez"]:
        rr: RemezResult = res[key]
        assert rr.equiosc_ratio < 1.001, f"{rr.name} equioscillation ratio {rr.equiosc_ratio} >= 1.001"
        assert rr.sign_alternations == rr.degree + 1, (
            f"{rr.name} expected {rr.degree + 1} sign alternations, got {rr.sign_alternations}"
        )
    print("[PASS] All 7 Remez fits converged to exact equioscillation (ratio < 1.001, n+1 sign alternations)")

    # 2. > 10x lower L_inf error vs same-degree Taylor & strictly beats Chebyshev truncation
    e4: RemezResult = res["exp_d4_remez"]
    e5: RemezResult = res["exp_d5_remez"]
    assert res["exp_d4_taylor_err"] / e4.max_err > 10.0
    assert res["exp_d5_taylor_err"] / e5.max_err > 10.0
    assert e4.max_err < res["exp_d4_cheb_err"]
    assert e5.max_err < res["exp_d5_cheb_err"]

    er6: RemezResult = res["erf_u_remez"]
    assert res["erf_u_taylor_err"] / er6.max_err > 100.0
    assert er6.max_err < res["erf_u_cheb_err"]

    assert res["gelu_taylor_err"] / res["gelu_remez_1seg_err"] > 100.0
    assert res["gelu_remez_1seg_err"] < res["gelu_cheb_1seg_err"]
    print(
        f"[PASS] L_inf dominance: exp deg=5 ({res['exp_d5_taylor_err']/e5.max_err:.1f}x vs Taylor), "
        f"erf/x ({res['erf_u_taylor_err']/er6.max_err:.0f}x vs Taylor), "
        f"GELU ({res['gelu_taylor_err']/res['gelu_remez_1seg_err']:.2e}x vs Taylor)"
    )

    # 3. < 1e-6 accuracy across GELU / SiLU / exp + Padé [3/3] < 1e-8
    assert res["exp_full_max_rel_err"] < 1e-6, f"exp rel err {res['exp_full_max_rel_err']}"
    assert res["gelu_2seg_err"] < 1e-6, f"GELU 2-seg err {res['gelu_2seg_err']}"
    assert res["silu_full_err"] < 1e-6, f"SiLU full err {res['silu_full_err']}"
    assert res["pade_33_err"] < 1e-8, f"Padé [3/3] err {res['pade_33_err']}"
    print(
        f"[PASS] Sub-1e-6 fp32 accuracy: exp={res['exp_full_max_rel_err']:.2e}, "
        f"GELU={res['gelu_2seg_err']:.2e}, SiLU={res['silu_full_err']:.2e}, "
        f"Padé[3/3]={res['pade_33_err']:.2e}"
    )

    # 4. Symmetry FMA halving check
    assert len(res["gelu_seg1"].coeffs) - 1 == 9  # degree 18 even poly -> 9 FMAs
    assert len(res["gelu_even_remez"].coeffs) - 1 == 10  # degree 20 even poly -> 10 FMAs
    assert res["perf"]["speedup_vs_exact_erf"] > 2.0
    assert res["perf"]["speedup_even_vs_full_horner"] > 1.1
    print(
        f"[PASS] Even-symmetry FMA halving: 9 FMAs vs 18 FMAs "
        f"({res['perf']['speedup_even_vs_full_horner']:.2f}x faster Horner, "
        f"{res['perf']['speedup_vs_exact_erf']:.1f}x faster than exact erf)"
    )

    # 5. Graveyard diagnostics
    gy = res["graveyard"]
    assert gy["taylor_erf_deg13_max_err"] > 10.0
    assert gy["equispaced_lagrange_gelu_deg16_max_err"] > 0.01
    assert gy["unreduced_exp_deg_for_1e6_at_20"] > 40
    print(f"[PASS] Graveyard checks verified: {gy}")

    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
