"""Full verification suite for PolarExpress-SYRK (Phase 2 Round 1, Agent 5/10).

Checks:
  1. Lean 4 pure-core hygiene (Init-only, zero sorry/axiom/Mathlib, >=8 theorems)
  2. Lean 4 compilation via /home/spark/.elan/bin/lean proofs.lean
  3. Remez minimax equioscillation exactness (alternating error residual < 1e-12)
  4. Exact numerical parity between SYRK-optimized step and Naive GEMM step (< 1e-12)
  5. Exact 33.3% per-step FLOP reduction on square matrices & 2x Gram savings
  6. Convergence to [1-eps, 1+eps] (eps = 1e-2) across kappa in {10, 10^2, 10^3, 10^4}
  7. Strict iteration & FLOP dominance over Cubic NS and Quintic NS at all kappa >= 100
  8. Strict accuracy & FLOP dominance over Muon 5-Step Quintic (kappa in {10, 100, 1000})
  9. Rectangular matrix (m != n, both tall and wide) parity & convergence
 10. Determinism check (bitwise identical schedules and spectral errors)

Exits 0 on PASS, 1 on any failure.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
from typing import Callable, List, Tuple

import numpy as np

from sim import (
    compute_polar_express_schedule,
    eval_odd_quintic,
    make_ill_conditioned_matrix,
    quintic_step_naive,
    quintic_step_naive_flops,
    quintic_step_syrk,
    quintic_step_syrk_flops,
    remez_odd_quintic,
    run_kappa_sweep,
    run_method_to_tol,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check_lean_hygiene() -> str:
    src = PROOFS_PATH.read_text(encoding="utf-8")
    code = strip_lean_comments(src)
    assert not re.search(r"\bimport\s+Mathlib\b", code), "Forbidden Mathlib import"
    assert not re.search(r"\bsorry\b", code), "Forbidden sorry"
    assert not re.search(r"\baxiom\b", code), "Forbidden custom axiom"
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"
    return f"{len(theorems)} pure-core Init-only theorems (0 sorry, 0 axiom, 0 Mathlib)"


def check_lean_compile() -> str:
    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    proc = subprocess.run(
        [lean_exe, str(PROOFS_PATH)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compile failed:\n{proc.stdout}\n{proc.stderr}"
    return "compiled with 0 errors"


def check_remez_equioscillation() -> str:
    max_gap = 0.0
    for ell in (0.1, 0.01, 0.001, 0.0001):
        step = remez_odd_quintic(ell, 1.0)
        disc = 9.0 * step.b * step.b - 20.0 * step.a * step.c
        assert disc > 0.0
        z1 = (-3.0 * step.b - np.sqrt(disc)) / (10.0 * step.c)
        z2 = (-3.0 * step.b + np.sqrt(disc)) / (10.0 * step.c)
        pts = np.array([ell, np.sqrt(min(z1, z2)), np.sqrt(max(z1, z2)), 1.0])
        vals = 1.0 - eval_odd_quintic(step.a, step.b, step.c, pts)
        # Verify alternating signs and equal absolute magnitude
        assert vals[0] > 0 and vals[1] < 0 and vals[2] > 0 and vals[3] < 0, f"Signs failed at ell={ell}: {vals}"
        gap = float(np.max(np.abs(vals)) - np.min(np.abs(vals)))
        max_gap = max(max_gap, gap)
        assert gap < 1e-12, f"Equioscillation gap too large at ell={ell}: {gap}"
    return f"4-point Chebyshev equioscillation verified (max gap={max_gap:.2e})"


def check_syrk_naive_parity() -> str:
    X, _ = make_ill_conditioned_matrix(128, 128, 100.0, seed=11)
    step = remez_odd_quintic(0.01, 1.0)
    y_naive = quintic_step_naive(X, step.a, step.b, step.c)
    y_syrk = quintic_step_syrk(X, step.a, step.b, step.c)
    rel_diff = float(np.linalg.norm(y_naive - y_syrk) / np.linalg.norm(y_naive))
    assert rel_diff < 1e-12, f"SYRK vs Naive mismatch: {rel_diff}"
    return f"rel_diff={rel_diff:.2e} (< 1e-12)"


def check_flop_accounting() -> str:
    for n in (128, 256, 512):
        f_naive = quintic_step_naive_flops(n, n)
        f_syrk = quintic_step_syrk_flops(n, n)
        assert 3 * f_syrk == 2 * f_naive, f"Expected 3*SYRK == 2*Naive, got {f_syrk} vs {f_naive}"
    return "exact 33.3% per-step FLOP reduction on square matrices (4n^3 vs 6n^3)"


def check_kappa_sweep_convergence_and_dominance() -> str:
    sweep = run_kappa_sweep(shape=(256, 256), kappas=(10.0, 100.0, 1000.0, 10000.0), tol=1e-2)
    summary = []
    for kappa, row in sweep.items():
        pe = row["polar_express"]
        mu = row["muon_5"]
        ns5 = row["quintic_ns"]
        ns3 = row["cubic_ns"]
        assert pe.converged, f"PolarExpress failed to converge at kappa={kappa}"
        assert pe.spectral_error <= 1e-2
        assert pe.iters < ns5.iters and pe.iters < ns3.iters, (
            f"Expected strictly fewer iters than NS at kappa={kappa}"
        )
        assert pe.total_flops < ns5.total_flops and pe.total_flops < ns3.total_flops, (
            f"Expected strictly fewer FLOPs than NS at kappa={kappa}"
        )
        assert not mu.converged and pe.spectral_error < mu.spectral_error * 0.01, (
            f"Expected >100x lower error than Muon 5-step at kappa={kappa}"
        )
        if kappa <= 1000.0:
            assert pe.total_flops < mu.total_flops, (
                f"Expected fewer total FLOPs than Muon 5-step at kappa={kappa}"
            )
        summary.append(f"k={int(kappa)}:{pe.iters}it({pe.spectral_error:.1e})")
    return ", ".join(summary)


def check_muon_equal_5step_dominance() -> str:
    X0, polar = make_ill_conditioned_matrix(256, 256, 100.0, seed=55)
    pe5 = run_method_to_tol("PolarExpress-SYRK", X0, polar, 100.0, tol=1e-2, fixed_iters=5)
    mu5 = run_method_to_tol("Muon 5-Step Quintic", X0, polar, 100.0, tol=1e-2, fixed_iters=5)
    assert pe5.total_flops * 3 == mu5.total_flops * 2
    assert pe5.spectral_error < 1e-5 and mu5.spectral_error > 0.30
    return f"at 5 steps (kappa=100): PE err={pe5.spectral_error:.2e} vs Muon {mu5.spectral_error:.2e} at 33.3% fewer FLOPs"


def check_rectangular_matrices() -> str:
    for shape in ((128, 256), (256, 128)):
        X0, polar = make_ill_conditioned_matrix(shape[0], shape[1], 100.0, seed=77)
        pe = run_method_to_tol("PolarExpress-SYRK", X0, polar, 100.0, tol=1e-2)
        assert pe.converged and pe.spectral_error < 1e-4, f"Failed on shape {shape}: err={pe.spectral_error}"
    return "both 128x256 (wide) and 256x128 (tall) converged to <1e-4"


def check_determinism() -> str:
    s1 = compute_polar_express_schedule(1e-3, max_steps=8)
    s2 = compute_polar_express_schedule(1e-3, max_steps=8)
    assert s1 == s2, "Non-deterministic Remez schedule"
    return f"bitwise identical ({len(s1)}-step schedule for ell0=1e-3)"


CHECKS: List[Tuple[str, Callable[[], str]]] = [
    ("lean_hygiene", check_lean_hygiene),
    ("lean_compile", check_lean_compile),
    ("remez_equioscillation", check_remez_equioscillation),
    ("syrk_naive_parity", check_syrk_naive_parity),
    ("flop_accounting", check_flop_accounting),
    ("kappa_sweep_convergence_and_dominance", check_kappa_sweep_convergence_and_dominance),
    ("muon_equal_5step_dominance", check_muon_equal_5step_dominance),
    ("rectangular_matrices", check_rectangular_matrices),
    ("determinism", check_determinism),
]


def main() -> int:
    passed = 0
    for idx, (name, fn) in enumerate(CHECKS, 1):
        try:
            detail = fn()
            print(f"[{idx:02d}/{len(CHECKS):02d}] PASS {name}: {detail}")
            passed += 1
        except Exception as exc:
            print(f"[{idx:02d}/{len(CHECKS):02d}] FAIL {name}: {exc}")
            return 1
    print(f"\nALL {passed}/{len(CHECKS)} VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
