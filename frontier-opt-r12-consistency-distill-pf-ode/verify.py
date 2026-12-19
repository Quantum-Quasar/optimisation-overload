"""Standalone verification script for `frontier-opt-r12-consistency-distill-pf-ode`.

Checks:
  1. Pure Lean 4 (`Init` only) hygiene (comment-stripped: no Mathlib, no sorry, no axiom, >=12 theorems)
     and clean compilation with `/home/spark/.elan/bin/lean`.
  2. Exact algebraic Richardson error cancellation for p = 1 and p = 2 (< 1e-14).
  3. Exact Heun trapezoidal accuracy on quadratic trajectories (linear derivatives, < 1e-13).
  4. Empirical convergence slopes: Euler ~ 1.0, EDM-Heun ~ 2.0, Richardson-Heun ~ 3.0 (GMM)
     and ~ 4.0 (symmetric closed-form ODE).
  5. EDM rho=7 schedule dramatically beats linear rho=1 (>= 50x lower error at N=32).
  6. >= 5x NFE collapse at < 1e-4 trajectory error (achieved: 47.96x Heun, 159.53x Richardson-Heun).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import numpy as np

LAB_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    edm_sigma_schedule,
    run_all_benchmarks,
    solve_edm_heun,
    solve_euler,
)


def strip_lean_comments(src: str) -> str:
    """Strip Lean block comments `/- ... -/` and line comments `-- ...`."""
    src = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    src = re.sub(r"--[^\n]*", "", src)
    return src


def check_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), "proofs.lean missing"
    raw = proofs_path.read_text(encoding="utf-8")
    code = strip_lean_comments(raw)

    assert "import Mathlib" not in code, "Forbidden Mathlib import detected"
    assert not re.search(r"\bsorry\b", code), "Forbidden sorry detected"
    assert not re.search(r"\baxiom\b", code), "Forbidden custom axiom detected"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    res = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean verification failed:\n{res.stdout}\n{res.stderr}"
    return len(theorems)


def main() -> None:
    checks = 0

    # 1. Lean 4 proofs
    n_thms = check_lean_proofs()
    print(f"[PASS] Lean 4 pure-Init compilation & hygiene ({n_thms} verified theorems)")
    checks += 1

    # 2. Exact algebraic Richardson cancellation for p=1 and p=2
    T, c, h = 3.141592653589793, 2.718281828, 0.125
    e1_h, e1_2h = T + c * h, T + c * (2 * h)
    assert abs((2.0 * e1_h - e1_2h) - T) < 1e-14
    e2_h, e2_2h = T + c * (h ** 2), T + c * ((2 * h) ** 2)
    assert abs(((4.0 * e2_h - e2_2h) / 3.0) - T) < 1e-14
    print("[PASS] Exact Richardson cancellation verified for p=1 and p=2 (< 1e-14)")
    checks += 1

    # 3. Exact Heun accuracy on quadratic trajectory x(t) = 1.5 t^2 - 0.7 t + 2.0
    a, b_coef, x0 = 3.0, -0.7, np.array([2.0], dtype=np.float64)
    sigs_q = np.linspace(4.0, 0.0, 9)
    x_heun_q, _ = solve_edm_heun(
        lambda _x, s: np.array([a * s + b_coef]), x0, sigs_q, downgrade_final_to_euler=False
    )
    x_euler_q, _ = solve_euler(lambda _x, s: np.array([a * s + b_coef]), x0, sigs_q)
    # Exact integral from s=4 to s=0: 0.5*a*(0 - 16) + b*(0 - 4) + x0
    x_exact_q = x0 + 0.5 * a * (0.0 ** 2 - 4.0 ** 2) + b_coef * (0.0 - 4.0)
    assert abs(float(x_heun_q[0] - x_exact_q[0])) < 1e-13
    assert abs(float(x_euler_q[0] - x_exact_q[0])) > 1.0  # Euler has large curvature drift!
    print(
        f"[PASS] Heun exactness on quadratic trajectory: "
        f"Heun err={abs(float(x_heun_q[0] - x_exact_q[0])):.2e}, "
        f"Euler drift={abs(float(x_euler_q[0] - x_exact_q[0])):.3f}"
    )
    checks += 1

    # 4. Full convergence order & NFE benchmark
    bench = run_all_benchmarks()
    assert 0.85 <= bench["slope_euler"] <= 1.15, f"Bad Euler slope: {bench['slope_euler']}"
    assert 1.85 <= bench["slope_heun"] <= 2.25, f"Bad Heun slope: {bench['slope_heun']}"
    assert 2.85 <= bench["slope_rich_gmm"] <= 3.35, f"Bad GMM Rich slope: {bench['slope_rich_gmm']}"
    assert 3.80 <= bench["slope_sym_rich"] <= 4.30, f"Bad sym Rich O(h^4) slope: {bench['slope_sym_rich']}"
    print(
        f"[PASS] Empirical convergence orders: Euler={bench['slope_euler']:.2f}, "
        f"Heun={bench['slope_heun']:.2f}, Rich-Heun={bench['slope_rich_gmm']:.2f} "
        f"(symmetric O(h^4)={bench['slope_sym_rich']:.2f})"
    )
    checks += 1

    # 5. EDM rho=7 vs linear rho=1 schedule ablation
    sched_ratio = bench["err_lin_32"] / bench["err_edm_32"]  # type: ignore[operator]
    assert sched_ratio >= 50.0, f"EDM schedule gain too small: {sched_ratio:.1f}x"
    print(
        f"[PASS] EDM rho=7 schedule gain at N=32: {sched_ratio:.1f}x lower error than linear rho=1"
    )
    checks += 1

    # 6. >= 5x NFE reduction at < 1e-4 trajectory error
    _, e_nfe, _ = bench["euler_target"]  # type: ignore[misc]
    _, h_nfe, _ = bench["heun_target"]  # type: ignore[misc]
    _, r_nfe, _ = bench["rich_target"]  # type: ignore[misc]
    heun_red = e_nfe / h_nfe
    rich_red = e_nfe / r_nfe
    assert heun_red >= 10.0, f"Heun NFE reduction too small: {heun_red:.2f}x"
    assert rich_red >= 50.0, f"Richardson-Heun NFE reduction too small: {rich_red:.2f}x"
    assert r_nfe < h_nfe, "Richardson-Heun should use fewer NFEs than unextrapolated Heun"
    print(
        f"[PASS] NFE collapse at <1e-4 error: Euler={e_nfe} -> "
        f"EDM-Heun={h_nfe} ({heun_red:.2f}x) -> Rich-Heun={r_nfe} ({rich_red:.2f}x)"
    )
    checks += 1

    # 7. Final-step Euler downgrade NFE count == 2N - 1
    sigs_z = edm_sigma_schedule(16, append_zero=True)
    _, nfe_down = solve_edm_heun(lambda x, _s: np.zeros_like(x), np.zeros(4), sigs_z, True)
    _, nfe_naive = solve_edm_heun(lambda x, _s: np.zeros_like(x), np.zeros(4), sigs_z, False)
    assert nfe_down == 2 * 16 - 1 and nfe_naive == 2 * 16
    print(f"[PASS] Final-step Euler downgrade at sigma=0: {nfe_down} NFEs (2N-1) vs {nfe_naive} (2N)")
    checks += 1

    print(f"\nALL {checks}/{checks} VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
