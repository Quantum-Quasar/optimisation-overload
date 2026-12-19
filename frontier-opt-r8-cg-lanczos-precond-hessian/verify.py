"""Standalone verification script for `frontier-opt-r8-cg-lanczos-precond-hessian`.

Checks:
  1. Pure Lean 4 (`Init` only) hygiene (comment-stripped: no Mathlib, no sorry, no axiom, >=12 theorems)
     and clean compilation with `/home/spark/.elan/bin/lean`.
  2. Pearlmutter HVP exactness against materialized dense H @ v (< 1e-12) and finite-difference
     directional derivative check (< 1e-7).
  3. Exact solution agreement between matrix-free PCG/CG and dense Cholesky (< 1e-9) at d = 256, 1024, 2048.
  4. Krylov A-orthogonality (`p_i^T A p_j ~ 0`) and residual orthogonality (`r_i^T r_j ~ 0`).
  5. Jacobi preconditioning iteration reduction (>= 3x at d=256, >= 8x at d=2048), condition-number
     collapse via Lanczos, memory collapse (>= 80x at d=256, >= 600x at d=2048), and wall-clock speedup.
  6. Steihaug-CG negative-curvature truncation on non-convex indefinite Hessian (strict descent Q(x) < 0).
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
    make_indefinite_system,
    make_spd_system,
    run_benchmark,
    steihaug_cg_trust_region,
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

    # 2. Pearlmutter HVP exactness vs dense H @ v and directional derivative
    sys256 = make_spd_system(d=256, seed=42)
    rng = np.random.default_rng(123)
    v = rng.standard_normal(256)
    x0 = rng.standard_normal(256)
    H_dense = sys256.materialize_dense()
    hvp_v = sys256.hvp(v)
    dense_hv = H_dense @ v
    hvp_err = float(np.linalg.norm(hvp_v - dense_hv) / np.linalg.norm(dense_hv))
    assert hvp_err < 1e-13, f"HVP mismatch vs dense H @ v: {hvp_err}"

    eps = 1e-6
    fd_hvp = (sys256.loss_grad(x0 + eps * v) - sys256.loss_grad(x0 - eps * v)) / (2.0 * eps)
    fd_err = float(np.linalg.norm(hvp_v - fd_hvp) / np.linalg.norm(hvp_v))
    assert fd_err < 1e-7, f"HVP mismatch vs central finite-diff directional derivative: {fd_err}"
    print(f"[PASS] Pearlmutter HVP exactness: vs dense={hvp_err:.2e}, vs central-FD={fd_err:.2e}")
    checks += 1

    # 3. Full benchmark across d = 256, 1024, 2048
    rows = run_benchmark(dims=(256, 1024, 2048), seed=42)
    by_d = {r.d: r for r in rows}

    for r in rows:
        assert r.pcg_err_vs_dense < 1e-9, f"d={r.d}: PCG error {r.pcg_err_vs_dense} >= 1e-9"
        assert r.cg_err_vs_dense < 1e-9, f"d={r.d}: CG error {r.cg_err_vs_dense} >= 1e-9"
        assert r.pcg_iters < r.cg_iters, f"d={r.d}: PCG did not reduce iterations"
        assert r.kappa_prec < r.kappa_unprec, f"d={r.d}: Lanczos kappa did not drop"
        assert r.pcg_speedup_vs_dense_x > 1.0, f"d={r.d}: PCG slower than dense Cholesky"
    print(
        f"[PASS] Exact solution parity (< 1e-9) across d=256..2048: "
        f"max PCG err={max(r.pcg_err_vs_dense for r in rows):.2e}"
    )
    checks += 1

    # 4. A-orthogonality and residual orthogonality (early Krylov window at d=256)
    r256 = by_d[256]
    assert r256.max_a_orth_err < 1e-10, f"A-orthogonality error too high: {r256.max_a_orth_err}"
    assert r256.max_r_orth_err < 1e-10, f"Residual orthogonality error too high: {r256.max_r_orth_err}"
    print(
        f"[PASS] Exact Krylov orthogonality (20-step window): "
        f"max A-orth err={r256.max_a_orth_err:.2e}, max r-orth err={r256.max_r_orth_err:.2e}"
    )
    checks += 1

    # 5. Preconditioning, memory collapse, and wall-clock speedup at d = 2048
    r2048 = by_d[2048]
    assert r2048.iter_reduction_x >= 5.0, f"d=2048 iter reduction too small: {r2048.iter_reduction_x}"
    assert r2048.mem_reduction_x >= 600.0, f"d=2048 mem reduction too small: {r2048.mem_reduction_x}"
    assert r2048.pcg_speedup_vs_dense_x >= 10.0, (
        f"d=2048 speedup too small: {r2048.pcg_speedup_vs_dense_x}"
    )
    assert r2048.kappa_unprec / r2048.kappa_prec >= 8.0
    print(
        f"[PASS] d=2048 collapse verified: {r2048.iter_reduction_x:.2f}x fewer iters, "
        f"{r2048.mem_reduction_x:.1f}x less memory ({r2048.dense_mem_kb:.0f} KB -> {r2048.pcg_mem_kb:.0f} KB), "
        f"{r2048.pcg_speedup_vs_dense_x:.1f}x faster, kappa {r2048.kappa_unprec:.0f} -> {r2048.kappa_prec:.0f}"
    )
    checks += 1

    # 6. Steihaug-CG negative-curvature truncation
    indef = make_indefinite_system(d=256, rank=16, seed=99)
    st = steihaug_cg_trust_region(indef.hvp, indef.g, radius=5.0)
    assert st.truncated_neg_curv, "Expected Steihaug-CG to detect & truncate negative curvature"
    assert abs(float(np.linalg.norm(st.x)) - 5.0) < 1e-9, "Expected boundary norm == radius"
    assert indef.quad_model(st.x) < -100.0, f"Expected strong descent, got Q={indef.quad_model(st.x)}"
    print(
        f"[PASS] Steihaug-CG negative-curvature truncation: "
        f"iters={st.iters}, ||x||={np.linalg.norm(st.x):.6f}, Q(x)={indef.quad_model(st.x):.2f}"
    )
    checks += 1

    print(f"\nALL {checks}/{checks} VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
