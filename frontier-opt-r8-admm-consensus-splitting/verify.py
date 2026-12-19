"""Standalone verification suite for frontier-opt-r8-admm-consensus-splitting.

Verifies:
1. Pure Lean 4 Init proofs (`proofs.lean` compiles with >=12 theorems, 0 Mathlib, 0 sorry, 0 axioms).
2. Soft-thresholding exact proximal optimality against brute-force grid candidates.
3. Distributed consensus quadratic averaging optimality (`argmin_z sum ||x_i - z||^2 = mean(x_i)`).
4. Centralized Lasso KKT convergence (< 1e-10), Cholesky-cached vs uncached parity (< 1e-12),
   and real wall-clock Cholesky-caching speedup (> 4.0x).
5. Adaptive-rho residual balancing rescues ill-conditioned fixed rho=500.0 (KKT < 1e-9 vs > 0.5).
6. Distributed Consensus ADMM (P=8 workers) matches centralized Lasso (< 1e-6 rel error) and
   beats naive post-training rounding on discrete-quantized weight projection.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pathlib
import re
import subprocess
import sys
import numpy as np

from sim import (
    run_all_benchmarks,
    soft_threshold,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    code_only = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))

    if re.search(r"^\s*import\s+Mathlib", code_only, re.MULTILINE):
        raise AssertionError("proofs.lean must not import Mathlib")
    if re.search(r"\bsorry\b", code_only):
        raise AssertionError("proofs.lean must not contain sorry")
    if re.search(r"^\s*axiom\b", code_only, re.MULTILINE):
        raise AssertionError("proofs.lean must not declare custom axioms")

    theorems = re.findall(r"^\s*theorem\s+(\w+)", code_only, re.MULTILINE)
    if len(theorems) < 12:
        raise AssertionError(f"Expected >=12 theorems in proofs.lean, found {len(theorems)}")

    res = subprocess.run(
        [LEAN_BIN, str(lean_file)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"Lean 4 verification failed:\n{res.stdout}\n{res.stderr}")
    return len(theorems)


def verify_soft_threshold_and_consensus_numerically() -> None:
    rng = np.random.default_rng(7)
    v = rng.normal(0.0, 2.0, size=64)
    kappa = 0.75
    z_star = soft_threshold(v, kappa)
    obj_star = 0.5 * (z_star - v) ** 2 + kappa * np.abs(z_star)
    for delta in np.linspace(-2.0, 2.0, 41):
        z_cand = z_star + delta
        obj_cand = 0.5 * (z_cand - v) ** 2 + kappa * np.abs(z_cand)
        assert np.all(obj_star <= obj_cand + 1e-12), "Soft-thresholding must globally minimize L1 prox"

    # Consensus mean optimality
    X = rng.normal(0.0, 3.0, size=(8, 16))
    m = np.mean(X, axis=0)
    loss_m = float(np.sum((X - m[None, :]) ** 2))
    for _ in range(10):
        z_alt = m + rng.normal(0.0, 0.5, size=16)
        loss_alt = float(np.sum((X - z_alt[None, :]) ** 2))
        expected_gap = 8.0 * float(np.sum((m - z_alt) ** 2))
        assert abs((loss_alt - loss_m) - expected_gap) < 1e-10
        assert loss_m <= loss_alt + 1e-12


def main() -> int:
    n_theorems = verify_lean_proofs()
    verify_soft_threshold_and_consensus_numerically()

    res = run_all_benchmarks()
    cached = res["cached"]
    uncached = res["uncached"]
    adaptive = res["adaptive"]
    fixed_bad = res["fixed_bad"]
    subgrad = res["subgrad"]
    cl = res["cons_lasso"]
    cq = res["cons_quant"]

    assert cached.kkt_violation < 1e-10, f"Cached ADMM KKT too high: {cached.kkt_violation}"
    assert res["cached_vs_uncached_err"] < 1e-12, "Cached vs uncached parity failed"
    assert cached.factorizations == 1 and uncached.factorizations == 120
    assert res["cholesky_speedup"] > 4.0, f"Expected >4x Cholesky speedup, got {res['cholesky_speedup']:.2f}x"

    assert adaptive.kkt_violation < 1e-9, f"Adaptive rho failed to converge: {adaptive.kkt_violation}"
    assert fixed_bad.kkt_violation > 0.5, "Fixed bad rho=500 should stall"
    assert subgrad.kkt_violation > 0.1, "Subgradient baseline should stall"

    assert cl.ref_parity_err < 1e-6, f"Consensus Lasso parity error too large: {cl.ref_parity_err}"
    assert cl.primal_res < 1e-6 and cl.dual_res < 1e-6
    assert cq.objective < cq.naive_baseline_obj, "Consensus quantization must beat naive rounding"

    print(
        f"PASS: Lean 4 ({n_theorems} theorems, 0 sorry, 0 Mathlib) | "
        f"Lasso KKT={cached.kkt_violation:.2e}, parity={res['cached_vs_uncached_err']:.2e}, "
        f"Cholesky speedup={res['cholesky_speedup']:.2f}x (1 vs 120 fact) | "
        f"Adaptive rho KKT={adaptive.kkt_violation:.2e} vs fixed500={fixed_bad.kkt_violation:.2e} | "
        f"Consensus P=8 rel_err={cl.ref_parity_err:.2e}, quant_MSE={cq.objective:.4f} < naive={cq.naive_baseline_obj:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
