"""Pytest suite for Sophia Second-Order Clipped Preconditioner via Hutchinson /
Gauss-Newton Diagonal Hessian (`frontier-opt-r8-sophia-hutchinson-diag-hess`).
"""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    compare_rademacher_vs_gaussian_variance,
    make_heterogeneous_quadratic,
    run_mlp_regression_benchmark,
    run_nonconvex_saddle_test,
    run_quadratic_benchmark,
    verify_exact_rademacher_ensemble,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


@pytest.mark.parametrize("d", [4, 6, 8])
def test_exact_rademacher_cancellation_unbiasedness(d: int) -> None:
    """Summing `z * (H z)` over all `2^d` Rademacher vectors recovers `diag(H)` to <1e-12."""
    max_err, emp_var, theo_var = verify_exact_rademacher_ensemble(d=d, seed=100 + d)
    assert max_err < 1e-12
    assert abs(emp_var - theo_var) < 1e-12


def test_hutchinson_variance_scales_as_one_over_k() -> None:
    """Averaging `k` independent Rademacher probes reduces MSE strictly monotonically as O(1/k)."""
    rng = np.random.default_rng(7)
    d = 32
    a = rng.standard_normal((d, d))
    h_mat = 0.5 * (a + a.T)
    true_diag = np.diag(h_mat)

    mses = []
    for k in (1, 4, 16, 64):
        errs = []
        for _ in range(120):
            z = rng.choice([-1.0, 1.0], size=(k, d))
            est = np.mean(z * (z @ h_mat.T), axis=0)
            errs.append(float(np.mean((est - true_diag) ** 2)))
        mses.append(float(np.mean(errs)))

    assert mses[0] > mses[1] > mses[2] > mses[3]
    # 64 probes should reduce variance by ~64x (allow wide finite-sample tolerance [35, 110])
    ratio = mses[0] / mses[3]
    assert 35.0 < ratio < 110.0


def test_rademacher_dominates_gaussian_variance() -> None:
    """Rademacher has 0 variance on diagonal H and >100x lower variance than Gaussian on dense H."""
    v = compare_rademacher_vs_gaussian_variance(d=64, num_samples=2000, seed=42)
    assert v["rad_var_on_diag"] < 1e-12
    assert v["gau_var_on_diag"] > 100.0
    assert v["gau_var_on_dense"] / max(v["rad_var_on_dense"], 1e-12) > 100.0


def test_clipping_guard_escapes_negative_curvature_saddle() -> None:
    """Sophia clipping + positive curvature floor escapes negative-eigenvalue saddle while Newton stalls."""
    sad = run_nonconvex_saddle_test(steps=80, rho=0.5)
    assert sad["unclipped_newton_loss"] > -0.01
    assert sad["sophia_loss"] < -0.24
    assert sad["sophia_max_clipped_step"] <= 0.5 + 1e-12


def test_periodic_ema_refresh_amortizes_hvps() -> None:
    """Periodic refresh `T=10` reduces HVP count by ~10x vs `T=1` while preserving fast convergence."""
    res_t1 = run_quadratic_benchmark(d=128, steps=300, target_loss=1e-4, refresh_period=1, seed=42)
    res_t10 = run_quadratic_benchmark(d=128, steps=300, target_loss=1e-4, refresh_period=10, seed=42)

    assert res_t1["sophia_h"].total_hvps == 300
    assert res_t10["sophia_h"].total_hvps == 31  # step 1 + multiples of 10
    assert res_t10["sophia_h"].final_loss < 1e-15
    assert res_t10["sophia_h"].iters_to_target < res_t10["adamw"].iters_to_target


def test_quadratic_convergence_speedup_and_hvp_collapse() -> None:
    """On `d=256, kappa=1e6`, Sophia-H achieves >=2x speedup over AdamW with >2000x fewer HVPs than Newton."""
    qres = run_quadratic_benchmark(d=256, steps=600, target_loss=1e-4, refresh_period=10, seed=42)
    assert qres["adamw"].iters_to_target / qres["sophia_h"].iters_to_target >= 2.0
    assert qres["exact_diag_newton"].total_hvps / qres["sophia_h"].total_hvps > 2000.0
    assert qres["sophia_h"].final_loss < 1e-30
    assert qres["sophia_g"].final_loss < 1e-30


def test_mlp_regression_sophia_beats_adamw() -> None:
    """Both Sophia-H and Sophia-G reach target MSE in fewer iterations than AdamW on ill-conditioned MLP."""
    mres = run_mlp_regression_benchmark(seed=42)
    assert mres["sophia_h"].iters_to_target < mres["adamw"].iters_to_target
    assert mres["sophia_g"].iters_to_target < mres["adamw"].iters_to_target
    assert mres["sophia_g"].final_mse < mres["adamw"].final_mse


def test_heterogeneous_quadratic_preserves_exact_spectrum() -> None:
    """`make_heterogeneous_quadratic` preserves exact condition number `1e6` with non-zero off-diagonals."""
    h_mat, _ = make_heterogeneous_quadratic(d=64, seed=42)
    eigs = np.linalg.eigvalsh(h_mat)
    assert pytest.approx(eigs[0], rel=1e-6) == 1e-2
    assert pytest.approx(eigs[-1], rel=1e-6) == 1e4
    off_norm = float(np.linalg.norm(h_mat - np.diag(np.diag(h_mat))))
    assert off_norm > 1.0


def test_lean_proofs_pure_init_and_compile() -> None:
    """`proofs.lean` compiles cleanly with pure Init (>=12 theorems, 0 Mathlib/sorry/axiom)."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in text
    assert not re.search(r"\bsorry\b", text)
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", text, re.MULTILINE)
    assert len(theorems) >= 12

    proc = subprocess.run([str(LEAN_BIN), str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed: {proc.stderr}"
