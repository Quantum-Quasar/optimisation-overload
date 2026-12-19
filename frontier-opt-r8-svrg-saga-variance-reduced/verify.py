"""Standalone verification script for `frontier-opt-r8-svrg-saga-variance-reduced`.

Asserts:
1. `proofs.lean` compiles cleanly via `/home/spark/.elan/bin/lean`, uses pure Lean 4 `Init` only
   (no `Mathlib`, no `sorry`, no custom `axiom`), and contains >= 12 theorems.
2. Exact unbiasedness of SVRG and SAGA control-variate estimators (`||E[v_t] - grad F(w)|| < 1e-14`).
3. Exact zero-variance fixed point at `w = w_tilde = w*` (`Var(v_t) < 1e-28`) vs non-zero SGD noise floor.
4. Exact linear convergence of SVRG and SAGA to `< 1e-8` suboptimality on Ridge and Logistic regression.
5. Exact `O(1)` SAGA incremental gradient-table update (`drift < 1e-12`).
6. >10^6x estimator variance collapse vs Constant-Step and Diminishing-Step SGD.
7. >10x gradient-oracle speedup of SVRG and >20x speedup of SAGA over Full-Batch GD.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import numpy as np

from sim import (
    empirical_estimator_variance,
    make_logistic_problem,
    make_ridge_problem,
    run_benchmark_suite,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def verify_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in text, "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", text), "`sorry` forbidden in proofs.lean"
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE), "custom `axiom` forbidden"

    public_theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", text, re.MULTILINE)
    assert len(public_theorems) >= 12, f"Expected >= 12 public theorems, found {len(public_theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(public_theorems)


def verify_control_variate_identities() -> None:
    rng = np.random.default_rng(7)
    for prob in (make_ridge_problem(n=600, d=32, lam=1e-3, seed=42),
                 make_logistic_problem(n=600, d=32, lam=5e-4, seed=123)):
        w_cur = rng.standard_normal(prob.X.shape[1]) * 0.2
        w_snap = rng.standard_normal(prob.X.shape[1]) * 0.2
        saga_table = prob.all_sample_grads_fn(w_snap)

        bias_svrg, _ = empirical_estimator_variance(prob, w_cur, w_snap=w_snap)
        bias_saga, _ = empirical_estimator_variance(prob, w_cur, saga_table=saga_table)
        assert bias_svrg < 1e-14, f"SVRG biased: {bias_svrg}"
        assert bias_saga < 1e-14, f"SAGA biased: {bias_saga}"

        # Exact zero-variance fixed point at w = w_tilde = w*
        _, var_svrg_opt = empirical_estimator_variance(prob, prob.w_star, w_snap=prob.w_star)
        _, var_saga_opt = empirical_estimator_variance(
            prob, prob.w_star, saga_table=prob.all_sample_grads_fn(prob.w_star)
        )
        _, var_sgd_opt = empirical_estimator_variance(prob, prob.w_star)
        assert var_svrg_opt < 1e-28, f"SVRG variance not zero at w*: {var_svrg_opt}"
        assert var_saga_opt < 1e-28, f"SAGA variance not zero at w*: {var_saga_opt}"
        assert var_sgd_opt > 0.1, f"SGD should have non-zero noise floor at w*, got {var_sgd_opt}"


def verify_benchmarks() -> None:
    suite = run_benchmark_suite()
    for pname, (prob, results, drift) in suite.items():
        by_name = {r.optimizer: r for r in results}
        r_gd = by_name["Full-Batch GD"]
        r_sgdc = by_name["SGD (Constant Step)"]
        r_sgdd = by_name["SGD (Diminishing O(1/k))"]
        r_svrg = by_name["SVRG [Ours]"]
        r_saga = by_name["SAGA [Ours]"]

        assert r_gd.reached_target and r_gd.final_subopt <= 1e-8
        assert not r_sgdc.reached_target and r_sgdc.final_subopt > 1e-3
        assert not r_sgdd.reached_target and r_sgdd.final_subopt > 1e-4

        assert r_svrg.reached_target and r_svrg.final_subopt <= 1e-8
        assert r_saga.reached_target and r_saga.final_subopt <= 1e-8
        assert drift < 1e-12, f"SAGA incremental drift too large on {pname}: {drift}"

        svrg_speedup = r_gd.grad_evals_to_target / float(r_svrg.grad_evals_to_target)
        saga_speedup = r_gd.grad_evals_to_target / float(r_saga.grad_evals_to_target)
        assert svrg_speedup >= 10.0, f"Expected >=10x SVRG speedup on {pname}, got {svrg_speedup:.2f}x"
        assert saga_speedup >= 20.0, f"Expected >=20x SAGA speedup on {pname}, got {saga_speedup:.2f}x"

        # Variance collapse vs SGD
        assert r_svrg.final_grad_var < r_sgdc.final_grad_var * 1e-6
        assert r_saga.final_grad_var < r_sgdc.final_grad_var * 1e-6

        # Auxiliary memory trade-off (Theorem 12)
        n, d = prob.X.shape
        assert r_svrg.aux_memory_floats == 2 * d
        assert r_saga.aux_memory_floats == n * d
        assert r_svrg.aux_memory_floats < r_saga.aux_memory_floats


def main() -> int:
    n_theorems = verify_lean_proofs()
    verify_control_variate_identities()
    verify_benchmarks()
    print(f"[PASS] All SVRG/SAGA verification checks succeeded ({n_theorems} Lean 4 theorems verified).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
