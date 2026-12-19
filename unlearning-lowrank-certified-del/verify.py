"""Verification entrypoint for unlearning-lowrank-certified-del."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import evaluate_unlearning_suite  # noqa: E402


def main() -> int:
    res = evaluate_unlearning_suite(lam=5.0, seed=2026)

    # Algo 1 exact FP64 parity with full retraining
    assert res["algo1_ridge_max_abs_err"] < 1e-12, f"Algo 1 parity failed: {res['algo1_ridge_max_abs_err']}"
    assert res["algo1_vs_retrain_flop_reduction_x"] > 500.0, "Algo 1 FLOP reduction too small"
    assert res["algo1_vs_f3_flop_reduction_x"] > 50.0, "Algo 1 vs F3 FLOP reduction too small"

    # Algo 2 certified deletion bound validity and tightness
    assert res["algo2_cert_valid"] == 1.0, "Algo 2 certified bound violated!"
    assert res["algo2_true_l2_err"] < 1e-4, f"Algo 2 error too high: {res['algo2_true_l2_err']}"
    assert res["algo2_vs_f1_err_reduction_x"] > 1000.0, "Algo 2 should crush F1 gradient ascent"
    assert res["algo2_vs_f2_err_reduction_x"] > 100.0, "Algo 2 should crush F2 diagonal Hessian"
    assert res["algo2_vs_f3_mem_reduction_x"] > 500.0, "Algo 2 should crush F3 Hessian memory"

    # Falsification gates
    assert res["f1_grad_ascent_l2_err"] > 0.5, f"F1 should diverge: {res['f1_grad_ascent_l2_err']}"
    assert res["f2_relative_err_vs_delta"] > 0.40, f"F2 should fail under correlation: {res['f2_relative_err_vs_delta']}"

    lean_bin = Path("/usr/bin/lean")
    lean_status = "SKIPPED"
    if lean_bin.exists():
        proc = subprocess.run([str(lean_bin), str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof failed:\n{proc.stderr}\n{proc.stdout}"
        lean_status = "PASS"

    summary = {"status": "PASS", "lean4_status": lean_status, **res}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
