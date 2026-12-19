"""Self-contained deterministic verification entrypoint for `off-policy-replay-importance-clip/`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simulator import run_full_benchmark


def main() -> int:
    res = run_full_benchmark()

    # 1. Exact FP64 parity between closed-form normal CDF moments and Gauss-Hermite quadrature
    assert res["quad_parity_max_abs_err"] < 1e-11, f"Quadrature parity error too high: {res['quad_parity_max_abs_err']}"

    # 2. Novel Algorithm 1 strictly beats F1 (unclipped) and F2 (fixed PPO c=1.2)
    assert res["algo1_vs_f1_mse_reduction_x"] > 2.5, f"Expected >2.5x MSE reduction vs F1, got {res['algo1_vs_f1_mse_reduction_x']}"
    assert res["algo1_vs_f2_mse_reduction_x"] > 10.0, f"Expected >10x MSE reduction vs F2, got {res['algo1_vs_f2_mse_reduction_x']}"
    assert res["f1_unclipped_var"] > 50.0, f"Expected F1 variance explosion >50 at sigma=2, got {res['f1_unclipped_var']}"
    assert res["f2_ppo_c12_bias"] > 0.4, f"Expected F2 PPO clip bias >0.4 at sigma=2, got {res['f2_ppo_c12_bias']}"

    # 3. Novel Algorithm 2 beats uniform unclipped replay and F3 uncorrected PER
    rep = res["replay"]
    assert rep["algo2_vs_unif_mse_reduction_x"] > 2.0, f"Expected >2x MSE reduction vs uniform replay, got {rep['algo2_vs_unif_mse_reduction_x']}"
    assert rep["algo2_vs_f3_mse_reduction_x"] > 10.0, f"Expected >10x MSE reduction vs F3, got {rep['algo2_vs_f3_mse_reduction_x']}"
    assert rep["algo2_ess_frac"] > rep["unif_unclipped_ess_frac"], "Algo 2 ESS must exceed uniform unclipped replay ESS"

    # 4. Lean 4 verification
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
        proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: off-policy-replay-importance-clip")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
