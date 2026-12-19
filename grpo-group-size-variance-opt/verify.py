"""Self-contained deterministic verification entrypoint for `grpo-group-size-variance-opt/`."""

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

    # 1. Exact FP64 parity for LOO advantage identity
    assert res["loo_parity_max_abs_err"] < 1e-13, f"LOO parity err too high: {res['loo_parity_max_abs_err']}"

    # 2. Novel Algorithm 1: Optimal G strictly beats F1 (G=2) and F2 (G=64)
    assert res["optimal_G"] in (8, 12, 16), f"Unexpected optimal G: {res['optimal_G']}"
    assert res["algo1_vs_f1_mse_reduction_x"] > 3.0, f"Expected >3.0x MSE reduction vs F1, got {res['algo1_vs_f1_mse_reduction_x']}"
    assert res["algo1_vs_f2_mse_reduction_x"] > 2.0, f"Expected >2.0x MSE reduction vs F2, got {res['algo1_vs_f2_mse_reduction_x']}"

    # 3. F1 degeneracy verification: at G=2, active fraction <= 0.50 always
    assert res["f1_g2_p_active"] <= 0.50 + 1e-9, f"F1 G=2 active prob must be <= 0.5, got {res['f1_g2_p_active']}"

    # 4. Two-stage adaptive allocator conserves budget and improves prompt diversity vs static G=16
    adapt = res["adaptive"]
    assert adapt["budget_used"] <= 256.0, f"Budget exceeded: {adapt['budget_used']}"
    assert adapt["prompt_diversity_gain_x"] > 1.2, f"Expected adaptive prompt diversity gain > 1.2x, got {adapt['prompt_diversity_gain_x']}"

    # 5. Novel Algorithm 2 vs F3: eliminates 8x length bias and cuts extreme-p fluke spike
    bias = res["bias"]
    assert abs(bias["std_grpo_length_bias_ratio"] - 8.0) < 1e-9
    assert abs(bias["loo_unbiased_length_bias_ratio"] - 1.0) < 1e-9
    assert bias["fluke_spike_reduction_x"] > 1.3, f"Expected fluke spike reduction >1.3x, got {bias['fluke_spike_reduction_x']}"
    assert bias["loo_unbiased_spurious_len_drift"] < 1e-12, f"LOO constant-Lmax drift must be ~0, got {bias['loo_unbiased_spurious_len_drift']}"
    assert bias["std_grpo_spurious_len_drift"] > 0.05, f"Standard GRPO must exhibit nonzero length drift, got {bias['std_grpo_spurious_len_drift']}"

    # 6. Check Lean 4 proofs if lean is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
        proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: grpo-group-size-variance-opt")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
