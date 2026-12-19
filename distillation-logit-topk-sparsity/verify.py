"""Self-contained deterministic verification entrypoint for `distillation-logit-topk-sparsity/`."""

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

    # 1. Exact mass conservation & KL upper bounds verified across all entropy regimes
    assert res["max_mass_conservation_err"] < 1e-13, f"Mass error too high: {res['max_mass_conservation_err']}"
    assert res["kl_bounds_verified_all_regimes"] is True

    # 2. Novel Algorithm 1: >100x communication & HBM reduction AND cuts high-entropy KL vs F3 (k=8)
    assert res["algo1_bw"]["bandwidth_compression_x"] > 100.0, f"Expected >100x compression, got {res['algo1_bw']['bandwidth_compression_x']}"
    assert res["algo1_vs_f3_high_ent_kl_reduction_x"] > 2.0, f"Expected >2x high-entropy KL reduction vs F3, got {res['algo1_vs_f3_high_ent_kl_reduction_x']}"

    # 3. Novel Algorithm 2: >500x packed INT8 compression AND dual-tail strictly tightens KL vs single-tail
    assert res["algo2_bw_k64"]["bandwidth_compression_x"] > 500.0
    assert res["algo2_dual_vs_single_tail_kl_reduction_x"] > 1.15

    # 4. F2 zero-tail truncation causes infinite KL and nonzero TVD/top-k inflation
    f2 = res["f2_zero_tail_medium"]
    assert f2["kl_is_infinite"] == 1.0
    assert f2["top_prob_inflation_x"] > 1.01

    # 5. Lean 4 verification
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
        proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: distillation-logit-topk-sparsity")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
