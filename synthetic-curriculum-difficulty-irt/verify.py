"""Deterministic verification entrypoint for `synthetic-curriculum-difficulty-irt/`."""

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

    # 1. Exact FP64 parity for peak 2PL Fisher information a^2 / 4
    assert res["peak_fisher_parity_err"] < 1e-14

    # 2. Algo 1 (IRT-2PL ZPD) beats F1 (Uniform), F2 (Hardest-Only), and F3 (Length Proxy)
    assert res["algo1_vs_f1_info_per_flop_x"] > 6.0
    assert res["algo1_vs_f2_info_per_flop_x"] > 25.0
    assert res["algo1_vs_f3_info_per_flop_x"] > 2.5
    assert res["algo1_irt_zpd"]["informative_item_frac"] > 0.90
    assert res["f1_uniform"]["informative_item_frac"] < 0.40
    assert res["f2_hardest_only"]["informative_item_frac"] < 0.05

    # 3. Algo 2 (FLOP-Aware IRT Router) beats Algo 1 on high-theta info/FLOP (>1.20x) and beats F1 >6x
    assert res["algo2_vs_f1_info_per_flop_x"] > 6.0
    assert res["algo2_vs_algo1_high_theta_eff_gain_x"] > 1.20
    assert res["algo2_high_theta_b_opt"] < 2.0

    # 4. Lean 4.36.0 proofs check
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    assert lean_bin is not None, "Lean binary not found"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: synthetic-curriculum-difficulty-irt")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
