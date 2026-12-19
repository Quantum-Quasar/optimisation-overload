"""Deterministic verification entrypoint for `eval-harness-adaptive-item-select/`."""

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

    # 1. Exact 10x item compute reduction
    assert abs(res["item_compute_reduction_x"] - 10.0) < 1e-12

    # 2. Algo 1 (CAT-MFI-EAP) cuts SE >1.9x (~3.8x variance) and RMSE >1.9x vs F1 Uniform 10%
    assert res["algo1_vs_f1_se_tightening_x"] > 1.9
    assert res["algo1_vs_f1_rmse_reduction_x"] > 1.9
    assert res["algo1_cat_mfi_eap"]["ci95_coverage"] >= 0.90

    # 3. Algo 2 (Stratified Cost-Aware CAT) cuts eval tokens >17x vs full benchmark with 100% domain balance
    assert res["algo2_stratified_cost_cat"]["token_reduction_vs_full_x"] > 17.0
    assert abs(res["algo2_exact_domain_balanced_frac"] - 1.0) < 1e-12
    assert res["algo2_stratified_cost_cat"]["ci95_coverage"] >= 0.90

    # 4. F2 static anchor collapses at frontier theta=2.5 (>3.5x wider SE / >12x variance than Algo 1)
    assert res["algo1_vs_f2_frontier_se_tightening_x"] > 3.5

    # 5. F3 unregularized MLE diverges frequently (>80% on frontier warmup) vs 0% for EAP
    assert res["f3_mle_divergence"]["f3_mle_divergence_rate"] > 0.80
    assert res["f3_mle_divergence"]["algo1_eap_divergence_rate"] == 0.0

    # 6. Lean 4.36.0 proofs check
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    assert lean_bin is not None, "Lean binary not found"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: eval-harness-adaptive-item-select")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
