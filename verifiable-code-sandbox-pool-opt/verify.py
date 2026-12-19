"""Deterministic verification entrypoint for `verifiable-code-sandbox-pool-opt/`."""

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

    pool = res["microvm_pool"]
    iso = res["isolation"]
    ex = res["dep_cache_fail_fast"]

    # 1. Algo 1 sustains >= 100,000 rollouts/min on 128 vCPUs, >15x faster than F1 cold start
    assert pool["algo1_meets_100k_target"] is True
    assert pool["algo1_sustained_rpm"] >= 100_000.0
    assert pool["f1_cold_sustained_rpm"] < 15_000.0
    assert pool["algo1_vs_f1_throughput_gain_x"] > 15.0
    assert pool["cow_mem_savings_x"] > 10.0

    # 2. MicroVM snapshot isolation has exact 0.0 contamination vs F2 shared-exec poisoning
    assert iso["algo1_microvm_contamination_rate"] == 0.0
    assert iso["f2_shared_exec_contamination_rate"] > 0.10

    # 3. Algo 2 dep-cache + Smith's-rule fail-fast achieves 0 verdict mismatches and >5x speedup vs F3
    assert ex["verdict_mismatches"] == 0
    assert ex["dep_cache_hit_rate"] > 0.99
    assert ex["algo2_vs_f3_speedup_x"] > 5.0
    assert ex["smiths_first_test"] == "t_smoke_syntax"

    # 4. Lean 4.36.0 proofs check
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    assert lean_bin is not None, "Lean binary not found"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: verifiable-code-sandbox-pool-opt")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
