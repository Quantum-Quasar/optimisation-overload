"""Verification entrypoint for `titans-neural-longterm-mem-opt/`."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark_suite  # noqa: E402


def verify() -> int:
    res = run_benchmark_suite()
    algo1 = res["algo1"]
    algo2 = res["algo2"]
    f1 = res["f1"]
    f2 = res["f2"]
    f3 = res["f3"]

    # 1. Verify Novel Algorithm 1: ChunkedMiniBatchTitansGD
    assert algo1.numerically_stable
    assert algo1.max_state_err < 1e-12, f"Algo1 state err too high: {algo1.max_state_err}"
    assert algo1.max_output_err < 1e-12, f"Algo1 output err too high: {algo1.max_output_err}"
    assert algo1.hbm_state_bytes * 16 == f3.hbm_state_bytes, "Expected exact 16x HBM state reduction"
    assert algo1.arithmetic_intensity > 8.0 * f3.arithmetic_intensity

    # 2. Verify Novel Algorithm 2: AssociativeScanExactTitansLTM
    assert algo2.numerically_stable
    assert algo2.max_state_err < 1e-12, f"Algo2 state err too high: {algo2.max_state_err}"
    assert algo2.max_output_err < 1e-12, f"Algo2 output err too high: {algo2.max_output_err}"
    assert algo2.parallel_depth == 7, f"Expected log2(128)=7 parallel depth, got {algo2.parallel_depth}"

    # 3. Verify Falsified Dead Ends
    assert f1.final_mem_norm > 8.0 * algo2.final_mem_norm, (
        f"Expected F1 memory norm inflation >8x, got {f1.final_mem_norm} vs {algo2.final_mem_norm}"
    )
    assert f1.recall_mse > 4.0 * algo2.recall_mse, (
        f"Expected F1 severe recall degradation >4x: {f1.recall_mse} vs {algo2.recall_mse}"
    )
    assert f2.max_output_err > 1.0 and f2.recall_mse > 20.0 * algo1.recall_mse, (
        f"Expected F2 stale chunk divergence, got err={f2.max_output_err}, mse={f2.recall_mse}"
    )
    assert f3.parallel_depth == 128 and f3.arithmetic_intensity < 1.0

    # 4. Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof failed:\n{proc.stdout}\n{proc.stderr}"

    summary = {
        "algo1_max_state_err": algo1.max_state_err,
        "algo1_max_output_err": algo1.max_output_err,
        "algo1_recall_mse": round(algo1.recall_mse, 6),
        "algo1_hbm_reduction_x": round(f3.hbm_state_bytes / algo1.hbm_state_bytes, 2),
        "algo1_ai_flops_per_byte": round(algo1.arithmetic_intensity, 4),
        "algo2_max_state_err": algo2.max_state_err,
        "algo2_max_output_err": algo2.max_output_err,
        "algo2_recall_mse": round(algo2.recall_mse, 6),
        "algo2_parallel_depth": algo2.parallel_depth,
        "f1_final_mem_norm": round(f1.final_mem_norm, 4),
        "f1_recall_mse": round(f1.recall_mse, 4),
        "f2_max_output_err": round(f2.max_output_err, 4),
        "f2_recall_mse": round(f2.recall_mse, 4),
        "f3_ai_flops_per_byte": round(f3.arithmetic_intensity, 4),
        "f3_parallel_depth": f3.parallel_depth,
    }
    print("PASS: titans-neural-longterm-mem-opt")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(verify())
