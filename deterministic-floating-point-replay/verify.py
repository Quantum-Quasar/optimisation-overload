"""
Verification entrypoint for deterministic-floating-point-replay.
Deterministic, CPU-only, <5s, zero fragile wall-clock assertions.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import run_benchmark_suite


def main() -> int:
    results = run_benchmark_suite(seed=42)

    alg1 = results["Fixed-SplitK-Binary-Tree-GEMM"]
    alg2 = results["Two-Level-Kulisch-Block-Accumulator"]
    d1 = results["Dynamic-AtomicAdd-SplitK"]
    d2 = results["Batch-Adaptive-Tile-Scheduler"]
    d3 = results["Full-Software-FP128-Serial-Reduction"]

    # C1: Novel Algorithm 1 achieves exact 0-ULP run and batch invariance with <5% overhead
    assert alg1.max_ulp_across_runs == 0, f"Alg1 run ULP drift: {alg1.max_ulp_across_runs}"
    assert alg1.max_ulp_across_batches == 0, f"Alg1 batch ULP drift: {alg1.max_ulp_across_batches}"
    assert alg1.eval_argmax_flips == 0, f"Alg1 eval flips: {alg1.eval_argmax_flips}"
    assert alg1.overhead_ratio <= 1.05, f"Alg1 overhead too high: {alg1.overhead_ratio:.3f}x"

    # C2: Novel Algorithm 2 achieves 0-ULP invariance AND strictly lower FP64 error than standard FP32 tree
    assert alg2.max_ulp_across_runs == 0, f"Alg2 run ULP drift: {alg2.max_ulp_across_runs}"
    assert alg2.max_ulp_across_batches == 0, f"Alg2 batch ULP drift: {alg2.max_ulp_across_batches}"
    assert alg2.eval_argmax_flips == 0, f"Alg2 eval flips: {alg2.eval_argmax_flips}"
    assert alg2.max_abs_err_vs_fp64 < alg1.max_abs_err_vs_fp64, (
        f"Alg2 should beat Alg1 FP64 error: {alg2.max_abs_err_vs_fp64} vs {alg1.max_abs_err_vs_fp64}"
    )
    assert alg2.overhead_ratio <= 1.10, f"Alg2 overhead too high: {alg2.overhead_ratio:.3f}x"

    # C4: Falsify D1 (Dynamic-AtomicAdd-SplitK exhibits nonzero run-to-run ULP drift)
    assert d1.max_ulp_across_runs > 0, "Expected D1 to exhibit run-to-run ULP drift"
    assert d1.bit_mismatch_rate_runs > 0.1, f"Expected D1 mismatch rate >10%, got {d1.bit_mismatch_rate_runs}"

    # C5: Falsify D2 (Batch-Adaptive-Tile-Scheduler exhibits nonzero batch-size ULP drift)
    assert d2.max_ulp_across_batches > 0, "Expected D2 to exhibit batch-size ULP drift"
    assert d2.eval_argmax_flips > 0, "Expected D2 to trigger eval drift flips"

    # C6: Falsify D3 (Software FP128 serial reduction exceeds 10x latency overhead)
    assert d3.overhead_ratio >= 10.0, f"Expected D3 >=10x overhead, got {d3.overhead_ratio:.2f}x"

    # C3: Machine-checked Lean 4 proofs (if lean is installed)
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    proof_file = Path(__file__).parent / "proofs.lean"
    if lean_bin and proof_file.exists():
        proc = subprocess.run([lean_bin, str(proof_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print("PASS: deterministic-floating-point-replay")
    print(f"  Alg1 Fixed-SplitK-Binary-Tree-GEMM:     run_ULP={alg1.max_ulp_across_runs}, batch_ULP={alg1.max_ulp_across_batches}, overhead={alg1.overhead_ratio:.3f}x")
    print(f"  Alg2 Two-Level-Kulisch-Block-Acc:       run_ULP={alg2.max_ulp_across_runs}, batch_ULP={alg2.max_ulp_across_batches}, err={alg2.max_abs_err_vs_fp64:.3e}, overhead={alg2.overhead_ratio:.3f}x")
    print(f"  D1   Dynamic-AtomicAdd-SplitK (FALS):   run_ULP={d1.max_ulp_across_runs}, mismatch={d1.bit_mismatch_rate_runs:.1%}")
    print(f"  D2   Batch-Adaptive-Tile (FALS):        batch_ULP={d2.max_ulp_across_batches}, flips={d2.eval_argmax_flips}")
    print(f"  D3   Software-FP128-Serial (FALS):      overhead={d3.overhead_ratio:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
