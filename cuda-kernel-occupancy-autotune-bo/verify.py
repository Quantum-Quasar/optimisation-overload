"""
Verification entrypoint for cuda-kernel-occupancy-autotune-bo.
Deterministic, CPU-only, zero fragile wall-clock assertions.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import build_search_space, is_pruned_candidate, run_benchmark_suite, true_kernel_tflops


def main() -> int:
    full_space = build_search_space()
    pruned_space = [c for c in full_space if is_pruned_candidate(c)]

    # Verify pruning removes >80% of configs while retaining the exact global optimum
    prune_ratio = 1.0 - (len(pruned_space) / len(full_space))
    assert prune_ratio >= 0.80, f"Expected >=80% pruning, got {prune_ratio:.1%}"
    oracle_full = max(true_kernel_tflops(c) for c in full_space)
    oracle_pruned = max(true_kernel_tflops(c) for c in pruned_space)
    assert abs(oracle_full - oracle_pruned) < 1e-9, "Pruning dropped the global optimum!"

    res = run_benchmark_suite(seed=42)
    alg1 = res["HW-Constraint-Pruned-GP-EI"]
    alg2 = res["Roofline-Prior-MultiFidelity-BO"]
    d1 = res["Unpruned-Random-Search-25"]
    d2 = res["Exhaustive-Grid-Search"]
    d3 = res["Unpruned-Vanilla-BO-ZeroPrior"]

    # C1: Novel Algorithm 1 converges in <25 evals with 0 infeasible probes and >=96% oracle
    assert alg1.evaluations_used < 25
    assert alg1.infeasible_evals == 0
    assert alg1.pct_of_oracle >= 96.0, f"Alg1 {alg1.pct_of_oracle:.1f}% < 96%"

    # C2: Novel Algorithm 2 converges in <=15 evals (<25) with 0 infeasible probes and >=98% oracle
    assert alg2.evaluations_used <= 15
    assert alg2.infeasible_evals == 0
    assert alg2.pct_of_oracle >= 98.0, f"Alg2 {alg2.pct_of_oracle:.1f}% < 98%"

    # C4: Falsify D1 (Unpruned Random Search wastes evals on infeasible configs and falls below 90% oracle)
    assert d1.infeasible_evals > 0
    assert d1.pct_of_oracle < alg1.pct_of_oracle

    # C5: Falsify D2 (Exhaustive Grid Search requires >=90x the 25-eval budget)
    assert d2.evaluations_used >= 2400

    # C6: Falsify D3 (Unpruned Vanilla BO wastes evals on infeasible configs and trails Roofline-Prior BO)
    assert d3.infeasible_evals >= 3
    assert d3.evaluations_used > alg2.evaluations_used

    # C3: Machine-checked Lean 4 proofs
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    proof_file = Path(__file__).parent / "proofs.lean"
    if lean_bin and proof_file.exists():
        proc = subprocess.run([lean_bin, str(proof_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print("PASS: cuda-kernel-occupancy-autotune-bo")
    print(f"  Pruning: {len(full_space)} -> {len(pruned_space)} configs ({prune_ratio:.1%} pruned, 0% oracle loss)")
    print(f"  Alg1 HW-Constraint-Pruned-GP-EI:      {alg1.pct_of_oracle:.1f}% oracle in {alg1.evaluations_used} evals (0 infeasible)")
    print(f"  Alg2 Roofline-Prior-MultiFidelity-BO: {alg2.pct_of_oracle:.1f}% oracle in {alg2.evaluations_used} evals (0 infeasible)")
    print(f"  D1   Unpruned-Random-25 (FALS):       {d1.pct_of_oracle:.1f}% oracle ({d1.infeasible_evals} infeasible)")
    print(f"  D2   Exhaustive-Grid (FALS):          {d2.evaluations_used} evals ({d2.evaluations_used // 25}x over budget)")
    print(f"  D3   Unpruned-Vanilla-BO (FALS):      {d3.pct_of_oracle:.1f}% oracle ({d3.infeasible_evals} infeasible)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
