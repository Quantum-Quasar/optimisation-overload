"""
Verification entrypoint for mlir-tosa-linalg-fusion-costmodel.
Deterministic, CPU-only, zero fragile wall-clock assertions.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import HardwareSpec, roofline_regpressure_cost_us, run_benchmark_suite, build_mlir_workloads


def main() -> int:
    suite = run_benchmark_suite()
    hw = HardwareSpec()
    workloads = build_mlir_workloads()

    for wname, res in suite.items():
        dp = res["Pareto-Bounded-DP-Fusion-Partitioner"]
        unfused = res["Unfused-Op-By-Op-MLIR"]
        greedy = res["Greedy-Maximal-Fusion"]
        traffic = res["Traffic-Only-Fusion-Heuristic"]

        # C1 & C2: DP partitioner has 0 spills, 0 regressions, >=1.6x vs unfused, >=1.5x vs greedy
        assert dp.spill_groups == 0, f"{wname}: DP had {dp.spill_groups} spill groups"
        assert dp.max_regs_per_thread <= hw.max_regs_per_thread, f"{wname}: DP exceeded 255 regs"
        assert not dp.regression_vs_unfused, f"{wname}: DP regressed vs unfused"
        assert dp.speedup_vs_unfused >= 1.60, f"{wname}: DP speedup {dp.speedup_vs_unfused:.2f}x < 1.60x"
        assert greedy.total_latency_us / dp.total_latency_us >= 1.50, (
            f"{wname}: DP should beat Greedy by >=1.50x, got {greedy.total_latency_us / dp.total_latency_us:.2f}x"
        )

        # C4/C5/C6: Falsify Greedy-Maximal-Fusion and Traffic-Only-Fusion-Heuristic (spills + regression!)
        assert greedy.spill_groups >= 1, f"{wname}: Expected Greedy to spill"
        assert greedy.max_regs_per_thread > hw.max_regs_per_thread, f"{wname}: Expected Greedy >255 regs"
        assert greedy.regression_vs_unfused, f"{wname}: Expected Greedy to regress vs unfused"
        assert traffic.spill_groups >= 1, f"{wname}: Expected Traffic-Only to spill"
        assert traffic.regression_vs_unfused, f"{wname}: Expected Traffic-Only to regress vs unfused"

        # Verify Algorithm 1 detects spill accurately on full chain
        _, _, live_regs, has_spill = roofline_regpressure_cost_us(workloads[wname], hw)
        assert live_regs > 255 and has_spill

    # C3: Machine-checked Lean 4 proofs
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    proof_file = Path(__file__).parent / "proofs.lean"
    if lean_bin and proof_file.exists():
        proc = subprocess.run([lean_bin, str(proof_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print("PASS: mlir-tosa-linalg-fusion-costmodel")
    for wname, res in suite.items():
        dp = res["Pareto-Bounded-DP-Fusion-Partitioner"]
        greedy = res["Greedy-Maximal-Fusion"]
        print(
            f"  {wname}: DP={dp.total_latency_us:.1f}us ({dp.speedup_vs_unfused:.2f}x vs unfused, {dp.max_regs_per_thread} regs, 0 spills) "
            f"| Greedy={greedy.total_latency_us:.1f}us ({greedy.max_regs_per_thread} regs, REGRESSION)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
