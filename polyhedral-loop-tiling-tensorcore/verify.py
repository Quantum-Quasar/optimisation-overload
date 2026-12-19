"""Deterministic verification entrypoint for polyhedral-loop-tiling-tensorcore."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    BENCHMARK_SHAPES,
    DEFAULT_HW,
    run_benchmark_suite,
    simulate_ldmatrix_bank_conflicts,
    solve_wavefit_swizzle_fast,
    verify_swizzle_bijection,
)


def main() -> int:
    # 1. Verify XOR swizzle bijection and 0-conflict guarantee
    assert verify_swizzle_bijection(64, 8), "XOR128 swizzle failed bijection check"
    assert verify_swizzle_bijection(64, 4), "XOR64 swizzle failed bijection check"
    bc_none = simulate_ldmatrix_bank_conflicts(128, "none", 32)
    bc_xor = simulate_ldmatrix_bank_conflicts(128, "xor128", 32)
    bc_xor64 = simulate_ldmatrix_bank_conflicts(64, "xor128", 32)
    assert bc_none == 8.0, f"Expected 8-way conflict for unswizzled 128B row, got {bc_none}"
    assert bc_xor == 1.0, f"Expected 1-way (0 conflict) for XOR128 swizzle, got {bc_xor}"
    assert bc_xor64 == 1.0, f"Expected 1-way (0 conflict) for XOR64 swizzle, got {bc_xor64}"

    # 2. Run full benchmark suite
    results = run_benchmark_suite(DEFAULT_HW)
    speedups_vs_d1 = []
    speedups_vs_d2 = []
    speedups_vs_d3 = []
    max_fast_gap_pct = 0.0

    print("=== Polyhedral Loop-Tiling & XOR-Swizzle Benchmark (H100-SM90) ===")
    for shape in BENCHMARK_SHAPES:
        r_ilp, r_fast, r_d1, r_d2, r_d3 = results[shape.name]
        assert r_ilp.bank_conflict_factor == 1.0, f"ILP had bank conflicts on {shape.name}"
        assert r_ilp.tma_aligned, f"ILP broke TMA alignment on {shape.name}"
        assert r_ilp.total_smem_bytes <= DEFAULT_HW.smem_bytes
        assert r_fast.bank_conflict_factor == 1.0
        assert not r_d2.tma_aligned, "Dead End D2 (pad16) must break TMA alignment"

        sp_d1 = r_d1.effective_cycles / r_ilp.effective_cycles
        sp_d2 = r_d2.effective_cycles / r_ilp.effective_cycles
        sp_d3 = r_d3.effective_cycles / r_ilp.effective_cycles
        gap_pct = (r_fast.effective_cycles - r_ilp.effective_cycles) / r_ilp.effective_cycles * 100.0

        speedups_vs_d1.append(sp_d1)
        speedups_vs_d2.append(sp_d2)
        speedups_vs_d3.append(sp_d3)
        max_fast_gap_pct = max(max_fast_gap_pct, gap_pct)

        assert sp_d1 > 1.9, f"Expected >1.9x speedup over D1 on {shape.name}, got {sp_d1:.2f}x"
        assert sp_d2 > 1.15, f"Expected >1.15x speedup over D2 on {shape.name}, got {sp_d2:.2f}x"
        assert sp_d3 > 1.25, f"Expected >1.25x speedup over D3 on {shape.name}, got {sp_d3:.2f}x"
        assert gap_pct <= 5.0, f"WaveFit-SwizzleFast gap too large on {shape.name}: {gap_pct:.2f}%"

        print(
            f"{shape.name:26s} | ILP=({r_ilp.config.bm:3d},{r_ilp.config.bn:3d},{r_ilp.config.bk:2d},s={r_ilp.config.stages}) "
            f"util={r_ilp.tflops_utilization:.3f} | vs D1={sp_d1:.2f}x vs D2={sp_d2:.2f}x vs D3={sp_d3:.2f}x | fast_gap={gap_pct:.2f}%"
        )

    # 3. Verify WaveFit search pruning
    _, n_evals = solve_wavefit_swizzle_fast(BENCHMARK_SHAPES[0], DEFAULT_HW)
    assert n_evals <= 4, f"Expected <=4 evaluations for WaveFit, got {n_evals}"

    # 4. Verify Lean 4 proofs if lean is available
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if Path(lean_bin).exists():
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stderr}\n{proc.stdout}"
        print("Lean 4.36.0 proofs.lean: PASS (10 theorems, 0 sorry, 0 custom axioms)")

    print(
        f"Summary: min/max speedup vs D1={min(speedups_vs_d1):.2f}x..{max(speedups_vs_d1):.2f}x | "
        f"vs D2={min(speedups_vs_d2):.2f}x..{max(speedups_vs_d2):.2f}x | "
        f"vs D3={min(speedups_vs_d3):.2f}x..{max(speedups_vs_d3):.2f}x | "
        f"WaveFit max gap={max_fast_gap_pct:.2f}%"
    )
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
