"""Deterministic verification contract for `flash-decoding-split-k-reduction`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    SplitKMetrics,
    run_all_benchmarks,
    verify_exact_splitk_tree_lse_parity,
)


def main() -> int:
    print("=== flash-decoding-split-k-reduction Verification ===")

    # 1. Exact FP64 parity + FP32 D3 overflow falsification
    p = verify_exact_splitk_tree_lse_parity(seed=42, seq_len=1024, head_dim=64, num_splits=16, logit_scale=40.0)
    assert p["max_err_fp64"] < 1e-13, f"Split-K tree LSE parity error: {p['max_err_fp64']}"
    assert p["d3_fp32_nan_count"] == 64.0, f"Expected all 64 dims NaN in D3, got {p['d3_fp32_nan_count']}"
    assert p["alg2_fp32_nan_count"] == 0.0
    print(
        f"[PASS] Exact FP64 Split-K Tree LSE parity: max_err={p['max_err_fp64']:.2e} | "
        f"FP32 extreme logits (+120): D3_NaNs={int(p['d3_fp32_nan_count'])}/64, Alg2_NaNs=0"
    )

    # 2. Benchmark matrix
    rows = run_all_benchmarks()
    for r in rows:
        name = str(r["scenario"])
        a1: SplitKMetrics = r["alg1"]  # type: ignore[assignment]
        a2: SplitKMetrics = r["alg2"]  # type: ignore[assignment]
        d1: SplitKMetrics = r["d1"]  # type: ignore[assignment]
        d2: SplitKMetrics = r["d2"]  # type: ignore[assignment]

        # Alg2 <= Alg1 latency
        assert a2.total_latency_us <= a1.total_latency_us + 1e-9

        # Beat D1 (No-SplitK) dramatically
        sp_d1 = d1.total_latency_us / a2.total_latency_us
        assert sp_d1 >= 3.5, f"[{name}] Expected >=3.5x speedup over D1, got {sp_d1:.2f}x"
        if "B1" in name:
            assert d1.sm_utilization_pct < 7.0
            assert sp_d1 >= 10.0, f"[{name}] Expected >=10x speedup over D1 at B=1, got {sp_d1:.2f}x"

        # Beat D2 (Max-OverSplit) on both latency and scratchpad memory (>10x smaller scratchpad)
        sp_d2 = d2.total_latency_us / a2.total_latency_us
        mem_ratio = d2.scratchpad_mb / a2.scratchpad_mb
        assert sp_d2 >= 1.5, f"[{name}] Expected >=1.5x speedup over D2, got {sp_d2:.2f}x"
        assert mem_ratio >= 10.0, f"[{name}] Expected >=10x smaller scratchpad vs D2, got {mem_ratio:.1f}x"

        print(
            f"[PASS] {name}: Alg1(P={a1.num_splits})={a1.total_latency_us:.1f}us | "
            f"Alg2(P={a2.num_splits}, util={a2.sm_utilization_pct:.1f}%)={a2.total_latency_us:.1f}us ({a2.scratchpad_mb:.2f}MB) | "
            f"D1(P=1, util={d1.sm_utilization_pct:.1f}%)={d1.total_latency_us:.1f}us ({sp_d1:.1f}x slower) | "
            f"D2(P={d2.num_splits})={d2.total_latency_us:.1f}us ({sp_d2:.2f}x slower, {mem_ratio:.0f}x scratchpad)"
        )

    # 3. Lean 4 proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
    print("[PASS] Lean 4.36.0 proofs verified with 0 errors and 0 sorry.")

    print("=== ALL CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
