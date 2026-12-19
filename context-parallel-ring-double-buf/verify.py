"""Deterministic verification entrypoint for `context-parallel-ring-double-buf/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from simulator import (
    RingCPConfig,
    run_benchmark_suite,
    simulate_adaptive_chunk_ring,
    simulate_db_zigzag_ring,
    simulate_naive_contiguous_ring,
    simulate_singlebuf_sync_ring,
)


def main() -> int:
    res = run_benchmark_suite(seed=42)
    f1 = res["f1_singlebuf"]
    f2 = res["f2_contiguous"]
    c1 = res["c1_db_zigzag"]
    c2 = res["c2_adaptive_chunk"]

    # 1. Exact FP64 parity gates (< 1e-13)
    assert res["rel_l2_c1"] < 1e-13, f"C1 FP64 parity failed: {res['rel_l2_c1']}"
    assert res["rel_l2_c2"] < 1e-13, f"C2 FP64 parity failed: {res['rel_l2_c2']}"

    # 2. Exact zig-zag causal load balance (min == max across all ranks)
    assert min(res["work_counts_c1"]) == max(res["work_counts_c1"])
    assert min(res["work_counts_c2"]) == max(res["work_counts_c2"])

    # 3. 100% IB latency hiding for C1 & C2 at 256K context
    assert abs(c1["overlap_efficiency"] - 1.0) < 1e-12
    assert abs(c2["overlap_efficiency"] - 1.0) < 1e-12
    assert c1["exposed_comm_ms"] == 0.0
    assert c2["exposed_comm_ms"] == 0.0

    # 4. C1 & C2 strictly beat both falsified baselines F1 and F2
    assert c1["step_ms"] < f1["step_ms"]
    assert c1["step_ms"] < f2["step_ms"]
    assert c2["step_ms"] <= c1["step_ms"]
    assert c2["kv_buf_mb"] < c1["kv_buf_mb"]  # 16x staging buffer reduction

    # 5. Speedup gates
    speedup_vs_f1 = f1["step_ms"] / c1["step_ms"]
    speedup_vs_f2 = f2["step_ms"] / c1["step_ms"]
    buf_reduction = c1["kv_buf_mb"] / c2["kv_buf_mb"]
    assert speedup_vs_f1 > 1.20, f"Expected >1.20x vs F1, got {speedup_vs_f1:.3f}x"
    assert speedup_vs_f2 > 1.93, f"Expected >1.93x vs F2, got {speedup_vs_f2:.3f}x"
    assert buf_reduction >= 16.0, f"Expected >=16x buffer reduction, got {buf_reduction:.1f}x"

    # 6. Check Lean 4 proofs if lean is available
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if Path(lean_bin).exists():
        proc = subprocess.run(
            [lean_bin, str(ROOT / "proofs.lean")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}"

    print("PASS: context-parallel-ring-double-buf")
    print(f"  C1 DB-ZigZag step_ms:        {c1['step_ms']:.3f} ms (overlap=100%, {speedup_vs_f1:.2f}x vs F1, {speedup_vs_f2:.2f}x vs F2)")
    print(f"  C2 Adaptive-Chunk step_ms:   {c2['step_ms']:.3f} ms (C*={int(c2['chunks'])}, buf={c2['kv_buf_mb']:.2f} MB vs {c1['kv_buf_mb']:.2f} MB)")
    print(f"  F1 SingleBuf-Sync step_ms:   {f1['step_ms']:.3f} ms (0% overlap)")
    print(f"  F2 Naive-Contiguous step_ms: {f2['step_ms']:.3f} ms ({f2['load_imbalance_x']:.2f}x causal imbalance)")
    print(f"  FP64 Parity relL2 (C1 / C2): {res['rel_l2_c1']:.3e} / {res['rel_l2_c2']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
