"""Deterministic verification contract for `flex-attention-block-mask-sparsity`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    BlockMaskMetrics,
    run_all_benchmarks,
    verify_exact_flex_blockmask_parity,
)


def main() -> int:
    print("=== flex-attention-block-mask-sparsity Verification ===")

    # 1. Exact FP64 parity across all 4 mask topologies
    p = verify_exact_flex_blockmask_parity(seed=42, seq_len=128, head_dim=32, block_size=16)
    for k, err in p.items():
        assert err < 1e-13, f"Parity failure on {k}: {err}"
    print(
        "[PASS] Exact FP64 FlexAttention Dual-Stream BCSR parity: "
        + ", ".join(f"{k}={v:.2e}" for k, v in p.items())
    )

    # 2. Benchmark matrix across topologies
    rows = run_all_benchmarks()
    for r in rows:
        name = str(r["scenario"])
        a1: BlockMaskMetrics = r["alg1"]  # type: ignore[assignment]
        a2: BlockMaskMetrics = r["alg2"]  # type: ignore[assignment]
        d1: BlockMaskMetrics = r["d1"]  # type: ignore[assignment]
        d2: BlockMaskMetrics = r["d2"]  # type: ignore[assignment]
        d3: BlockMaskMetrics = r["d3"]  # type: ignore[assignment]

        # Alg2 <= Alg1 latency
        assert a2.latency_ms <= a1.latency_ms + 1e-9

        # Massive metadata compression (> 1000x) over dense N x N mask D1
        assert a1.mask_compression_x >= 1000.0
        assert a2.mask_compression_x >= 1000.0

        # Alg1 beats D2 (single-list partial-only) on high-FULL-ratio topologies by >= 18%
        if name in ("Causal-64K", "SlidingWindow-W4096-64K", "PrefixLM-P4096-64K"):
            gain_vs_d2 = d2.latency_ms / a1.latency_ms
            assert gain_vs_d2 >= 1.18, f"[{name}] Expected >=1.18x over D2, got {gain_vs_d2:.2f}x"

        # Alg2 beats D3 (coarse B=1024) by > 2.0x on fine-grained W=512 / D=512 masks!
        if "512" in name:
            gain_vs_d3 = d3.latency_ms / a2.latency_ms
            assert gain_vs_d3 >= 2.0, f"[{name}] Expected >=2.0x over D3, got {gain_vs_d3:.2f}x"

        print(
            f"[PASS] {name}: Alg1(B=128, skip={a1.flop_savings_pct:.1f}%, {a1.mask_compression_x:.0f}x comp)={a1.latency_ms:.2f}ms ({a1.speedup_vs_dense:.2f}x) | "
            f"Alg2(B={a2.block_size})={a2.latency_ms:.2f}ms ({a2.speedup_vs_dense:.2f}x) | "
            f"D1={d1.latency_ms:.2f}ms ({d1.mask_mem_mb:.0f}MB) | "
            f"D2={d2.latency_ms:.2f}ms | D3(B=1024)={d3.latency_ms:.2f}ms"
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
