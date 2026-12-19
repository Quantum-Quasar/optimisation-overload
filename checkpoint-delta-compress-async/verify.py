#!/usr/bin/env python3
"""Deterministic verification contract for checkpoint-delta-compress-async."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import benchmark_async_pipeline, benchmark_compression


def main() -> int:
    comp = benchmark_compression(num_params=131072, seed=20261218)
    a1_bf16 = comp["algo1_bf16"]
    a1_fp32 = comp["algo1_fp32"]
    f1_bf16 = comp["f1_raw_bf16"]
    f1_fp32 = comp["f1_raw_fp32"]

    # Gate 1: Exact 0-bit-error lossless reconstruction for both BF16 and FP32
    assert a1_bf16.bit_mismatches == 0, f"BF16 bit mismatches: {a1_bf16.bit_mismatches}"
    assert a1_fp32.bit_mismatches == 0, f"FP32 bit mismatches: {a1_fp32.bit_mismatches}"

    # Gate 2: Algo 1 achieves >= 4.0x compression on BF16 and massively beats F1 raw zlib
    assert a1_bf16.compression_ratio >= 4.0, (
        f"Expected BF16 delta compression >= 4.0x, got {a1_bf16.compression_ratio:.2f}x"
    )
    assert a1_bf16.zero_exp_plane_pct >= 95.0, (
        f"Expected >= 95% zero exponent plane, got {a1_bf16.zero_exp_plane_pct:.2f}%"
    )
    assert f1_bf16.compression_ratio < 1.50, (
        f"Expected F1 raw BF16 zlib < 1.5x, got {f1_bf16.compression_ratio:.2f}x"
    )
    assert f1_fp32.compression_ratio < 1.35, (
        f"Expected F1 raw FP32 zlib < 1.35x, got {f1_fp32.compression_ratio:.2f}x"
    )
    assert a1_fp32.compression_ratio > 1.8 * f1_fp32.compression_ratio

    # Gate 3: Algo 2 async pipeline cuts amortized NVMe I/O >= 3.5x and achieves >99% goodput
    pipe = benchmark_async_pipeline(bf16_delta_ratio=a1_bf16.compression_ratio)
    a2 = pipe["algo2_async_delta"]
    f2 = pipe["f2_sync_uncompressed"]
    f3 = pipe["f3_unbounded_chain"]

    assert a2.io_reduction_vs_sync_x >= 3.5, f"Expected >= 3.5x I/O reduction, got {a2.io_reduction_vs_sync_x:.2f}x"
    assert a2.training_goodput_pct >= 99.0, f"Expected >= 99% goodput, got {a2.training_goodput_pct:.2f}%"
    assert f2.training_goodput_pct < 85.0, f"Expected F2 sync goodput < 85%, got {f2.training_goodput_pct:.2f}%"
    assert f3.worst_case_recovery_sec > 2.5 * a2.worst_case_recovery_sec, (
        f"Expected F3 unbounded chain recovery > 2.5x Algo 2, got {f3.worst_case_recovery_sec:.1f}s vs {a2.worst_case_recovery_sec:.1f}s"
    )

    # Gate 4: Verify Lean 4 proofs if available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run(
            [lean_bin, str(LAB_DIR / "proofs.lean")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean check failed:\n{proc.stderr}\n{proc.stdout}"

    summary = {
        "status": "PASS",
        "algo1_bf16_ratio_x": round(a1_bf16.compression_ratio, 3),
        "algo1_bf16_zero_exp_pct": round(a1_bf16.zero_exp_plane_pct, 2),
        "algo1_bf16_bit_mismatches": a1_bf16.bit_mismatches,
        "algo1_fp32_ratio_x": round(a1_fp32.compression_ratio, 3),
        "algo1_fp32_zero_exp_pct": round(a1_fp32.zero_exp_plane_pct, 2),
        "algo1_fp32_bit_mismatches": a1_fp32.bit_mismatches,
        "f1_raw_bf16_ratio_x": round(f1_bf16.compression_ratio, 3),
        "f1_raw_fp32_ratio_x": round(f1_fp32.compression_ratio, 3),
        "algo2_io_reduction_x": round(a2.io_reduction_vs_sync_x, 3),
        "algo2_amort_io_gb": round(a2.amortized_io_gb_per_ckpt, 2),
        "algo2_goodput_pct": round(a2.training_goodput_pct, 2),
        "algo2_recovery_sec": round(a2.worst_case_recovery_sec, 2),
        "f2_sync_stall_sec": round(f2.stall_sec_per_ckpt, 2),
        "f2_sync_goodput_pct": round(f2.training_goodput_pct, 2),
        "f3_unbounded_recovery_sec": round(f3.worst_case_recovery_sec, 2),
        "f3_vs_algo2_recovery_blowup_x": round(f3.worst_case_recovery_sec / a2.worst_case_recovery_sec, 2),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
