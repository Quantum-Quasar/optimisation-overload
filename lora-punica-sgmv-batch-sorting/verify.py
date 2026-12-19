"""Verification entrypoint for Wave 76 Lab 5: lora-punica-sgmv-batch-sorting."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import H100_LORA_SGMV_SPEC, evaluate_all_sgmv_methods


def main() -> int:
    # 1. Pure Lean 4.36.0 core proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    assert os.path.exists(lean_bin), f"Lean binary not found at {lean_bin}"
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"

    # 2. Evaluate all batched LoRA SGMV policies
    res = evaluate_all_sgmv_methods(H100_LORA_SGMV_SPEC, batch_size=512, seed=7605)
    sorted_m = res["adapter_sorted_sgmv"]
    dp_m = res["dp_rank_bucket_sgmv"]
    d1 = res["d1_unsorted_sgmv"]
    d2 = res["d2_global_maxrank_pad"]
    d3 = res["d3_seq_per_adapter_gemm"]

    # Exactness contract: FP64 LoRA delta parity < 1e-13 across all policies
    for m in res.values():
        assert m.max_lora_fp64_err < 1e-13, f"{m.method} FP64 LoRA err {m.max_lora_fp64_err}"
        assert m.batch_size == 512

    # Claim C1: Adapter-Sorted-SGMV-Coalesce coalesces 504 -> 64 segments (0% padding) and beats D1/D2/D3
    assert sorted_m.segments == sorted_m.unique_adapters == 64
    assert sorted_m.padding_overhead_pct == 0.0
    assert sorted_m.total_latency_us < d1.total_latency_us * 0.35
    assert sorted_m.total_latency_us < d2.total_latency_us * 0.55
    assert sorted_m.total_latency_us < d3.total_latency_us * 0.15

    # Claim C2: DP-Rank-Bucket-SGMV-Opt strictly beats Adapter-Sorted-SGMV and all 3 dead ends
    assert dp_m.total_latency_us < sorted_m.total_latency_us * 0.90
    assert dp_m.total_latency_us < d1.total_latency_us * 0.28
    assert dp_m.total_latency_us < d2.total_latency_us * 0.45
    assert dp_m.total_latency_us < d3.total_latency_us * 0.11
    assert 1 < len(dp_m.buckets) < 5
    assert dp_m.padding_overhead_pct < d2.padding_overhead_pct * 0.10

    # Dead-end falsifications
    assert d1.segments > 450 and d1.hbm_weight_mb > 1000.0
    assert d2.padding_overhead_pct > 400.0 and d2.hbm_weight_mb > 800.0
    assert d3.kernel_launches == 64 and d3.total_latency_us > 1200.0

    print(
        f"[H100-70B-LoRA B=512 U=64] "
        f"SortedSGMV={sorted_m.total_latency_us:.1f}us (segs={sorted_m.segments}, pad=0%) | "
        f"DP-Bucket={dp_m.total_latency_us:.1f}us (buckets={dp_m.buckets}, pad={dp_m.padding_overhead_pct:.1f}%) | "
        f"D1_Unsorted={d1.total_latency_us:.1f}us (segs={d1.segments}) | "
        f"D2_MaxPad={d2.total_latency_us:.1f}us (pad={d2.padding_overhead_pct:.1f}%) | "
        f"D3_SeqGEMM={d3.total_latency_us:.1f}us | err={dp_m.max_lora_fp64_err:.1e}"
    )
    print("PASS: lora-punica-sgmv-batch-sorting verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
