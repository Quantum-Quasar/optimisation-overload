"""Deterministic verification contract for mpc-2pc-secure-transformer-infer."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import run_benchmark


def main() -> int:
    res = run_benchmark(seed=42)
    exact = res["exact"]
    costs = res["costs"]
    h = costs["hybrid"]
    f1 = costs["f1_gmw"]
    f2 = costs["f2_scalar"]
    f3 = costs["f3_gc_matmul"]

    # Claim C1: Exact Z_{2^64} ring parity & QKV fusion
    assert exact["ring_mismatches"] == 0, f"Ring mismatches: {exact['ring_mismatches']}"
    assert exact["fp64_rel_l2_err"] < 1e-4, f"FP64 rel L2 err too high: {exact['fp64_rel_l2_err']}"
    assert exact["fused_qkv_rounds"] == 1
    assert exact["relu_gc_rounds"] == 2
    assert abs(exact["qkv_input_opening_reduction_x"] - 3.0) < 1e-9

    # Claim C2: WAN latency & comm speedups over F1, F2, F3
    assert h.online_rounds == 132 and f1.online_rounds == 756
    assert res["vs_f1_round_reduction_x"] >= 5.0
    assert res["vs_f1_latency_speedup_x"] >= 3.0
    assert res["vs_f2_comm_reduction_x"] >= 50.0
    assert res["vs_f2_latency_speedup_x"] >= 20.0
    assert res["vs_f3_comm_reduction_x"] >= 1e5

    # Verify Lean 4 proofs if lean is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proofs_path = Path(__file__).parent / "proofs.lean"
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stderr}"

    print("PASS: mpc-2pc-secure-transformer-infer")
    print(f"  C1 Exactness: ring_mismatches={exact['ring_mismatches']}, fp64_relL2={exact['fp64_rel_l2_err']:.2e}, qkv_input_reuse={exact['qkv_input_opening_reduction_x']:.1f}x")
    print(f"  C2 Hybrid:    rounds={h.online_rounds}, comm={h.online_bytes/1e6:.2f} MB, WAN_lat={h.total_latency_ms:.1f} ms")
    print(f"  F1 GMW:       rounds={f1.online_rounds} ({res['vs_f1_round_reduction_x']:.2f}x), WAN_lat={f1.total_latency_ms:.1f} ms ({res['vs_f1_latency_speedup_x']:.2f}x slower)")
    print(f"  F2 Scalar:    comm={f2.online_bytes/1e6:.1f} MB ({res['vs_f2_comm_reduction_x']:.1f}x), WAN_lat={f2.total_latency_ms:.1f} ms ({res['vs_f2_latency_speedup_x']:.1f}x slower)")
    print(f"  F3 GC Matmul: comm={f3.online_bytes/1e9:.1f} GB ({res['vs_f3_comm_reduction_x']:.0f}x comm blowup)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
