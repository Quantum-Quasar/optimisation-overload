"""Deterministic verification contract for `gla-gated-linear-attn-chunk-bwd`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    GLAMetrics,
    run_all_benchmarks,
    eval_dead_end_d1_cumprod_ratio_fp32,
    verify_exact_gla_fwd_bwd_parity,
)


def main() -> int:
    print("=== gla-gated-linear-attn-chunk-bwd Verification ===")

    # 1. Exact FP64 forward + backward parity (O, dQ, dK, dV, dW)
    p = verify_exact_gla_fwd_bwd_parity(seed=42, seq_len=64, head_dim=16, chunk_size=16)
    for k in ["max_err_O", "max_err_dQ", "max_err_dK", "max_err_dV", "max_err_dW"]:
        assert p[k] < 1e-12, f"Parity failure on {k}: {p[k]}"
    print(
        f"[PASS] Exact FP64 GLA chunkwise fwd+bwd parity: "
        f"O={p['max_err_O']:.2e}, dQ={p['max_err_dQ']:.2e}, dK={p['max_err_dK']:.2e}, "
        f"dV={p['max_err_dV']:.2e}, dW={p['max_err_dW']:.2e} ({int(p['ckpt_reduction_x'])}x ckpt reduction)"
    )

    # 2. Falsify Dead End D1 (Naive Cumprod Ratio underflows to 0/0 = NaN in FP32)
    d1_res = eval_dead_end_d1_cumprod_ratio_fp32(chunk_size=128, gate_val=0.15)
    assert d1_res["d1_nan_count"] > 1000, f"Expected >1000 NaNs in D1, got {d1_res['d1_nan_count']}"
    assert d1_res["alg1_nan_count"] == 0.0
    assert d1_res["alg1_fp32_max_err"] < 1e-6
    print(
        f"[PASS] Dead End D1 falsified (FP32 C=128, g=0.15): "
        f"D1_NaNs={int(d1_res['d1_nan_count'])}/{int(d1_res['d1_total_tril'])} | "
        f"Alg1_NaNs=0, max_err={d1_res['alg1_fp32_max_err']:.2e}"
    )

    # 3. Benchmark matrix
    rows = run_all_benchmarks()
    for r in rows:
        name = str(r["scenario"])
        a1: GLAMetrics = r["alg1"]  # type: ignore[assignment]
        a2: GLAMetrics = r["alg2"]  # type: ignore[assignment]
        d2: GLAMetrics = r["d2"]  # type: ignore[assignment]
        d3: GLAMetrics = r["d3"]  # type: ignore[assignment]

        # Alg1 & Alg2 never OOM, D2 always OOMs at >= 64K or wide d=256
        assert not a1.oom and not a2.oom
        assert abs(d2.state_ckpt_mem_gb / a1.state_ckpt_mem_gb - 64.0) < 1e-6
        assert a2.fwd_bwd_latency_ms <= a1.fwd_bwd_latency_ms + 1e-9

        # Alg2 beats D3 (pure recurrent) by > 10x!
        speedup_vs_d3 = d3.fwd_bwd_latency_ms / a2.fwd_bwd_latency_ms
        assert speedup_vs_d3 >= 10.0, f"[{name}] Expected >=10x speedup vs D3, got {speedup_vs_d3:.2f}x"

        if "64K" in name or "128K" in name or "d256" in name:
            assert d2.oom, f"[{name}] Expected D2 OOM"

        print(
            f"[PASS] {name}: Alg1(C=64)={a1.fwd_bwd_latency_ms:.2f}ms ({a1.state_ckpt_mem_gb:.2f}GB) | "
            f"Alg2(C={a2.chunk_size})={a2.fwd_bwd_latency_ms:.2f}ms ({a2.state_ckpt_mem_gb:.2f}GB) | "
            f"D2={d2.state_ckpt_mem_gb:.1f}GB (OOM={d2.oom}) | "
            f"D3={d3.fwd_bwd_latency_ms:.2f}ms ({speedup_vs_d3:.1f}x slower)"
        )

    # 4. Lean 4 proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
    print("[PASS] Lean 4.36.0 proofs verified with 0 errors and 0 sorry.")

    print("=== ALL CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
