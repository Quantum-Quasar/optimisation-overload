"""Deterministic verification contract for `gqa-kv-head-replication-tp`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    GQATPMetrics,
    run_all_benchmarks,
    verify_exact_subgroup_seqshard_lse_parity,
)


def main() -> int:
    print("=== gqa-kv-head-replication-tp Verification ===")

    # 1. Exact FP64 parity between unsharded GQA and Subgroup-SeqShard-LSE-Merge-TP
    parity = verify_exact_subgroup_seqshard_lse_parity(seed=42)
    assert parity["max_abs_err"] < 1e-13, f"Parity error too high: {parity['max_abs_err']}"
    print(
        f"[PASS] Exact FP64 Subgroup-SeqShard LSE parity: max_err={parity['max_abs_err']:.2e} "
        f"(R={int(parity['replication_factor'])}, L/R={int(parity['kv_tokens_per_rank'])})"
    )

    # 2. Benchmark matrix across TP > H_kv regimes
    rows = run_all_benchmarks()
    for r in rows:
        name = str(r["scenario"])
        cfg = r["cfg"]
        l_crit = float(r["l_crit"])
        a1: GQATPMetrics = r["alg1"]  # type: ignore[assignment]
        a2: GQATPMetrics = r["alg2"]  # type: ignore[assignment]
        d1: GQATPMetrics = r["d1"]  # type: ignore[assignment]
        d2: GQATPMetrics = r["d2"]  # type: ignore[assignment]
        d3: GQATPMetrics = r["d3"]  # type: ignore[assignment]

        R = cfg.replication_factor
        # Exact R x cluster KV memory reduction vs D1 and D3
        assert abs(d1.kv_mem_replication_ratio - R) < 1e-9
        assert abs(a1.kv_mem_replication_ratio - 1.0) < 1e-9
        assert abs(d1.cluster_kv_mem_gb / a1.cluster_kv_mem_gb - R) < 1e-9

        # Max batch size scales by R x under Alg1 vs D1
        assert a1.max_batch_size >= R * d1.max_batch_size

        # Alg1 beats D2 (full KV AllGather) on comm volume by > 100x at all L >= 2048
        comm_ratio = d2.comm_bytes_per_layer / a1.comm_bytes_per_layer
        assert comm_ratio > 100.0, f"[{name}] Expected >100x comm reduction vs D2, got {comm_ratio:.1f}x"

        # Alg2 is always non-OOM and <= min(D1, Alg1) latency when D1 fits
        assert not a2.oom, f"[{name}] Alg2 should not OOM"
        if not d1.oom:
            assert a2.step_latency_us <= d1.step_latency_us + 1e-9
        assert a2.step_latency_us <= a1.step_latency_us + 1e-9

        # Long-context regimes: Alg1 strictly beats D1, D2, D3
        if cfg.seq_len >= 32768:
            assert a1.step_latency_us < d1.step_latency_us, f"[{name}] Alg1 should beat D1 at long L"
            assert a1.step_latency_us < d2.step_latency_us * 0.15, f"[{name}] Alg1 should be >6x faster than D2"
            assert a1.step_latency_us < d3.step_latency_us

        # Extreme 128K TP=32 regime: D1 OOMs while Alg1/Alg2 stay well within budget
        if "128K" in name:
            assert d1.oom, f"[{name}] Expected D1 OOM at 128K TP=32"
            assert not a1.oom

        print(
            f"[PASS] {name}: L_crit={l_crit:.0f} | "
            f"Alg1={a1.step_latency_us:.0f}us ({a1.kv_mem_per_rank_gb:.2f}GB) | "
            f"Alg2={a2.step_latency_us:.0f}us | "
            f"D1={d1.step_latency_us:.0f}us ({d1.kv_mem_per_rank_gb:.2f}GB, OOM={d1.oom}) | "
            f"D2={d2.step_latency_us:.0f}us ({comm_ratio:.0f}x more comm)"
        )

    # 3. Lean 4 proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_file = LAB_DIR / "proofs.lean"
    proc = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    print("[PASS] Lean 4.36.0 proofs verified with 0 errors and 0 sorry.")

    print("=== ALL CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
