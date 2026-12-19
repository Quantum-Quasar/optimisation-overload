"""Verification entrypoint for Wave 76 Lab 4: kv-cache-migration-live-autoscal."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import H100_RDMA400G_70B_SPEC, evaluate_all_migration_policies


def main() -> int:
    # 1. Pure Lean 4.36.0 core proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    assert os.path.exists(lean_bin), f"Lean binary not found at {lean_bin}"
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"

    # 2. Evaluate migration policies
    res = evaluate_all_migration_policies(H100_RDMA400G_70B_SPEC)
    precopy = res["live_precopy_delta"]
    paced = res["bandwidth_paced_hybrid"]
    d1 = res["d1_abort_recompute"]
    d2 = res["d2_stop_the_world"]
    d3 = res["d3_drain_only_wait"]

    # Exactness contract: FP64 KV state parity < 1e-13 across all policies
    for m in res.values():
        assert m.max_kv_fp64_err < 1e-13, f"{m.policy} KV err {m.max_kv_fp64_err}"

    # Claim C1: Live-PreCopy-Delta-Migration achieves 0 aborts, <1ms p99 cutover pause
    # (>100x lower than STW D2), and >20x faster drain than Drain-Only D3
    assert precopy.aborted_requests == 0
    assert precopy.p99_pause_ms < 1.0
    assert precopy.p99_pause_ms < d2.p99_pause_ms * 0.01
    assert precopy.replica_drain_time_ms < d3.replica_drain_time_ms * 0.05

    # Claim C2: Bandwidth-Paced-Hybrid-PreCopy achieves 0 aborts, 0 co-located ITL SLO
    # violations, <10ms p99 pause (>15x lower than D2), lower RDMA bytes than unpaced,
    # and >20x faster drain than D3
    assert paced.aborted_requests == 0
    assert paced.colocated_slo_violations == 0
    assert paced.colocated_decode_itl_ms <= H100_RDMA400G_70B_SPEC.itl_slo_ms
    assert paced.p99_pause_ms < 10.0
    assert paced.p99_pause_ms < d2.p99_pause_ms * 0.06
    assert paced.total_rdma_gb < precopy.total_rdma_gb
    assert paced.replica_drain_time_ms < d3.replica_drain_time_ms * 0.05

    # Dead-end falsifications
    assert d1.aborted_requests == 12 and d1.p99_pause_ms > 500.0
    assert d2.p99_pause_ms > 150.0 and d2.colocated_slo_violations >= 10
    assert d3.replica_drain_time_ms > 20000.0

    print(
        f"[H100-400G-RDMA 12-Req Drain] "
        f"PreCopy: aborts={precopy.aborted_requests} p99={precopy.p99_pause_ms:.2f}ms drain={precopy.replica_drain_time_ms:.1f}ms | "
        f"PacedHybrid: aborts={paced.aborted_requests} coloc_viol={paced.colocated_slo_violations} p99={paced.p99_pause_ms:.2f}ms drain={paced.replica_drain_time_ms:.1f}ms | "
        f"D1_Abort p99={d1.p99_pause_ms:.1f}ms (aborts={d1.aborted_requests}) | "
        f"D2_STW p99={d2.p99_pause_ms:.1f}ms | D3_Wait drain={d3.replica_drain_time_ms:.1f}ms"
    )
    print("PASS: kv-cache-migration-live-autoscal verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
