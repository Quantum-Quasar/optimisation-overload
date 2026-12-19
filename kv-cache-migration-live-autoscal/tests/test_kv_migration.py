"""Pytest suite for Wave 76 Lab 4: kv-cache-migration-live-autoscal."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB_DIR)

from simulator import (
    H100_RDMA400G_70B_SPEC,
    evaluate_all_migration_policies,
    verify_live_precopy_kv_tensor_parity,
)


def test_live_precopy_kv_tensor_exact_fp64_parity() -> None:
    err = verify_live_precopy_kv_tensor_parity(init_tokens=128, delta_rounds=(12, 3, 1))
    assert err < 1e-13


def test_live_precopy_zero_aborts_and_sub_ms_pause() -> None:
    res = evaluate_all_migration_policies(H100_RDMA400G_70B_SPEC)
    pc = res["live_precopy_delta"]
    assert pc.aborted_requests == 0
    assert pc.p99_pause_ms < 1.0
    assert pc.p99_pause_ms < res["d2_stop_the_world"].p99_pause_ms * 0.01


def test_bandwidth_paced_hybrid_eliminates_colocated_slo_violations() -> None:
    res = evaluate_all_migration_policies(H100_RDMA400G_70B_SPEC)
    paced = res["bandwidth_paced_hybrid"]
    assert paced.aborted_requests == 0
    assert paced.colocated_slo_violations == 0
    assert paced.colocated_decode_itl_ms <= H100_RDMA400G_70B_SPEC.itl_slo_ms
    assert paced.total_rdma_gb < res["live_precopy_delta"].total_rdma_gb


def test_live_migration_slashes_replica_drain_time_vs_drain_only() -> None:
    res = evaluate_all_migration_policies(H100_RDMA400G_70B_SPEC)
    d3 = res["d3_drain_only_wait"]
    assert res["live_precopy_delta"].replica_drain_time_ms < d3.replica_drain_time_ms * 0.05
    assert res["bandwidth_paced_hybrid"].replica_drain_time_ms < d3.replica_drain_time_ms * 0.05


def test_dead_ends_d1_d2_d3_falsified() -> None:
    res = evaluate_all_migration_policies(H100_RDMA400G_70B_SPEC)
    assert res["d1_abort_recompute"].aborted_requests == 12
    assert res["d1_abort_recompute"].p99_pause_ms > 500.0
    assert res["d2_stop_the_world"].p99_pause_ms > 150.0
    assert res["d3_drain_only_wait"].replica_drain_time_ms > 20000.0


def test_lean4_proofs_compile_cleanly() -> None:
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proc = subprocess.run(
        [lean_bin, os.path.join(LAB_DIR, "proofs.lean")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
