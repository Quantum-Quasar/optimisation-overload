"""Unit and parity tests for `elastic-cluster-checkpointless-rec/`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import (
    ClusterConfig,
    run_all_benchmarks,
    simulate_recovery_pathways,
    verify_elastic_batch_invariance,
    verify_peer_replica_bit_exactness,
)


def test_peer_replica_exact_recovery_across_racks() -> None:
    for rack in (0, 17, 31, 63):
        mismatches, shards = verify_peer_replica_bit_exactness(
            num_racks=64, shards_per_rack=16, failed_rack=rack, seed=42 + rack
        )
        assert mismatches == 0
        assert shards == 16


def test_elastic_batch_invariance_exact() -> None:
    orig, shrunk, exact = verify_elastic_batch_invariance(
        dp_orig=256, dp_shrunk=240, micro_batch=2, grad_accum_orig=15
    )
    assert exact is True
    assert orig == 7680
    assert shrunk == 7680


def test_sub10s_sla_for_novel_pathways() -> None:
    res = simulate_recovery_pathways(ClusterConfig())
    assert res["RDMA-PeerMirror-Sub10s"].recovery_max_sec < 10.0
    assert res["Elastic-ShrinkGrow-StepGuard"].recovery_max_sec < 5.0
    assert res["RDMA-PeerMirror-Sub10s"].ettr_goodput > 0.99


def test_pfs_and_cold_nccl_violate_sub10s_sla() -> None:
    res = simulate_recovery_pathways(ClusterConfig())
    assert res["Sync-PFS-Checkpoint-Reload"].recovery_p99_sec > 200.0
    assert res["Full-Cluster-Cold-NCCL-Reinit"].recovery_p99_sec > 45.0
    assert res["Sync-PFS-Checkpoint-Reload"].ettr_goodput < 0.80


def test_deterministic_benchmarks() -> None:
    r1 = run_all_benchmarks(ClusterConfig(seed=77))
    r2 = run_all_benchmarks(ClusterConfig(seed=77))
    assert r1 == r2
