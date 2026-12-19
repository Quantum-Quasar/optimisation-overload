"""Pytest suite for DeepEP Hierarchical Node-Deduplicated All-to-All MoE Dispatch & Combine."""

from __future__ import annotations

import pathlib
import sys
import numpy as np
import pytest

LAB_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    ClusterConfig,
    evaluate_communication,
    generate_routing_workload,
    run_full_benchmark,
    verify_exact_parity,
)
from verify import check_lean_proofs  # noqa: E402


def test_lean_proofs_compile_and_hygiene() -> None:
    """Pure Lean 4 Init-only proofs compile cleanly with >= 10 theorems and zero sorry/axiom."""
    num_theorems = check_lean_proofs()
    assert num_theorems >= 10


@pytest.mark.parametrize(
    "regime",
    ["uniform", "node_limited_M4", "node_limited_M3", "node_limited_M2", "zipf_clustered"],
)
def test_exact_delivery_and_combine_parity(regime: str) -> None:
    """DeepEP two-level dispatch + combine matches flat All-to-All to FP64 machine precision."""
    cfg = ClusterConfig()
    max_diff, exact_delivery = verify_exact_parity(
        cfg, num_tokens=96, sim_dim=24, regime=regime, seed=123
    )
    assert exact_delivery is True
    assert max_diff < 1e-12


def test_dedup_upper_bound_min_k_N() -> None:
    """Per-token deduplicated inter-node sends never exceed min(k, N_nodes - 1) for remote nodes."""
    cfg = ClusterConfig(num_nodes=4, gpus_per_node=8, experts_per_gpu=4, top_k=8)
    wl = generate_routing_workload(cfg, num_tokens=512, regime="uniform", seed=11)
    metrics = evaluate_communication(cfg, wl)
    # Since N_nodes = 4 < k = 8, remote nodes per token <= N_nodes - 1 = 3 < k
    assert metrics.avg_dedup_remote_sends_per_tok <= cfg.num_nodes - 1
    assert metrics.dedup_ib_dispatch_msgs < metrics.flat_ib_dispatch_msgs


def test_node_limited_routing_achieves_2x_to_4x_ib_reduction() -> None:
    """On 8-node x 8-GPU cluster at k=8, M=4..2 achieves >=2.0x to >=3.3x IB traffic reduction."""
    cfg = ClusterConfig()
    wl_m4 = generate_routing_workload(cfg, 4096, "node_limited_M4", seed=42)
    wl_m2 = generate_routing_workload(cfg, 4096, "node_limited_M2", seed=43)
    r_m4 = evaluate_communication(cfg, wl_m4)
    r_m2 = evaluate_communication(cfg, wl_m2)

    assert r_m4.ib_total_reduction_x >= 2.0
    assert r_m2.ib_total_reduction_x >= 3.3
    assert r_m2.ib_total_reduction_x > r_m4.ib_total_reduction_x


def test_hopper_nvlink_latency_speedup_over_flat() -> None:
    """With 450 GB/s NVLink vs 50 GB/s IB (9x ratio), two-level dispatch+combine beats flat."""
    bench = run_full_benchmark(num_tokens_per_gpu=256, seed=42)
    results = {r.regime: r for r in bench["results"]}  # type: ignore[union-attr]
    assert results["uniform"].latency_speedup_x > 1.2
    assert results["node_limited_M4"].latency_speedup_x > 1.6
    assert results["node_limited_M2"].latency_speedup_x > 2.3


def test_graveyard_all_node_broadcast_inflation() -> None:
    """Unconditional broadcast to all N-1 remote nodes severely inflates IB traffic under M-limited routing."""
    cfg = ClusterConfig()
    wl_m2 = generate_routing_workload(cfg, 2048, "node_limited_M2", seed=5)
    r = evaluate_communication(cfg, wl_m2)
    assert r.broadcast_vs_dedup_inflation_x > 3.8
    assert r.broadcast_ib_dispatch_msgs > r.flat_ib_dispatch_msgs


def test_graveyard_dispatch_only_dedup_loses_combine_gains() -> None:
    """Omitting intra-node NVLink pre-reduction on combine cuts M=2 total IB reduction by >50%."""
    cfg = ClusterConfig()
    wl_m2 = generate_routing_workload(cfg, 2048, "node_limited_M2", seed=6)
    r = evaluate_communication(cfg, wl_m2)
    assert r.dispatch_only_dedup_total_reduction_x < 1.6
    assert r.ib_total_reduction_x > 2.0 * r.dispatch_only_dedup_total_reduction_x


def test_graveyard_pcie_only_node_latency_regression() -> None:
    """When intra-node bandwidth (32 GB/s PCIe) < IB (50 GB/s), two-level forwarding regresses (<1.0x)."""
    pcie_cfg = ClusterConfig(nvlink_bw_gbps=32.0, ib_bw_gbps=50.0)
    wl_m4 = generate_routing_workload(pcie_cfg, 2048, "node_limited_M4", seed=7)
    r = evaluate_communication(pcie_cfg, wl_m4)
    assert r.latency_speedup_x < 0.6
    assert r.dedup_latency_us > r.flat_latency_us
