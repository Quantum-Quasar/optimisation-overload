"""Unit and numerical-parity tests for `fine-grained-shared-expert-split`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    ArchConfig,
    evaluate_split_config,
    pareto_granularity_optimizer,
    run_all_benchmarks,
    verify_exact_fine_grained_partition_parity,
)


def test_exact_fp64_partition_parity():
    p = verify_exact_fine_grained_partition_parity(seed=42)
    assert p["alg1_max_err"] < 1e-13
    assert p["alg2_max_err"] < 1e-13
    assert p["param_conservation_diff"] == 0.0


def test_shared_expert_cuts_alltoall_by_exact_25pct():
    for row in run_all_benchmarks():
        ratio = row["alg1"].a2a_bytes_mb / row["d3"].a2a_bytes_mb
        assert abs(ratio - 0.75) < 1e-9


def test_pareto_optimizer_selects_in_64_to_256_range():
    for row in run_all_benchmarks():
        assert row["alg2"].ne_routed in (64, 128, 256)
        assert row["alg2"].ns_shared >= 1
        assert row["alg2"].pareto_utility >= row["alg1"].pareto_utility - 1e-12


def test_ultrafine_1024_collapses_latency_and_ai():
    for row in run_all_benchmarks():
        assert row["d2"].layer_latency_ms / row["alg2"].layer_latency_ms >= 2.5
        assert row["d2"].gemm_ai_flops_per_byte < row["alg2"].gemm_ai_flops_per_byte


def test_coarse_8e_inferior_specialization():
    for row in run_all_benchmarks():
        assert row["alg1"].log2_combinations > row["d1"].log2_combinations * 5.0
        assert row["alg2"].pareto_utility / row["d1"].pareto_utility >= 1.2


def test_shared_expert_reduces_redundancy():
    cfg = ArchConfig("Unit", d_model=4096, d_ff_active_total=16384, total_ff_budget=524288, num_tokens=2048, ep_degree=8)
    no_shared = evaluate_split_config(cfg, "ns0", ne_routed=128, ns_shared=0, k_routed=8)
    two_shared = evaluate_split_config(cfg, "ns2", ne_routed=128, ns_shared=2, k_routed=6)
    assert two_shared.redundancy_frac < no_shared.redundancy_frac * 0.15
    assert pareto_granularity_optimizer(cfg).pareto_utility >= two_shared.pareto_utility - 1e-12
