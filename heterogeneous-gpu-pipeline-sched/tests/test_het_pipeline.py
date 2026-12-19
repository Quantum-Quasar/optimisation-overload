"""Unit and numerical-parity tests for `heterogeneous-gpu-pipeline-sched`."""

from __future__ import annotations

import os
import sys

import pytest

_LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from benchmarks import (  # noqa: E402
    run_dp_bruteforce_parity_suite,
    run_early_stage_small_hbm_graveyard,
    run_interconnect_alignment_benchmark,
    run_primary_mixed_cluster_benchmark,
    run_tight_hbm_oom_benchmark,
)
from hardware import (  # noqa: E402
    GPU_TIERS,
    InterconnectConfig,
    ModelConfig,
    WORKLOADS,
    make_cluster,
    resolve_link,
)
from scheduler import (  # noqa: E402
    bruteforce_optimal_partition,
    greedy_throughput_partition,
    hetpipe_dp_adaptive,
    hetpipe_dp_partition,
    homogeneous_fallback,
    uniform_partition,
)
from simulator import (  # noqa: E402
    evaluate_stage_memory,
    simulate_1f1b_makespan,
)


def test_gpu_tier_specs_and_interconnect_downgrade() -> None:
    b200 = GPU_TIERS["B200"]
    h100 = GPU_TIERS["H100"]
    a100 = GPU_TIERS["A100_80GB"]
    assert b200.bf16_tflops > h100.bf16_tflops > a100.bf16_tflops
    assert b200.usable_hbm_gb > h100.usable_hbm_gb == a100.usable_hbm_gb

    fab = InterconnectConfig(same_tier_nvlink_stages=True)
    l_nv = resolve_link(b200, b200, fab)
    l_cross = resolve_link(b200, a100, fab)
    assert not l_nv.is_cross_generation
    assert l_cross.is_cross_generation
    assert l_cross.bw_gbs < l_nv.bw_gbs
    assert l_cross.latency_ms > l_nv.latency_ms


def test_1f1b_uniform_bubble_fraction_exact() -> None:
    for P in (2, 4, 8):
        for M in (P, 2 * P, 3 * P):
            T_fwd, T_bwd = 8.0, 16.0
            T = T_fwd + T_bwd
            sim = simulate_1f1b_makespan([T_fwd] * P, [T_bwd] * P, [0.0] * (P - 1), M)
            assert sim == pytest.approx((M + P - 1) * T, abs=1e-12)
            bubble = 1.0 - (P * M * T) / (P * sim)
            assert bubble == pytest.approx((P - 1) / (M + P - 1), abs=1e-12)


def test_1f1b_activation_asymmetry_monotone() -> None:
    tier = GPU_TIERS["A100_40GB"]
    model = WORKLOADS["llama_32b_tp2"]
    P, M = 6, 16
    in_flights = []
    act_mems = []
    for s in range(P):
        inf_mb, _, act_gb, _, _, _ = evaluate_stage_memory(tier, model, 8, s, P, M, 2, "none")
        in_flights.append(inf_mb)
        act_mems.append(act_gb)
    assert in_flights == [6, 5, 4, 3, 2, 1]
    assert all(act_mems[i] > act_mems[i + 1] for i in range(P - 1))


def test_dp_vs_bruteforce_exact_parity_all_cases() -> None:
    parity = run_dp_bruteforce_parity_suite()
    assert len(parity) == 8
    for p in parity:
        assert p.exact_match, f"Parity mismatch on {p.case_name}: diff={p.abs_diff_ms}"
        assert p.abs_diff_ms < 1e-11


def test_primary_mixed_cluster_dominance_and_conservation() -> None:
    prim = run_primary_mixed_cluster_benchmark()
    u = prim["uniform"]
    h = prim["homogeneous_fallback"]
    g = prim["greedy_throughput"]
    d = prim["hetpipe_dp"]
    da = prim["hetpipe_dp_adaptive"]

    for r in prim.values():
        assert sum(r.layers_per_stage) == 80

    assert d.feasible and da.feasible
    assert da.sim_makespan_ms < d.sim_makespan_ms < g.sim_makespan_ms < h.sim_makespan_ms < u.sim_makespan_ms
    assert da.throughput_tokens_per_s > d.throughput_tokens_per_s > g.throughput_tokens_per_s > h.throughput_tokens_per_s > u.throughput_tokens_per_s


def test_tight_hbm_long_context_greedy_oom_vs_hetpipe_dp() -> None:
    tight = run_tight_hbm_oom_benchmark()
    assert not tight["uniform"].feasible
    assert not tight["greedy_throughput"].feasible
    assert tight["greedy_throughput"].max_mem_utilization > 1.40
    assert tight["hetpipe_dp"].feasible
    assert tight["hetpipe_dp"].sim_makespan_ms < tight["homogeneous_fallback"].sim_makespan_ms


def test_early_stage_small_hbm_graveyard() -> None:
    res = run_early_stage_small_hbm_graveyard()
    assert not res["ascending_uniform"].feasible
    assert res["ascending_uniform"].max_mem_utilization > 2.5
    assert not res["ascending_greedy"].feasible
    assert 0 in res["ascending_greedy"].oom_stages
    assert res["descending_greedy"].feasible
    assert res["hetpipe_dp_auto"].feasible
    assert res["hetpipe_dp_auto"].sim_makespan_ms < res["descending_greedy"].sim_makespan_ms


def test_interconnect_contiguous_alignment() -> None:
    ib = run_interconnect_alignment_benchmark()
    assert ib["contiguous_dp"].feasible and ib["interleaved_dp"].feasible
    assert ib["contiguous_dp"].sim_makespan_ms < ib["interleaved_dp"].sim_makespan_ms


def test_infeasible_returns_none_gracefully() -> None:
    # Impossible HBM budget: 1 A100_40GB with 80 Llama-70B layers (TP=1)
    tiers = make_cluster(["A100_40GB"])
    model = ModelConfig("huge", 80, 8192, 28672, 64, 128256, 4096, 2, tp_degree=1)
    fab = InterconnectConfig()
    res = hetpipe_dp_partition(tiers, model, fab, num_microbatches=4, tier_order_mode="fixed")
    assert res is None
    bf = bruteforce_optimal_partition(tiers, model, fab, num_microbatches=4)
    assert bf is None


def test_adaptive_microbatch_determinism() -> None:
    tiers = make_cluster(["B200", "H100", "A100_80GB"])
    model = WORKLOADS["mini_16l_parity"]
    fab = InterconnectConfig()
    r1 = hetpipe_dp_adaptive(tiers, model, fab, global_batch_size=16, candidate_microbatch_sizes=(1, 2, 4))
    r2 = hetpipe_dp_adaptive(tiers, model, fab, global_batch_size=16, candidate_microbatch_sizes=(1, 2, 4))
    assert r1 is not None and r2 is not None
    assert r1 == r2
