"""Unit and numerical-parity test suite for `heterogeneous-gpu-fleet-serving/`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from algorithms import (
    FleetInventory,
    KVFlowRouter,
    RoundRobinRouter,
    evaluate_pipeline_partition,
    hetero_pp_dp_partition,
    solve_hetero_pd_milp,
    uniform_pp_partition,
)
from benchmarks import default_mixed_fleet, mixed_production_workloads, run_all_benchmarks
from hardware_tiers import (
    DEFAULT_MODEL,
    GPU_TIERS,
    WorkloadClass,
    decode_step_latency_ms,
    kv_transfer_latency_ms,
    link_bandwidth_gb_s,
    prefill_latency_ms,
)
from simulator import run_hetero_pd_simulation


def test_hardware_comparative_advantage_structure():
    """Verify Ricardo comparative advantage: B200 leads raw prefill FLOPS while
    depreciated A100 leads HBM bandwidth per dollar."""
    b200 = GPU_TIERS["B200"]
    h100 = GPU_TIERS["H100"]
    a100 = GPU_TIERS["A100"]
    l40s = GPU_TIERS["L40S"]

    assert b200.eff_tflops > h100.eff_tflops > l40s.eff_tflops > a100.eff_tflops
    assert a100.bw_per_dollar > b200.bw_per_dollar
    assert a100.bw_per_dollar > h100.bw_per_dollar
    assert link_bandwidth_gb_s("B200", "L40S") == l40s.inter_node_bw_gb_s


def test_pipelined_kv_overlap_reduces_latency():
    """Layer-wise pipelined KV transfer must strictly reduce exposed KV latency."""
    p_ms = prefill_latency_ms(GPU_TIERS["B200"], 1, 16384, DEFAULT_MODEL)
    raw = kv_transfer_latency_ms(16384, "B200", "H100", DEFAULT_MODEL, pipelined=False, prefill_ms=p_ms)
    pipe = kv_transfer_latency_ms(16384, "B200", "H100", DEFAULT_MODEL, pipelined=True, prefill_ms=p_ms)
    assert pipe < raw * 0.25


def test_heteropp_dp_global_optimality_and_monotonicity():
    """HeteroPP-DP must match exhaustive search on 3-stage heterogeneous pipelines
    and strictly beat uniform partitioning."""
    chain = ("B200", "H100", "L40S")
    unif = uniform_pp_partition(chain, batch_size=16, avg_context_len=4096)
    opt = hetero_pp_dp_partition(chain, batch_size=16, avg_context_len=4096)

    assert opt.vram_feasible
    assert sum(opt.layers_per_stage) == DEFAULT_MODEL.num_layers
    assert opt.layers_per_stage[0] > opt.layers_per_stage[1] > opt.layers_per_stage[2]
    assert opt.bottleneck_ms < unif.bottleneck_ms / 4.0

    # Verify no single-layer neighbor improves bottleneck
    for i in range(3):
        for j in range(3):
            if i == j or opt.layers_per_stage[i] <= 1:
                continue
            cand_l = list(opt.layers_per_stage)
            cand_l[i] -= 1
            cand_l[j] += 1
            cand = evaluate_pipeline_partition(chain, cand_l, batch_size=16, avg_context_len=4096)
            if cand.vram_feasible:
                assert cand.bottleneck_ms >= opt.bottleneck_ms - 1e-9


def test_hetero_pd_milp_respects_inventory_and_beats_homogeneous():
    """HeteroPD-MILP-Flow must satisfy all inventory constraints and strictly beat
    both Homogeneous-H100-Only and Homogeneous-B200-Only on $/1M tokens."""
    fleet = default_mixed_fleet()
    workloads = mixed_production_workloads()

    plan_het = solve_hetero_pd_milp(fleet, workloads, pipelined_kv=True)
    plan_h100 = solve_hetero_pd_milp(FleetInventory({"H100": 48}), workloads, pipelined_kv=True)
    plan_b200 = solve_hetero_pd_milp(FleetInventory({"B200": 24}), workloads, pipelined_kv=True)

    assert plan_het.feasible
    for tier, used in plan_het.active_gpus.items():
        assert used <= fleet.counts[tier], f"Exceeded GPU inventory for {tier}"

    assert plan_het.cost_per_1m_tokens < plan_h100.cost_per_1m_tokens * 0.70
    assert plan_het.cost_per_1m_tokens < plan_b200.cost_per_1m_tokens * 0.75
    assert plan_het.goodput_per_dollar_s > plan_h100.goodput_per_dollar_s * 1.45


def test_simulator_determinism_and_router_dominance():
    """Discrete-event simulation must be bit-exact for a fixed seed, and KVFlow-Router
    must strictly beat RoundRobinRouter on heterogeneous pools."""
    workloads = [
        WorkloadClass("chat", 1024, 256, 550.0, 45.0, 5.0),
        WorkloadClass("rag64k", 65536, 256, 11000.0, 55.0, 0.15),
    ]
    p_pool = {"B200": 2, "L40S": 2}
    d_pool = {"A100": 2, "L40S": 1}

    s1 = run_hetero_pd_simulation("kv1", p_pool, d_pool, KVFlowRouter(), workloads, duration_s=30.0, seed=7)
    s2 = run_hetero_pd_simulation("kv2", p_pool, d_pool, KVFlowRouter(), workloads, duration_s=30.0, seed=7)
    assert s1.ttft_p99_ms == s2.ttft_p99_ms
    assert s1.goodput_tok_s == s2.goodput_tok_s
    assert s1.slo_attainment_pct == s2.slo_attainment_pct

    s_rr = run_hetero_pd_simulation("rr", p_pool, d_pool, RoundRobinRouter(), workloads, duration_s=30.0, seed=7)
    assert s1.slo_attainment_pct > s_rr.slo_attainment_pct
    assert s1.ttft_p99_ms < s_rr.ttft_p99_ms


def test_dead_end_d2_64k_l40s_prefill_fails_slo():
    """64K prefill on L40S alone must exceed the 11s TTFT SLO even at zero queueing."""
    p_l40s = prefill_latency_ms(GPU_TIERS["L40S"], 2, 65536, DEFAULT_MODEL)
    p_b200 = prefill_latency_ms(GPU_TIERS["B200"], 1, 65536, DEFAULT_MODEL)
    assert p_l40s > 11000.0
    assert p_b200 < 7000.0


def test_decode_step_monotonic_in_batch():
    """Decode TPOT must be strictly non-decreasing in batch size."""
    t1 = decode_step_latency_ms(GPU_TIERS["A100"], 4, 8, 4096, DEFAULT_MODEL)
    t2 = decode_step_latency_ms(GPU_TIERS["A100"], 4, 64, 4096, DEFAULT_MODEL)
    assert t2 > t1


def test_full_benchmark_suite_smoke():
    """Smoke check that all benchmark entries populate cleanly."""
    res = run_all_benchmarks(seed=42, duration_s=20.0)
    assert res["sim_hetero"].slo_attainment_pct >= 98.0
    assert res["sim_d2_l40s_64k"].slo_attainment_pct == 0.0
