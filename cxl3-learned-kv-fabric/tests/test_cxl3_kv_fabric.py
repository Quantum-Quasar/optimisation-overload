"""Unit, parity, analytical-bound, conservation, and falsification tests for cxl3-learned-kv-fabric."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from algorithms import OnlineHazardSurvivalPredictor, get_standard_policies
from hardware_fabric import (
    cxl_bi_traffic_bytes,
    hazard_breakeven_threshold,
    make_cxl3_64g_profile,
    make_cxl3_128g_profile,
    mg1_queueing_delay_us,
)
from simulator import run_fabric_simulation
from workloads import (
    generate_adversarial_unpredictable_trace,
    generate_agentic_1m_trace,
    generate_multinode_rag_1m_trace,
)


def test_hazard_breakeven_exactness() -> None:
    p_star = hazard_breakeven_threshold(c_stall_us=300.0, c_false_us=100.0)
    assert abs(p_star - 0.25) < 1e-12
    # At exact break-even, p* * C_stall == (1 - p*) * C_false
    assert abs(p_star * 300.0 - (1.0 - p_star) * 100.0) < 1e-12


def test_cxl_64b_cacheline_wall_vs_coalesced_pages() -> None:
    f64 = make_cxl3_64g_profile()
    f128 = make_cxl3_128g_profile()
    bw_64b_64 = f64.effective_cxl_bw_gbps(64)
    bw_32k_64 = f64.effective_cxl_bw_gbps(32_768)
    assert bw_64b_64 < 12.0
    assert bw_32k_64 > 63.5
    assert f64.cxl_bw_gbps / bw_64b_64 > 6.0

    bw_64b_128 = f128.effective_cxl_bw_gbps(64)
    assert f128.cxl_bw_gbps / bw_64b_128 > 10.0


def test_cxl_bi_traffic_zero_for_immutable_and_monotonic_for_mutable() -> None:
    assert cxl_bi_traffic_bytes(0, 8, 64) == 0
    assert cxl_bi_traffic_bytes(0, 16, 64) == 0
    assert cxl_bi_traffic_bytes(1000, 1, 64) == 0
    assert cxl_bi_traffic_bytes(1000, 2, 64) < cxl_bi_traffic_bytes(1000, 8, 64)
    assert cxl_bi_traffic_bytes(1000, 8, 64) < cxl_bi_traffic_bytes(1000, 16, 64)


def test_mg1_queueing_monotonicity_and_saturation_blowup() -> None:
    w_low = mg1_queueing_delay_us(0.50, 1.0)
    w_cap = mg1_queueing_delay_us(0.72, 1.0)
    w_sat = mg1_queueing_delay_us(0.98, 1.0)
    assert w_low < w_cap < w_sat
    assert w_sat / w_cap > 15.0


def test_online_hazard_predictor_is_causal_and_adapts_to_bursts() -> None:
    pred = OnlineHazardSurvivalPredictor(horizon_steps=2)
    assert pred.predict_reuse_prob(99, 0) == 0.0
    pred.observe_turn(0, 1, ("c0", "c1"))
    p_after_1 = pred.predict_reuse_prob(1, 0)
    pred.observe_turn(1, 1, ("c0", "c1"))
    pred.observe_turn(2, 1, ("c0", "c1"))
    p_in_burst = pred.predict_reuse_prob(1, 2)
    p_after_long_idle = pred.predict_reuse_prob(1, 25)
    assert p_in_burst > p_after_1
    assert p_after_long_idle < 0.1


def test_composed_stack_beats_baselines_and_conserves_capacity() -> None:
    fabric = make_cxl3_64g_profile(num_nodes=8)
    policies = get_standard_policies()
    trace = generate_agentic_1m_trace(num_turns=80, num_nodes=8, seed=42)

    m_lru = run_fabric_simulation(trace, fabric, policies["LRU"], "agentic_test")
    m_lcn = run_fabric_simulation(trace, fabric, policies["Lookahead-CN-Belady"], "agentic_test")
    m_full = run_fabric_simulation(trace, fabric, policies["HazardPrefetch-CXL+CoherentPool-KV"], "agentic_test")

    for m in (m_lru, m_lcn, m_full):
        assert m.capacity_conserved is True
        assert m.disjoint_tiers_verified is True
        assert m.exact_lossless_kv_errors == 0

    assert m_full.mean_ttft_ms < m_lru.mean_ttft_ms * 0.50
    assert m_full.mean_ttft_ms < m_lcn.mean_ttft_ms * 0.50
    assert m_full.p99_fabric_stall_ms < 1.0
    assert m_full.sub_ms_fabric_stall_attainment == 1.0
    assert m_full.cxl_bi_traffic_gb == 0.0
    assert m_full.cxl_zero_copy_savings_gb > 100.0


def test_all_four_dead_ends_falsified_on_rag_1m() -> None:
    fabric = make_cxl3_64g_profile(num_nodes=8)
    policies = get_standard_policies()
    trace = generate_multinode_rag_1m_trace(num_turns=80, num_nodes=8, seed=101)

    m_full = run_fabric_simulation(trace, fabric, policies["HazardPrefetch-CXL+CoherentPool-KV"], "rag_test")
    m_unbud = run_fabric_simulation(trace, fabric, policies["DeadEnd-Unbudgeted-Prefetch"], "rag_test")
    m_64b = run_fabric_simulation(trace, fabric, policies["DeadEnd-64B-Cacheline-CXL"], "rag_test")
    m_mut = run_fabric_simulation(trace, fabric, policies["DeadEnd-Mutable-InPlace-CXL"], "rag_test")
    m_flat = run_fabric_simulation(trace, fabric, policies["DeadEnd-Flat-Ignore-C2C-Asymmetry"], "rag_test")

    assert m_full.p99_fabric_stall_ms < 1.0
    # Dead End 1: Unbudgeted prefetch blows up p99 stall > 10x and collapses sub-ms attainment to 0%
    assert m_unbud.p99_fabric_stall_ms > 10.0 * m_full.p99_fabric_stall_ms
    assert m_unbud.sub_ms_fabric_stall_attainment == 0.0
    # Dead End 2: 64B cacheline random reads blow up p99 stall > 50x
    assert m_64b.p99_fabric_stall_ms > 50.0 * m_full.p99_fabric_stall_ms
    # Dead End 3: Mutable in-place CXL writes generate BI storm traffic > 20 GB and break sub-ms SLO
    assert m_mut.cxl_bi_traffic_gb > 20.0
    assert m_mut.sub_ms_fabric_stall_attainment == 0.0
    # Dead End 4: Flat remote tier drops C2C hit rate and breaks sub-ms stall
    assert m_flat.c2c_hit_rate < m_full.c2c_hit_rate
    assert m_flat.p99_fabric_stall_ms > 3.0 * m_full.p99_fabric_stall_ms


def test_adversarial_unpredictable_trace_stays_sub_ms_with_budget() -> None:
    fabric = make_cxl3_64g_profile(num_nodes=8)
    policies = get_standard_policies()
    trace = generate_adversarial_unpredictable_trace(num_turns=60, num_nodes=8, seed=202)

    m_full = run_fabric_simulation(trace, fabric, policies["HazardPrefetch-CXL+CoherentPool-KV"], "adv_test")
    m_unbud = run_fabric_simulation(trace, fabric, policies["DeadEnd-Unbudgeted-Prefetch"], "adv_test")

    assert m_full.p99_fabric_stall_ms < 1.0
    assert m_full.p99_cxl_rho <= 0.72 + 1e-9
    assert m_unbud.p99_fabric_stall_ms > 10.0
