"""Unit and parity tests for `zero-copy-rdma-gpudirect-async`."""

import os
import sys

import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from ibgda_rdma_sim import (
    B200_CX8,
    H100_CX7,
    adapt_route_select,
    analytical_crossover_bytes,
    ceil_div,
    naive_qp_schedule,
    remote_rdma_peers,
    run_functional_alltoall_parity,
    schedule_nic_cache_aware_qps,
    simulate_disaggregated_pd,
    simulate_moe_alltoall,
)


def test_ceil_div_exactness():
    assert ceil_div(0, 8) == 0
    assert ceil_div(1, 8) == 1
    assert ceil_div(8, 8) == 1
    assert ceil_div(9, 8) == 2
    assert ceil_div(56, 8) == 7
    assert ceil_div(56, 16) == 4
    with pytest.raises(ValueError):
        ceil_div(10, 0)


@pytest.mark.parametrize("ep", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("nic", [H100_CX7, B200_CX8])
def test_qp_cache_capacity_invariant(ep, nic):
    peers = remote_rdma_peers(ep)
    sched = schedule_nic_cache_aware_qps(peers, nic.c_qp_sram, safety_alpha=0.85)
    assert sched.qps_per_peer >= 1
    assert sched.total_active_qps <= nic.c_qp_sram
    assert sched.sram_spill_qps == 0
    assert sched.sram_hit_rate == 1.0


def test_naive_qp_overflow_triggers_spill():
    sched = naive_qp_schedule(n_peers=56, q_per_peer=128, c_qp_sram=H100_CX7.c_qp_sram)
    assert sched.total_active_qps == 7168
    assert sched.sram_spill_qps == 7168 - 2048
    assert sched.sram_hit_rate == pytest.approx(2048 / 7168, rel=1e-9)


def test_functional_alltoall_bit_exact_parity():
    res = run_functional_alltoall_parity(ep=16, batch_size=8, top_k=4, hidden_dim=32, seed=7)
    assert res["token_mismatches"] == 0.0
    assert res["max_abs_err"] < 1e-13
    assert res["sram_spill_qps"] == 0.0
    assert res["doorbell_reduction_vs_per_warp"] == 8.0
    assert res["doorbell_reduction_vs_per_thread"] == 256.0
    assert res["cqe_reduction"] == 16.0


@pytest.mark.parametrize("ep", [8, 16, 32, 64])
def test_coalesced_ibgda_beats_cpu_proxy_and_all_dead_ends(ep):
    coal = simulate_moe_alltoall("coalesced_ibgda_qp", H100_CX7, ep=ep, batch_size=8, seed=42)
    proxy = simulate_moe_alltoall("cpu_proxy_rdma", H100_CX7, ep=ep, batch_size=8, seed=42)
    per_thr = simulate_moe_alltoall("naive_ibgda_per_thread", H100_CX7, ep=ep, batch_size=8, seed=42)
    per_wrp = simulate_moe_alltoall("naive_ibgda_per_warp", H100_CX7, ep=ep, batch_size=8, seed=42)
    qp_ovf = simulate_moe_alltoall("ibgda_qp_overflow", H100_CX7, ep=ep, batch_size=8, seed=42)
    no_cq = simulate_moe_alltoall("ibgda_no_cq_coalesce", H100_CX7, ep=ep, batch_size=8, seed=42)

    assert coal.p99_us < proxy.p99_us / 6.0
    assert coal.p99_us < per_thr.p99_us / 10.0
    assert coal.p99_us < per_wrp.p99_us / 2.0
    assert coal.p99_us < qp_ovf.p99_us / 2.0
    assert coal.p99_us < no_cq.p99_us / 2.0


def test_adapt_route_crossover_switches_cleanly():
    s_star = analytical_crossover_bytes(H100_CX7, ep=64, n_wqes=64)
    assert s_star > 0.0
    assert adapt_route_select(H100_CX7, ep=64, payload_bytes_total=int(s_star * 0.2), n_wqes=64) == "coalesced_ibgda_qp"
    assert adapt_route_select(H100_CX7, ep=64, payload_bytes_total=int(s_star * 2.5), n_wqes=64) == "cpu_proxy_rdma"


def test_disaggregated_pd_layerwise_vs_bulk_regime_inversion():
    # Small-layer MLA-FP8 on B200: layerwise IBGDA beats layerwise proxy
    lw_i = simulate_disaggregated_pd(B200_CX8, 256, "DeepSeek-V3-MLA-FP8", "layerwise_ibgda", seed=42)
    lw_p = simulate_disaggregated_pd(B200_CX8, 256, "DeepSeek-V3-MLA-FP8", "layerwise_proxy", seed=42)
    assert lw_i.kv_transfer_p99_ms < lw_p.kv_transfer_p99_ms / 4.0
    assert lw_i.ttft_p99_ms < lw_p.ttft_p99_ms

    # Large bulk GQA-70B on H100: bulk proxy beats bulk IBGDA, and AdaptRoute picks proxy
    bk_i = simulate_disaggregated_pd(H100_CX7, 8192, "Llama-3.1-70B-GQA-BF16", "bulk_ibgda", seed=42)
    bk_p = simulate_disaggregated_pd(H100_CX7, 8192, "Llama-3.1-70B-GQA-BF16", "bulk_proxy", seed=42)
    ad_b = simulate_disaggregated_pd(H100_CX7, 8192, "Llama-3.1-70B-GQA-BF16", "adapt_route_bulk", seed=42)
    assert bk_p.ttft_p99_ms < bk_i.ttft_p99_ms
    assert ad_b.route_selected == "cpu_proxy_rdma"
    assert ad_b.ttft_p99_ms == pytest.approx(bk_p.ttft_p99_ms, rel=1e-12)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        simulate_moe_alltoall("invalid_pathway", H100_CX7, ep=8, batch_size=4)
    with pytest.raises(ValueError):
        simulate_disaggregated_pd(H100_CX7, 256, "UnknownModel", "layerwise_ibgda")
    with pytest.raises(ValueError):
        simulate_disaggregated_pd(H100_CX7, 256, "DeepSeek-V3-MLA-FP8", "invalid_mode")
