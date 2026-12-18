"""Unit, exactness-parity, DP-optimality, and dead-end falsification tests for blackwell-tmem-megakernel."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from hw_specs import B200_SXM, H100_SXM5, compute_spill_slowdown_factor  # noqa: E402
from partition_dp import (  # noqa: E402
    brute_force_partition_oracle,
    build_llm_decode_dag,
    compute_crossover_curves,
    spillfree_partition_dp,
)
from tmem_megafuse import (  # noqa: E402
    DecodeWorkload,
    allocate_4role_setmaxnreg,
    allocate_tmem_double_buffer,
    compute_adagrid_persistent_dispatch,
    quantize_dequant_kivi_pages,
    reference_ragged_kivi_quest_attention,
    reference_topp_xgrammar,
    select_quest_pages,
    simulate_persistent_megakernel,
    tmem_megafuse_tiled_kivi_quest_attention,
    tmem_sliced_topp_xgrammar,
)


def test_hardware_tmem_256kb_exact() -> None:
    assert B200_SXM.tmem_total_bytes == 262144
    assert B200_SXM.tmem_lanes == 128
    assert B200_SXM.tmem_cols == 512
    assert H100_SXM5.tmem_total_bytes == 0
    assert not H100_SXM5.has_tmem
    assert B200_SXM.has_tmem


def test_tmem_double_buffer_and_dead_end_d2_occupancy() -> None:
    # Optimal TMEM-MegaFuse: 2 banks x 128 cols = 256 cols/CTA -> 2 CTAs/SM = 512 cols (100%)
    opt = allocate_tmem_double_buffer(B200_SXM, tile_n_cols=128, num_banks=2)
    assert opt.feasible
    assert opt.c_cta_total == 256
    assert opt.max_ctas_per_sm == 2
    assert not opt.occupancy_halved
    assert opt.tmem_bytes_per_cta == 131072

    # Dead End D2a: 384 cols/CTA > 256 halves occupancy (2 -> 1)
    d2a = allocate_tmem_double_buffer(B200_SXM, tile_n_cols=192, num_banks=2, target_ctas_per_sm=2)
    assert d2a.feasible
    assert d2a.max_ctas_per_sm == 1
    assert d2a.occupancy_halved

    # Dead End D2b: 3 banks x 256 cols = 768 > 512 fails allocation
    d2b = allocate_tmem_double_buffer(B200_SXM, tile_n_cols=256, num_banks=3)
    assert not d2b.feasible
    assert d2b.overflow_cols == 256


def test_4role_setmaxnreg_conservation_and_dead_end_d3() -> None:
    plan = allocate_4role_setmaxnreg(B200_SXM, use_tmem_offload=True, unpartitioned_epilogue=False)
    assert plan.total_threads == 512
    assert plan.total_regs_used == 60416
    assert plan.regs_headroom == 5120
    assert plan.total_spilled_regs_per_thread == 0
    assert plan.spill_slowdown == 1.0

    # Dead End D1: no TMEM offload causes heavy spills
    d1 = allocate_4role_setmaxnreg(H100_SXM5, use_tmem_offload=False)
    assert d1.total_spilled_regs_per_thread > 100
    assert 3.4 <= d1.spill_slowdown <= 6.1

    # Dead End D3: unpartitioned epilogue with XGrammar collides in RF
    d3 = allocate_4role_setmaxnreg(B200_SXM, use_tmem_offload=True, unpartitioned_epilogue=True, w_epilogue_slice=128)
    assert d3.total_spilled_regs_per_thread >= 80
    assert d3.spill_slowdown > 2.5


def test_adagrid_recovers_dead_end_d4_tiny_grid() -> None:
    static_plan = compute_adagrid_persistent_dispatch(B200_SXM, batch_size=1, num_kv_heads=8, enable_adagrid=False)
    adagrid_plan = compute_adagrid_persistent_dispatch(B200_SXM, batch_size=1, num_kv_heads=8, enable_adagrid=True)
    assert static_plan.active_sms == 8
    assert static_plan.sm_utilization < 0.06
    assert adagrid_plan.split_factor == 16
    assert adagrid_plan.active_sms == 128
    assert adagrid_plan.sm_utilization > 0.85


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("seq_len", [512, 1536, 4096])
def test_exact_ragged_kivi_quest_attention_parity(bits: int, seq_len: int) -> None:
    rng = np.random.default_rng(1000 + bits * 100 + seq_len)
    D = 128
    K = rng.standard_normal((seq_len, D)) * 0.5
    V = rng.standard_normal((seq_len, D)) * 0.5
    q = rng.standard_normal(D)
    needle = (seq_len // 4) & ~31
    K[needle] = q * 3.5
    V[needle] = np.ones(D) * 4.0

    K_deq, V_deq, k_min, k_max = quantize_dequant_kivi_pages(K, V, bits=bits, page_size=32)
    sel = select_quest_pages(q, k_min, k_max, top_k_pages=max(4, seq_len // 256))
    assert (needle // 32) in sel

    ref = reference_ragged_kivi_quest_attention(q, K_deq, V_deq, sel, page_size=32)
    fused = tmem_megafuse_tiled_kivi_quest_attention(q, K_deq, V_deq, sel, page_size=32, tmem_tile_pages=2)
    assert float(np.max(np.abs(ref - fused))) < 1e-12


@pytest.mark.parametrize("top_p", [0.4, 0.9, 0.99])
def test_exact_tmem_sliced_topp_xgrammar_parity(top_p: float) -> None:
    rng = np.random.default_rng(42 + int(top_p * 100))
    V = 8192
    logits = rng.standard_normal(V) * 2.0
    logits[:8] += 6.0
    mask = np.zeros(V, dtype=bool)
    mask[0:128] = rng.random(128) < 0.6
    mask[2048:2176] = True
    mask[3] = True

    ref = reference_topp_xgrammar(logits, mask, top_p=top_p)
    fused, skipped, active = tmem_sliced_topp_xgrammar(logits, mask, top_p=top_p, subtile_size=128, tmem_slice_cols=32)
    tvd = 0.5 * float(np.sum(np.abs(ref - fused)))
    assert tvd < 1e-14
    assert int(np.sum(fused[~mask] > 0.0)) == 0
    assert skipped == (V // 128) - 2
    assert active > 0


def test_spillfree_partition_dp_matches_bruteforce_exactly() -> None:
    ops = build_llm_decode_dag(batch_size=1, seq_len=32768, kv_bits=2)
    dp_h100 = spillfree_partition_dp(ops, H100_SXM5, use_tmem=False, allow_spills=False)
    bf_h100, bf_h100_k, checked = brute_force_partition_oracle(ops, H100_SXM5, use_tmem=False, allow_spills=False)
    assert checked == 2048
    assert dp_h100.total_latency_us == pytest.approx(bf_h100, abs=1e-9)
    assert dp_h100.num_kernels == bf_h100_k
    assert dp_h100.all_zero_spill and dp_h100.max_regs <= 160

    dp_b200 = spillfree_partition_dp(ops, B200_SXM, use_tmem=True, allow_spills=False)
    bf_b200, bf_b200_k, _ = brute_force_partition_oracle(ops, B200_SXM, use_tmem=True, allow_spills=False)
    assert dp_b200.total_latency_us == pytest.approx(bf_b200, abs=1e-9)
    assert dp_b200.num_kernels == 1 == bf_b200_k
    assert dp_b200.all_zero_spill and dp_b200.max_regs <= 144 and dp_b200.max_tmem_cols == 256

    # Adversarial >256-col per-op workload forces DP to split cleanly into spill-free multi-way
    ops_adv = build_llm_decode_dag(batch_size=1, seq_len=32768, kv_bits=2, adversarial_tmem_cols=320)
    dp_adv = spillfree_partition_dp(ops_adv, B200_SXM, use_tmem=True, allow_spills=False)
    bf_adv, _, _ = brute_force_partition_oracle(ops_adv, B200_SXM, use_tmem=True, allow_spills=False)
    assert dp_adv.total_latency_us == pytest.approx(bf_adv, abs=1e-9)
    assert dp_adv.num_kernels >= 2
    assert dp_adv.all_zero_spill


def test_simulator_headline_and_all_4_dead_ends() -> None:
    wl = DecodeWorkload(batch_size=1, seq_len=32768, kv_bits=2)
    h100_4way = simulate_persistent_megakernel(H100_SXM5, wl, mode="hopper_4way_submpk")
    b200_mega = simulate_persistent_megakernel(B200_SXM, wl, mode="tmem_megafuse")
    b200_2way = simulate_persistent_megakernel(B200_SXM, wl, mode="b200_2way_submpk")
    d1_h100 = simulate_persistent_megakernel(H100_SXM5, wl, mode="deadend_d1_monolithic_no_tmem")
    d2_occ = simulate_persistent_megakernel(B200_SXM, wl, mode="deadend_d2_tmem_overalloc", tmem_tile_cols=192, tmem_num_banks=2)
    d2_ovf = simulate_persistent_megakernel(B200_SXM, wl, mode="deadend_d2_tmem_overalloc", tmem_tile_cols=256, tmem_num_banks=3)
    d3 = simulate_persistent_megakernel(B200_SXM, wl, mode="deadend_d3_unpartitioned_epilogue")
    d4 = simulate_persistent_megakernel(B200_SXM, wl, mode="deadend_d4_static_tiny_grid")

    assert b200_mega.spilled_regs_per_thread == 0
    assert b200_mega.total_latency_us < b200_2way.total_latency_us < h100_4way.total_latency_us < d1_h100.total_latency_us
    assert d2_occ.total_latency_us > 2.0 * b200_mega.total_latency_us
    assert d2_ovf.total_latency_us > 5.0 * b200_mega.total_latency_us
    assert d3.total_latency_us > 2.5 * b200_mega.total_latency_us
    assert d4.total_latency_us > 5.0 * b200_mega.total_latency_us

    curves = compute_crossover_curves(batch_sizes=(1, 16), seq_lens=(4096, 32768))
    assert len(curves) == 4
    assert all(r["b200_vs_h100_dp_speedup"] > 2.4 for r in curves)
    assert compute_spill_slowdown_factor(144, 144, B200_SXM) == 1.0
