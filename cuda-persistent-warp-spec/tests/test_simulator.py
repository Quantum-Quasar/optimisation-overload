"""Unit, parity, and adversarial falsification tests for cuda-persistent-warp-spec."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from adastage_pingpong import (
    compute_adagrid_split_k,
    compute_optimal_l2_swizzle_width,
    compute_optimal_stages,
    compute_register_split,
    generate_tile_schedule,
    simulate_l2_rasterization,
)
from hw_specs import B200_SXM, H100_SXM5
from pipeline_sim import _trace_ring_buffer_k_loop, simulate_flash_attention, simulate_gemm


def test_hardware_specs_exact_constants():
    assert H100_SXM5.num_sms == 132
    assert H100_SXM5.smem_bytes_per_sm == 228 * 1024
    assert H100_SXM5.tmem_bytes_per_sm == 0
    assert H100_SXM5.regs_per_sm == 65536
    assert H100_SXM5.l2_cache_bytes == 50 * 1024 * 1024

    assert B200_SXM.num_sms == 148
    assert B200_SXM.smem_bytes_per_sm == 228 * 1024
    assert B200_SXM.tmem_bytes_per_sm == 256 * 1024
    assert B200_SXM.supports_tmem is True


def test_tile_schedule_exact_bijection():
    """Every rasterization mode visits every (mi, ni) tile exactly once."""
    for m_t, n_t in [(16, 16), (17, 13), (32, 8), (7, 25)]:
        expected = {(mi, ni) for mi in range(m_t) for ni in range(n_t)}
        for mode in ("row_major", "col_major", "hilbert", "l2_wave_swizzle"):
            sched = generate_tile_schedule(m_t, n_t, mode=mode, swizzle_w=6)
            assert len(sched) == m_t * n_t
            assert set(sched) == expected


def test_adastage_closed_form_and_ring_buffer_parity():
    """Verify S* = ceil(T_tma / T_wgmma) + 1 eliminates steady-state stalls, and S > S* gives 0 gain."""
    t_tma = 420.0
    t_wgmma = 150.0
    plan = compute_optimal_stages(
        t_tma_cycles=t_tma,
        t_wgmma_cycles=t_wgmma,
        smem_cap_bytes=H100_SXM5.smem_bytes_per_sm,
        smem_fixed_bytes=16 * 1024,
        smem_per_stage_bytes=32 * 1024,
    )
    assert plan.s_unconstrained == math.ceil(420.0 / 150.0) + 1 == 4
    assert plan.s_star == 4
    assert plan.is_smem_capped is False

    # Compare discrete-event K-loop trace at S=2, S=3, S=4 (S*), S=5 (S*+1)
    cyc_2, stall_2 = _trace_ring_buffer_k_loop(64, 2, t_tma, 18.0, t_wgmma, 12.0, True)
    cyc_3, stall_3 = _trace_ring_buffer_k_loop(64, 3, t_tma, 18.0, t_wgmma, 12.0, True)
    cyc_4, stall_4 = _trace_ring_buffer_k_loop(64, 4, t_tma, 18.0, t_wgmma, 12.0, True)
    cyc_5, stall_5 = _trace_ring_buffer_k_loop(64, 5, t_tma, 18.0, t_wgmma, 12.0, True)

    assert cyc_4 < cyc_3 < cyc_2
    assert stall_4 < stall_3 < stall_2
    # Zero steady-state gain past S*!
    assert abs(cyc_5 - cyc_4) < 1e-9
    assert abs(stall_5 - stall_4) < 1e-9


def test_dead_end_1_smem_stage_overallocation():
    """S > S* yields 0.0% TFLOPS gain; S > S_max triggers SMEM overflow cliff."""
    r_s3 = simulate_gemm(H100_SXM5, 8192, 8192, 8192, "fp16", "adastage_l2swizzle", stages_override=3)
    r_s4 = simulate_gemm(H100_SXM5, 8192, 8192, 8192, "fp16", "adastage_l2swizzle", stages_override=4)
    r_s5 = simulate_gemm(H100_SXM5, 8192, 8192, 8192, "fp16", "adastage_l2swizzle", stages_override=5)

    assert r_s3.s_star == 3
    assert r_s3.s_max_smem == 4
    assert r_s3.smem_overflow is False
    assert r_s4.smem_overflow is False
    assert abs(r_s4.achieved_tflops - r_s3.achieved_tflops) < 1e-9  # 0.0% gain past S*
    assert r_s5.smem_overflow is True
    assert r_s5.achieved_tflops < r_s3.achieved_tflops * 0.65  # Severe SMEM overflow cliff


def test_dead_end_2_setmaxnreg_vs_uniform_registers():
    """Hopper uniform regs waste 16,384 prod regs & spill 56 cons regs; setmaxnreg eliminates spills."""
    uni = compute_register_split(H100_SXM5, use_setmaxnreg=False)
    asym = compute_register_split(H100_SXM5, use_setmaxnreg=True)

    assert uni.r_prod == 168 and uni.r_cons == 168
    assert uni.wasted_prod_regs_total == 16384
    assert uni.spill_regs_per_cons_thread == 56

    assert asym.r_prod == 40 and asym.r_cons == 232
    assert asym.total_regs_used == 128 * 40 + 256 * 232 == 64512 <= 65536
    assert asym.spill_regs_per_cons_thread == 0

    # Blackwell TMEM eliminates RF spill even with uniform allocation
    b200_uni = compute_register_split(B200_SXM, use_setmaxnreg=False)
    assert b200_uni.uses_tmem_accum is True
    assert b200_uni.spill_regs_per_cons_thread == 0

    # End-to-end GEMM speedup from eliminating uniform spills on H100
    g_uni = simulate_gemm(H100_SXM5, 8192, 8192, 8192, "fp16", "adastage_l2swizzle", use_setmaxnreg_override=False)
    g_asym = simulate_gemm(H100_SXM5, 8192, 8192, 8192, "fp16", "adastage_l2swizzle", use_setmaxnreg_override=True)
    assert g_asym.achieved_tflops > g_uni.achieved_tflops * 1.30


def test_dead_end_3_tiny_grid_persistent_and_adagrid():
    """When T_tiles < N_SM, static persistent leaves SMs idle; AdaGrid Split-K recovers 100% SM util."""
    r_static = simulate_gemm(H100_SXM5, 512, 1024, 8192, "fp16", "warp_spec_fixed")
    r_ada = simulate_gemm(H100_SXM5, 512, 1024, 8192, "fp16", "adastage_l2swizzle")

    assert r_static.active_sm_util == pytest.approx(16 / 132, rel=1e-6)
    assert r_ada.split_k >= 8
    assert r_ada.active_sm_util == pytest.approx(1.0, rel=1e-6)
    assert r_ada.achieved_tflops > r_static.achieved_tflops * 2.5


def test_dead_end_4_l2_swizzle_beats_row_major_and_hilbert():
    """L2-WaveSwizzle W* cuts DRAM traffic >=1.9x-2.7x vs row-major and beats Hilbert."""
    for m, n, k, min_blowup in [(8192, 8192, 8192, 1.85), (12288, 12288, 8192, 2.50)]:
        r_row = simulate_l2_rasterization(
            m, n, k, 128, 256, 64, 2, H100_SXM5.l2_cache_bytes, H100_SXM5.num_sms, "row_major"
        )
        r_hilb = simulate_l2_rasterization(
            m, n, k, 128, 256, 64, 2, H100_SXM5.l2_cache_bytes, H100_SXM5.num_sms, "hilbert"
        )
        w_star = compute_optimal_l2_swizzle_width(
            m, n, k, 128, 256, 64, 2, H100_SXM5.l2_cache_bytes, H100_SXM5.num_sms
        )
        r_swiz = simulate_l2_rasterization(
            m, n, k, 128, 256, 64, 2, H100_SXM5.l2_cache_bytes, H100_SXM5.num_sms, "l2_wave_swizzle", w_star
        )
        assert r_row.actual_dram_bytes / r_swiz.actual_dram_bytes >= min_blowup
        assert r_swiz.actual_dram_bytes < r_hilb.actual_dram_bytes
        assert r_swiz.l2_hit_rate > r_row.l2_hit_rate


def test_flash_attention3_pingpong_dominance_h100_and_b200():
    """AdaStage-PingPong strictly beats FA2 and lockstep FA3 across forward/backward & H100/B200."""
    for arch in (H100_SXM5, B200_SXM):
        for dtype in ("fp16", "fp8"):
            for direction in ("forward", "backward"):
                r_fa2 = simulate_flash_attention(arch, 4, 32, 8192, 128, True, direction, dtype, "fa2_non_persistent")
                r_lock = simulate_flash_attention(arch, 4, 32, 8192, 128, True, direction, dtype, "fa3_ws_lockstep")
                r_pp = simulate_flash_attention(arch, 4, 32, 8192, 128, True, direction, dtype, "fa3_adastage_pingpong")
                assert r_pp.achieved_tflops > r_lock.achieved_tflops > r_fa2.achieved_tflops
                assert r_pp.sfu_overlap_fraction > 0.45
                assert r_pp.spill_regs == 0


def test_determinism_exact_repeatability():
    """Two independent runs produce bitwise-identical results."""
    a1 = simulate_gemm(H100_SXM5, 8192, 8192, 8192, "fp16", "adastage_l2swizzle")
    a2 = simulate_gemm(H100_SXM5, 8192, 8192, 8192, "fp16", "adastage_l2swizzle")
    assert a1 == a2

    f1 = simulate_flash_attention(B200_SXM, 4, 32, 8192, 128, True, "backward", "fp8", "fa3_adastage_pingpong")
    f2 = simulate_flash_attention(B200_SXM, 4, 32, 8192, 128, True, "backward", "fp8", "fa3_adastage_pingpong")
    assert f1 == f2
