"""Unit and invariant test suite for `tensor-sequence-parallel-ring-overlap`."""

from __future__ import annotations

import os
import sys
import pytest

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from sim import (
    H100_NVLINK4,
    PCIE5_PROFILE,
    closed_form_pipeline_us,
    compute_layer_work,
    evaluate_policy,
    evaluate_stage_us,
    run_benchmark_sweep,
    simulate_2stream_event_dag,
    solve_optimal_tile_count,
)


def test_2stream_event_dag_exact_parity_with_closed_form() -> None:
    """Event-driven 2-stream scheduler must match Theorem 1 closed-form to <1e-12 us."""
    for S in (1, 2, 4, 9, 17, 34):
        for tc, tg in ((18.5, 42.3), (42.3, 18.5), (25.0, 25.0)):
            ev_col = simulate_2stream_event_dag(S, tc, tg, mode="col_ag_gemm")
            ev_row = simulate_2stream_event_dag(S, tc, tg, mode="row_gemm_rs")
            cf = closed_form_pipeline_us(S, tc, tg)
            assert abs(ev_col - cf) < 1e-12
            assert abs(ev_row - cf) < 1e-12


def test_optimal_tile_count_monotone_in_sequence_length_and_hidden_dim() -> None:
    """Matches Theorem 4: S* is monotonically non-decreasing in L and H (more hidden work)."""
    for TP in (2, 4, 8):
        for H in (4096, 8192, 16384):
            s_vals = [
                solve_optimal_tile_count(compute_layer_work(L, H, TP), include_small_m_penalty=False)[0]
                for L in (4096, 16384, 65536)
            ]
            assert s_vals[0] <= s_vals[1] <= s_vals[2]
        for L in (4096, 16384, 65536):
            s_vals = [
                solve_optimal_tile_count(compute_layer_work(L, H, TP), include_small_m_penalty=False)[0]
                for H in (4096, 8192, 16384)
            ]
            assert s_vals[0] <= s_vals[1] <= s_vals[2]


def test_optimal_tile_count_discrete_convexity_condition() -> None:
    """For uniform-efficiency model, S* must achieve strict global minimum over S=1..64."""
    for TP, H, L in ((2, 4096, 16384), (4, 8192, 16384), (8, 4096, 65536), (8, 16384, 65536)):
        work = compute_layer_work(L, H, TP)
        s_opt, _ = solve_optimal_tile_count(work, include_small_m_penalty=False)
        best_us = evaluate_stage_us(work, s_opt, include_small_m_penalty=False)[0]
        for s in range(1, 65):
            us = evaluate_stage_us(work, s, include_small_m_penalty=False)[0]
            assert best_us <= us + 1e-12


def test_zero_waste_compute_bound_hiding_on_nvlink4() -> None:
    """On H100 NVLink 4.0, H >= 4096 exceeds ridge_h_min=3281 for all TP <= 8."""
    for TP in (2, 4, 8):
        for H in (4096, 8192, 16384):
            work = compute_layer_work(16384, H, TP, hw=H100_NVLINK4)
            assert H >= work.ridge_h_min
            assert work.gemm_fl_us >= work.comm_bw_us
            s_opt, _ = solve_optimal_tile_count(work, hw=H100_NVLINK4)
            m = evaluate_policy("tile_overlap", 16384, H, TP, s_opt, hw=H100_NVLINK4)
            assert m.compute_bound_hidden is True


def test_pcie5_comm_bound_inversion_breaks_zero_waste_hiding() -> None:
    """On 50 GB/s PCIe5 at TP=8, H=4K..16K falls below ridge_h_min=26250 (comm-bound)."""
    for H in (4096, 8192, 16384):
        work = compute_layer_work(16384, H, 8, hw=PCIE5_PROFILE)
        assert H < work.ridge_h_min
        assert work.comm_bw_us > work.gemm_fl_us
        s_opt, _ = solve_optimal_tile_count(work, hw=PCIE5_PROFILE)
        m = evaluate_policy("pcie5_opt", 16384, H, 8, s_opt, hw=PCIE5_PROFILE)
        assert m.compute_bound_hidden is False


def test_activation_memory_exact_one_over_tp_and_workspace_reduction() -> None:
    """Matches Theorem 8: SP persistent activation memory is exact 1/TP; AG workspace shrinks by S*/2."""
    for TP in (2, 4, 8):
        work = compute_layer_work(65536, 16384, TP)
        assert work.act_bytes_sp_per_gpu * TP == work.act_bytes_total
        s_opt, _ = solve_optimal_tile_count(work)
        m_mono = evaluate_policy("mono", 65536, 16384, TP, 1)
        m_opt = evaluate_policy("opt", 65536, 16384, TP, s_opt)
        assert abs(m_opt.act_mem_sp_mb * TP - m_opt.act_mem_no_sp_mb) < 1e-12
        assert m_opt.ag_workspace_mb < m_mono.ag_workspace_mb / 5.0


def test_tile_overlap_beats_monolithic_and_naive_overchunk_across_full_grid() -> None:
    """Across all 27 (TP, H, L) configs, TileOverlap-TPSP strictly beats monolithic and S=64."""
    sweep = run_benchmark_sweep()
    assert len(sweep) == 27
    for row in sweep:
        opt = row["tile_overlap"]
        naive = row["naive_overchunk"]
        assert opt.speedup_vs_mono > 1.01
        assert opt.mlp_block_us <= naive.mlp_block_us + 1e-9
        assert opt.analytical_parity_err_us < 1e-10
    # Verify naive S=64 suffers severe regression on short sequence L=4096
    l4k_naive = [r["naive_overchunk"].speedup_vs_mono for r in sweep if r["monolithic"].L == 4096]
    assert all(spd < 0.75 for spd in l4k_naive)
    assert min(l4k_naive) < 0.45


def test_over_chunking_latency_wall_reproducible() -> None:
    """At TP=8, H=4096, L=4096, over-chunking to S >= 24 is strictly slower than monolithic."""
    m_opt = evaluate_policy("opt", 4096, 4096, 8, 4)
    m_s24 = evaluate_policy("s24", 4096, 4096, 8, 24)
    m_s64 = evaluate_policy("s64", 4096, 4096, 8, 64)
    assert m_opt.speedup_vs_mono > 1.35
    assert m_s24.speedup_vs_mono < 0.85
    assert m_s64.speedup_vs_mono < 0.40
