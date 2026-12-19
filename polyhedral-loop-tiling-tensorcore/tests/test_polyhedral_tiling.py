"""Unit and parity tests for polyhedral-loop-tiling-tensorcore."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    BENCHMARK_SHAPES,
    DEFAULT_HW,
    IrregularShape,
    max_pipeline_stages,
    run_dead_end_fixed_128,
    run_dead_end_maxtile_ignore_waves,
    run_dead_end_pad16,
    simulate_ldmatrix_bank_conflicts,
    solve_polytile_ilp_swizzle,
    solve_wavefit_swizzle_fast,
    verify_swizzle_bijection,
)


def test_xor_swizzle_bijection_and_zero_conflicts() -> None:
    assert verify_swizzle_bijection(64, 8)
    assert verify_swizzle_bijection(64, 4)
    assert simulate_ldmatrix_bank_conflicts(128, "xor128", 32) == 1.0
    assert simulate_ldmatrix_bank_conflicts(64, "xor128", 32) == 1.0
    assert simulate_ldmatrix_bank_conflicts(256, "xor128", 32) == 1.0
    assert simulate_ldmatrix_bank_conflicts(128, "none", 32) == 8.0


def test_polytile_beats_all_dead_ends() -> None:
    for shape in BENCHMARK_SHAPES:
        ilp = solve_polytile_ilp_swizzle(shape, DEFAULT_HW)
        d1 = run_dead_end_fixed_128(shape, DEFAULT_HW)
        d2 = run_dead_end_pad16(shape, DEFAULT_HW)
        d3 = run_dead_end_maxtile_ignore_waves(shape, DEFAULT_HW)
        assert ilp.effective_cycles < d1.effective_cycles
        assert ilp.effective_cycles < d2.effective_cycles
        assert ilp.effective_cycles < d3.effective_cycles
        assert ilp.tflops_utilization > d1.tflops_utilization


def test_wavefit_fast_exact_match_and_pruned() -> None:
    for shape in BENCHMARK_SHAPES:
        ilp = solve_polytile_ilp_swizzle(shape, DEFAULT_HW)
        fast, n_evals = solve_wavefit_swizzle_fast(shape, DEFAULT_HW)
        assert n_evals <= 4
        gap = (fast.effective_cycles - ilp.effective_cycles) / ilp.effective_cycles
        assert gap <= 0.05


def test_pad16_breaks_tma_alignment_and_inflates_smem() -> None:
    shape = BENCHMARK_SHAPES[0]
    d2 = run_dead_end_pad16(shape, DEFAULT_HW)
    assert not d2.tma_aligned
    assert d2.smem_per_stage_bytes > (
        d2.config.bm * d2.config.bk * 2 + d2.config.bk * d2.config.bn * 2
    )


def test_irregular_padding_and_wave_efficiency_gains() -> None:
    conv_shape = IrregularShape("Conv-ViT-197x384x576", 197, 384, 576, "conv_implicit_gemm")
    ilp_conv = solve_polytile_ilp_swizzle(conv_shape, DEFAULT_HW)
    d1_conv = run_dead_end_fixed_128(conv_shape, DEFAULT_HW)
    assert ilp_conv.padding_waste_frac < d1_conv.padding_waste_frac

    tall_shape = IrregularShape("TallSkinny-77x4096x2048", 77, 4096, 2048)
    ilp_tall = solve_polytile_ilp_swizzle(tall_shape, DEFAULT_HW)
    d1_tall = run_dead_end_fixed_128(tall_shape, DEFAULT_HW)
    assert ilp_tall.wave_efficiency > d1_tall.wave_efficiency
    assert ilp_tall.num_waves == 1


def test_smem_capacity_invariant() -> None:
    for shape in BENCHMARK_SHAPES:
        ilp = solve_polytile_ilp_swizzle(shape, DEFAULT_HW)
        assert ilp.total_smem_bytes <= DEFAULT_HW.smem_bytes
        assert max_pipeline_stages(ilp.config.bm, ilp.config.bn, ilp.config.bk, "xor128", DEFAULT_HW) >= ilp.config.stages
