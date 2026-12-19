"""Unit, graph-coloring, hardware-polytope, ILP-optimality, and falsification tests for Lab 2."""

from __future__ import annotations

import sys
from pathlib import Path
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from allocators import (  # noqa: E402
    alloc_force_2cta_cap_d2,
    alloc_unaligned_tmem_pack_d3,
    alloc_uniform_maxreg_d1,
    solve_cliffguard_spectral_color,
    solve_ws_ilp_color_alloc,
)
from hw_ir import (  # noqa: E402
    BLACKWELL_SM100,
    HOPPER_SM90,
    SSAInterval,
    align_tmem_cols_pow2,
    build_benchmark_megakernels,
    evaluate_allocation,
    exact_interval_coloring,
    verify_coloring,
)


def test_exact_interval_coloring_zero_conflicts():
    ivs = [
        SSAInterval(0, 0, 10),
        SSAInterval(1, 2, 12),
        SSAInterval(2, 5, 15),
        SSAInterval(3, 10, 20),
        SSAInterval(4, 12, 22),
    ]
    chi, coloring = exact_interval_coloring(ivs)
    ok, conflicts = verify_coloring(ivs, coloring)
    assert ok and conflicts == 0
    # Max overlap at t in [5, 10) is {0, 1, 2} -> chi = 3
    assert chi == 3


def test_coloring_verifier_catches_conflict():
    ivs = [SSAInterval(0, 0, 10), SSAInterval(1, 5, 15)]
    ok, conflicts = verify_coloring(ivs, {0: 0, 1: 0})
    assert not ok and conflicts == 1


def test_tmem_pow2_alignment_rules():
    assert align_tmem_cols_pow2(0, BLACKWELL_SM100) == 0
    assert align_tmem_cols_pow2(32, BLACKWELL_SM100) == 32
    assert align_tmem_cols_pow2(129, BLACKWELL_SM100) == 256
    assert align_tmem_cols_pow2(256, BLACKWELL_SM100) == 256
    assert align_tmem_cols_pow2(300, BLACKWELL_SM100) == 512
    assert align_tmem_cols_pow2(513, BLACKWELL_SM100) is None
    assert align_tmem_cols_pow2(32, HOPPER_SM90) is None


def test_hopper_168_reg_cliff_rejected_at_176():
    k_fa3 = build_benchmark_megakernels()[0]
    p_168 = evaluate_allocation(k_fa3, "test-168", 1, 4, (168, 168), (0, 0))
    p_176 = evaluate_allocation(k_fa3, "test-176", 1, 4, (176, 176), (0, 0))
    assert p_168.valid and p_168.total_regs_used_per_sm == 64512
    assert not p_176.valid and p_176.total_regs_used_per_sm == 67584


@pytest.mark.parametrize("idx", [0, 1, 2, 3])
def test_ilp_and_cliffguard_exact_parity_and_zero_spills(idx: int):
    k = build_benchmark_megakernels()[idx]
    ilp = solve_ws_ilp_color_alloc(k)
    cg = solve_cliffguard_spectral_color(k)
    assert ilp.valid and cg.valid
    assert ilp.total_spilled_regs == 0 and cg.total_spilled_regs == 0
    assert abs(ilp.normalized_throughput - cg.normalized_throughput) < 1e-12


def test_dead_end_d1_uniform_allocation_falsified():
    for k in build_benchmark_megakernels():
        d1 = alloc_uniform_maxreg_d1(k)
        ilp = solve_ws_ilp_color_alloc(k)
        assert d1.total_spilled_regs >= 40
        assert ilp.normalized_throughput / d1.normalized_throughput > 3.0


def test_dead_end_d2_force_2cta_cap_regime_inversion():
    for k in build_benchmark_megakernels():
        d2 = alloc_force_2cta_cap_d2(k)
        ilp = solve_ws_ilp_color_alloc(k)
        assert d2.ctas_per_sm == 2
        assert d2.total_spilled_regs >= 140
        assert ilp.normalized_throughput / d2.normalized_throughput > 8.0


def test_dead_end_d3_unaligned_tmem_fragmentation_cliff():
    k_fa4 = build_benchmark_megakernels()[3]
    d3 = alloc_unaligned_tmem_pack_d3(k_fa4)
    ilp = solve_ws_ilp_color_alloc(k_fa4)
    assert d3.tmem_cols_per_cta_raw == 300
    assert d3.tmem_cols_per_cta_aligned == 512
    assert d3.ctas_per_sm == 1
    assert ilp.tmem_cols_per_cta_aligned == 256
    assert ilp.ctas_per_sm == 2
    assert ilp.normalized_throughput > d3.normalized_throughput * 1.5
