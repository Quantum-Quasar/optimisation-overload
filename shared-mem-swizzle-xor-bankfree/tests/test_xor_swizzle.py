"""Unit and parity tests for `shared-mem-swizzle-xor-bankfree`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    TileLayout,
    eval_alg1_canonical_xor_swizzle,
    eval_alg2_gf2_multistride_swizzle,
    eval_d1_naive_row_major,
    eval_d2_static_padding_plus16,
    eval_d3_misaligned_byte_xor,
    run_all_benchmarks,
    verify_roundtrip_bit_exact_parity,
)


def test_bit_exact_roundtrip_parity() -> None:
    p = verify_roundtrip_bit_exact_parity()
    assert p["alg1_mismatches"] == 0
    assert p["alg2_mismatches"] == 0


def test_canonical_swizzle_zero_conflicts_pow2() -> None:
    for r in run_all_benchmarks():
        if "NonPow2" not in r["workload"]:
            a1 = r["alg1"]
            assert a1.row_max_bank_ways == 1
            assert a1.col_max_bank_ways == 1
            assert a1.bijective_collisions == 0
            assert a1.smem_padding_overhead_pct == 0.0


def test_gf2_multistride_zero_conflicts_all_including_fp4_nonpow2() -> None:
    for r in run_all_benchmarks():
        a2 = r["alg2"]
        assert a2.row_max_bank_ways == 1
        assert a2.col_max_bank_ways == 1
        assert a2.bijective_collisions == 0
        assert a2.tma_16b_aligned


def test_naive_row_major_suffers_8way_conflicts_on_128b() -> None:
    layout = TileLayout(name="FP8-128B", dtype="FP8", elem_bits=8, rows=16, cols=128)
    d1 = eval_d1_naive_row_major(layout)
    assert d1.col_max_bank_ways == 8
    assert d1.effective_smem_bw_ratio == 0.125


def test_static_padding_wastes_smem_and_breaks_tma_alignment() -> None:
    for r in run_all_benchmarks():
        d2 = r["d2"]
        assert d2.smem_padding_overhead_pct >= 12.5
        assert not d2.tma_16b_aligned


def test_misaligned_byte_xor_breaks_16b_vector_loads() -> None:
    for r in run_all_benchmarks():
        d3 = r["d3"]
        assert not d3.tma_16b_aligned
