#!/usr/bin/env python3
"""Pytest suite for Compounded Morton + GotoBLAS GEPP + CuTe XOR Swizzle GEMM."""

import numpy as np

from sim import (
    measure_warp_col_bank_conflicts,
    morton_decode_2d,
    morton_encode_2d,
    pack_morton,
    run_gemm_ablation,
    swizzle_tile_load,
    swizzle_tile_store,
    unpack_morton,
)


def test_cute_xor_swizzle_bijection_and_involution() -> None:
    rng = np.random.default_rng(7)
    tile = rng.standard_normal((32, 32))
    swiz = swizzle_tile_store(tile)
    recovered = swizzle_tile_load(swiz)
    assert np.array_equal(tile, recovered)
    # Involution: storing twice recovers original tile
    assert np.array_equal(swizzle_tile_store(swiz), tile)


def test_cute_xor_swizzle_zero_column_bank_conflicts() -> None:
    unswiz_conf, unswiz_cyc = measure_warp_col_bank_conflicts(swizzled=False)
    swiz_conf, swiz_cyc = measure_warp_col_bank_conflicts(swizzled=True)
    # Unswizzled: 32 columns * 31 conflicts = 992 conflicts, 32 * 32 = 1024 cycles
    assert unswiz_conf == 32 * 31
    assert unswiz_cyc == 32 * 32
    # CuTe XOR Swizzled: 0 conflicts, 32 cycles (exact 32x stall collapse!)
    assert swiz_conf == 0
    assert swiz_cyc == 32
    assert unswiz_cyc == 32 * swiz_cyc


def test_morton_z_order_bijection_and_range() -> None:
    n = 64
    rr, cc = np.meshgrid(np.arange(n, dtype=np.uint64), np.arange(n, dtype=np.uint64), indexing="ij")
    z = morton_encode_2d(rr.ravel(), cc.ravel())
    assert len(np.unique(z)) == n * n
    assert int(z.min()) == 0 and int(z.max()) == n * n - 1
    r_dec, c_dec = morton_decode_2d(z)
    assert np.array_equal(r_dec, rr.ravel())
    assert np.array_equal(c_dec, cc.ravel())


def test_morton_quadrant_contiguity_32x32() -> None:
    # Every 32x32 macro-tile in a 128x128 matrix must map to a single contiguous 1024-element range
    n = 128
    tile = 32
    rr, cc = np.meshgrid(np.arange(n, dtype=np.uint64), np.arange(n, dtype=np.uint64), indexing="ij")
    z = morton_encode_2d(rr, cc)
    for ti in range(n // tile):
        for tj in range(n // tile):
            block = np.sort(z[ti * tile : (ti + 1) * tile, tj * tile : (tj + 1) * tile].ravel())
            expected = np.arange(block[0], block[0] + tile * tile, dtype=np.uint64)
            assert np.array_equal(block, expected)


def test_morton_pack_unpack_roundtrip() -> None:
    rng = np.random.default_rng(19)
    A = rng.standard_normal((128, 128))
    packed = pack_morton(A)
    unpacked = unpack_morton(packed, 128)
    assert np.array_equal(A, unpacked)


def test_gotoblas_gepp_exact_equivalence() -> None:
    rows, _ = run_gemm_ablation(128, seed=101)
    goto = rows[2]
    assert goto.max_abs_err < 1e-12


def test_compounded_end_to_end_gemm_exactness_128_and_256() -> None:
    for n in (128, 256):
        rows, morton_ok = run_gemm_ablation(n, seed=42 + n)
        assert morton_ok
        for r in rows:
            assert r.max_abs_err < 1e-12


def test_ablation_monotonicity_stall_cycles_and_zero_conflicts() -> None:
    for n in (128, 256):
        rows, _ = run_gemm_ablation(n, seed=42 + n)
        naive, morton, goto, comp = rows
        assert comp.total_stall_cycles < goto.total_stall_cycles
        assert goto.total_stall_cycles < morton.total_stall_cycles
        assert morton.total_stall_cycles < naive.total_stall_cycles
        assert comp.bank_conflicts == 0
        assert comp.tlb_misses < goto.tlb_misses < naive.tlb_misses
        assert comp.l2_misses <= goto.l2_misses < naive.l2_misses


def test_compounded_beats_row_major_gotoblas_l2_at_256() -> None:
    rows, _ = run_gemm_ablation(256, seed=298)
    _, _, goto, comp = rows
    # Contiguous Morton macro-tiles eliminate L2 set-associative conflict misses vs strided row-major panels
    assert comp.l2_misses < goto.l2_misses
    assert comp.speedup_vs_naive > 30.0
