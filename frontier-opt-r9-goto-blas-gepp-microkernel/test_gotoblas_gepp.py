"""Unit, edge-tile, contiguity, and cache-traffic tests for GotoBLAS/BLIS 5-loop GEPP."""

import numpy as np
import pytest

from sim import (
    CacheProfile,
    gemm_gotoblas_5loop_gepp,
    gemm_naive_3loop_tiled,
    gemm_naive_ijk,
    microkernel_arithmetic_intensity,
    microkernel_rank1_explicit,
    pack_panel_A,
    pack_panel_B,
    simulate_cache_hierarchy,
)


@pytest.mark.parametrize("shape", [(17, 29, 13), (64, 64, 64), (73, 119, 85), (100, 55, 43)])
def test_non_multiple_edge_tile_exact_equivalence(shape):
    M, K, N = shape
    rng = np.random.default_rng(M * 100 + K * 10 + N)
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    C_ref = A @ B

    C_rank1 = gemm_gotoblas_5loop_gepp(A, B, m_c=32, k_c=24, n_c=40, m_r=8, n_r=8, explicit_rank1=True)
    C_vec = gemm_gotoblas_5loop_gepp(A, B, m_c=32, k_c=24, n_c=40, m_r=8, n_r=8, explicit_rank1=False)

    assert np.linalg.norm(C_rank1 - C_ref) / np.linalg.norm(C_ref) < 1e-12
    assert np.linalg.norm(C_vec - C_ref) / np.linalg.norm(C_ref) < 1e-12


def test_naive_ijk_and_3loop_tiled_match_gotoblas():
    rng = np.random.default_rng(11)
    A = rng.standard_normal((37, 41))
    B = rng.standard_normal((41, 29))
    C_ijk = gemm_naive_ijk(A, B)
    C_3l = gemm_naive_3loop_tiled(A, B, bs=16)
    C_goto = gemm_gotoblas_5loop_gepp(A, B, m_c=16, k_c=16, n_c=16, m_r=4, n_r=4, explicit_rank1=True)

    assert np.linalg.norm(C_goto - C_ijk) / np.linalg.norm(C_ijk) < 1e-12
    assert np.linalg.norm(C_goto - C_3l) / np.linalg.norm(C_3l) < 1e-12


def test_panel_packing_contiguity_and_zero_padding():
    rng = np.random.default_rng(22)
    A_blk = rng.standard_normal((19, 32))
    B_blk = rng.standard_normal((32, 21))

    Ap = pack_panel_A(A_blk, m_r=8)
    Bp = pack_panel_B(B_blk, n_r=8)

    assert Ap.flags["C_CONTIGUOUS"]
    assert Bp.flags["C_CONTIGUOUS"]
    assert Ap.shape == (3, 32, 8)
    assert Bp.shape == (3, 32, 8)
    # Padded tail columns/rows must be exact zero
    assert np.all(Ap[2, :, 3:] == 0.0)
    assert np.all(Bp[2, :, 5:] == 0.0)
    # Valid data matches exactly
    assert np.array_equal(Ap[0].T, A_blk[0:8, :])
    assert np.array_equal(Bp[0], B_blk[:, 0:8])


def test_explicit_rank1_microkernel_matches_gemm():
    rng = np.random.default_rng(33)
    A_micro = rng.standard_normal((64, 8))
    B_micro = rng.standard_normal((64, 8))
    C_rk1 = microkernel_rank1_explicit(A_micro, B_micro)
    C_ref = A_micro.T @ B_micro
    assert np.linalg.norm(C_rk1 - C_ref) / np.linalg.norm(C_ref) < 1e-14


def test_microkernel_am_gm_square_optimality():
    # For fixed load perimeter m_r + n_r = 16, m_r = n_r = 8 strictly maximizes AI
    ai_sq = microkernel_arithmetic_intensity(8, 8)
    for m_r in range(1, 16):
        n_r = 16 - m_r
        ai = microkernel_arithmetic_intensity(m_r, n_r)
        if m_r == 8:
            assert ai == pytest.approx(ai_sq)
        else:
            assert ai < ai_sq


def test_cache_footprint_constraints_hold_for_blis_defaults():
    prof = CacheProfile()
    m_c, k_c, n_c, n_r = 96, 256, 1024, 8
    assert m_c * k_c * prof.elem_bytes <= prof.l2_bytes
    assert k_c * n_r * prof.elem_bytes <= prof.l1_bytes
    assert k_c * n_c * prof.elem_bytes <= prof.l3_bytes


def test_cache_hierarchy_traffic_and_tlb_collapse():
    reps = {r.method: r for r in simulate_cache_hierarchy(N=2048)}
    naive = reps["Naive i-j-k (unblocked)"]
    tiled = reps["Naive 3-Loop Tiled (bs=64, unpacked)"]
    rect = reps["GotoBLAS 5-Loop GEPP (1x8 rect)"]
    sq = reps["GotoBLAS 5-Loop GEPP (8x8 square)"]

    assert sq.hbm_bytes < tiled.hbm_bytes < naive.hbm_bytes
    assert naive.hbm_bytes / sq.hbm_bytes > 100.0
    assert tiled.tlb_misses / sq.tlb_misses > 100.0
    assert sq.reg_ai_flops_per_load > 4.0 * rect.reg_ai_flops_per_load
    assert sq.l2_to_l1_bytes < rect.l2_to_l1_bytes / 4.0


def test_packing_amortization_improves_with_matrix_size():
    r1024 = simulate_cache_hierarchy(N=1024)[-1]
    r4096 = simulate_cache_hierarchy(N=4096)[-1]
    assert r1024.pack_overhead_pct < 0.2
    assert r4096.pack_overhead_pct < r1024.pack_overhead_pct
