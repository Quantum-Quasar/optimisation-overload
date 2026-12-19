"""Pytest suite for Morton Z-Order & Hilbert Space-Filling Curve Matrix Layouts."""

import numpy as np
import pytest

from sim import (
    LRUCacheSim,
    build_layout_tables,
    from_layout,
    hilbert_d2xy,
    hilbert_xy2d,
    morton_decode,
    morton_decode_vec,
    morton_encode,
    morton_encode_loop,
    morton_encode_vec,
    morton_recursive_gemm,
    to_layout,
    trace_gemm,
    trace_stencil_5pt,
    trace_transpose,
)


def test_morton_swar_matches_loop_and_is_bijective():
    """SWAR magic-bits Morton encode matches bit-by-bit loop and inverts cleanly on 32x32."""
    for y in range(32):
        for x in range(32):
            z = morton_encode(x, y)
            assert z == morton_encode_loop(x, y, 16)
            assert morton_decode(z) == (x, y)


def test_morton_vectorized_bijection():
    """Vectorized NumPy Morton encode/decode is exact on 64x64."""
    idx = np.arange(64 * 64, dtype=np.uint32)
    x, y = morton_decode_vec(idx)
    z = morton_encode_vec(x, y)
    assert np.array_equal(z, idx)


def test_hilbert_exact_bijection_on_32x32():
    """Hilbert xy2d and d2xy form an exact bijection on [0, 32)^2 <-> [0, 1024)."""
    seen = set()
    for y in range(32):
        for x in range(32):
            d = hilbert_xy2d(32, x, y)
            assert hilbert_d2xy(32, d) == (x, y)
            seen.add(d)
    assert len(seen) == 1024 and min(seen) == 0 and max(seen) == 1023


def test_hilbert_strict_unit_step_adjacency():
    """Every consecutive Hilbert step satisfies |dx| + |dy| == 1 (zero diagonal jumps)."""
    n = 32
    coords = [hilbert_d2xy(n, d) for d in range(n * n)]
    for i in range(len(coords) - 1):
        dx = abs(coords[i + 1][0] - coords[i][0])
        dy = abs(coords[i + 1][1] - coords[i][1])
        assert dx + dy == 1


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_morton_quadrant_contiguity_all_scales(k):
    """Every aligned 2^k x 2^k block maps to a contiguous interval [base, base + 4^k - 1]."""
    blk = 1 << k
    n = 32
    n_blks = n // blk
    for by in range(n_blks):
        for bx in range(n_blks):
            idxs = [morton_encode(bx * blk + x, by * blk + y) for y in range(blk) for x in range(blk)]
            lo, hi = min(idxs), max(idxs)
            assert lo == morton_encode(bx, by) * (4**k)
            assert hi - lo == (4**k) - 1
            assert len(set(idxs)) == 4**k


def test_morton_recursive_gemm_exact_parity():
    """Cache-oblivious recursive Morton GEMM matches NumPy A @ B to < 1e-12."""
    rng = np.random.default_rng(7)
    A = rng.standard_normal((64, 64))
    B = rng.standard_normal((64, 64))
    maps = build_layout_tables(64)
    C_m = morton_recursive_gemm(to_layout(A, maps["morton"]), to_layout(B, maps["morton"]), 64, leaf=8)
    C_rec = from_layout(C_m, maps["morton"])
    assert np.max(np.abs(C_rec - (A @ B))) < 1e-12


def test_transpose_cache_miss_reduction_hits_cold_floor():
    """Morton & Hilbert achieve 4.5x fewer L1 misses than row-major on 64x64 transpose."""
    maps = build_layout_tables(64)
    row_m = LRUCacheSim(512, 8, 4).access_stream(trace_transpose(64, maps["row_major"], "row_major"))[1]
    mor_m = LRUCacheSim(512, 8, 4).access_stream(trace_transpose(64, maps["morton"], "morton"))[1]
    hil_m = LRUCacheSim(512, 8, 4).access_stream(trace_transpose(64, maps["hilbert"], "hilbert"))[1]
    assert mor_m == hil_m == (2 * 64 * 64) // 8  # exact cold-miss floor = 1,024
    assert row_m / mor_m >= 4.0


def test_gemm_cache_miss_collapse():
    """Recursive Morton & Hilbert GEMM cut L1 cache misses by >30x vs naive row-major at N=64."""
    maps = build_layout_tables(64)
    row_m = LRUCacheSim(512, 8, 4).access_stream(trace_gemm(64, maps["row_major"], "naive_row"))[1]
    mor_m = LRUCacheSim(512, 8, 4).access_stream(trace_gemm(64, maps["morton"], "recursive", tile=8))[1]
    hil_m = LRUCacheSim(512, 8, 4).access_stream(trace_gemm(64, maps["hilbert"], "recursive", tile=8))[1]
    assert row_m / mor_m > 30.0
    assert row_m / hil_m > 30.0


def test_stencil_capacity_crossover_at_256():
    """When 3*N > L1 capacity (N=256), Morton & Hilbert beat row-major by >2x on 5-pt stencil."""
    maps = build_layout_tables(256)
    row_m = LRUCacheSim(512, 8, 4).access_stream(trace_stencil_5pt(256, maps["row_major"], "row_major"))[1]
    hil_m = LRUCacheSim(512, 8, 4).access_stream(trace_stencil_5pt(256, maps["hilbert"], "hilbert"))[1]
    assert row_m / hil_m > 2.0
