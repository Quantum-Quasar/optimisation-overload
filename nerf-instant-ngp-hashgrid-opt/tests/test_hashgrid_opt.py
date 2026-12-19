"""Unit and numerical-parity tests for nerf-instant-ngp-hashgrid-opt."""

import os
import sys
import numpy as np

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from simulator import (
    count_coarse_collisions,
    evaluate_all_pathways,
    morton3d_decode,
    morton3d_encode,
    verify_morton_exact_parity,
)


def test_morton_3d_bijection_roundtrip():
    rng = np.random.default_rng(7)
    ix = rng.integers(0, 1024, size=1000, dtype=np.uint32)
    iy = rng.integers(0, 1024, size=1000, dtype=np.uint32)
    iz = rng.integers(0, 1024, size=1000, dtype=np.uint32)
    codes = morton3d_encode(ix, iy, iz)
    dx, dy, dz = morton3d_decode(codes)
    assert np.array_equal(ix, dx)
    assert np.array_equal(iy, dy)
    assert np.array_equal(iz, dz)


def test_morton_ray_batcher_exact_fp64_parity():
    rel_err, mismatches = verify_morton_exact_parity(seed=42)
    assert mismatches == 0
    assert rel_err < 1e-13, f"Expected exact FP64 parity <1e-13, got {rel_err}"


def test_coarse_dense_zero_collisions_vs_prime_xor():
    resolutions = [16, 24, 32, 64, 96, 128]
    coll_tiled = count_coarse_collisions(resolutions, table_size=16384, use_coherent_tiled=True)
    coll_xor = count_coarse_collisions(resolutions, table_size=16384, use_coherent_tiled=False)
    assert coll_tiled == 0, f"Expected 0 coarse collisions for dense layout, got {coll_tiled}"
    assert coll_xor > 2000, f"Expected >2000 coarse collisions for prime-XOR, got {coll_xor}"


def test_morton_and_tiled_beat_unsorted_baselines():
    res = evaluate_all_pathways(num_rays=512, steps_per_ray=16, seed=42)
    naive = res["Naive-Unsorted-Uniform-RayMarch"]
    rm = res["RowMajor-PrimeXOR-HashOnly"]
    morton = res["Morton-ZOrder-Occupancy-RayBatcher"]
    tiled = res["CoarseDense-FineTiled-HashGrid"]

    assert morton.empty_skip_ratio > 0.75
    assert morton.l2_miss_rate < rm.l2_miss_rate
    assert tiled.l2_miss_rate < morton.l2_miss_rate
    assert tiled.l2_misses < 0.20 * naive.l2_misses
    assert tiled.est_frame_ms < 1.0, f"Expected sub-millisecond frame time, got {tiled.est_frame_ms:.3f}ms"


def test_lossy_nearest_neighbor_falsified():
    res = evaluate_all_pathways(num_rays=512, steps_per_ray=16, seed=42)
    nn = res["Lossy-NearestNeighbor-Lookup"]
    tiled = res["CoarseDense-FineTiled-HashGrid"]
    assert nn.rel_l2_error > 0.50, f"Expected severe nearest-neighbor error, got {nn.rel_l2_error}"
    assert nn.psnr_db < 15.0, f"Expected poor PSNR <15 dB for nearest-neighbor, got {nn.psnr_db:.2f} dB"
    assert tiled.rel_l2_error < 1e-13
    assert tiled.psnr_db >= 120.0
