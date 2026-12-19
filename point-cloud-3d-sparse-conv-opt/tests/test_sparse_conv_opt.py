"""Unit and numerical-parity tests for point-cloud-3d-sparse-conv-opt."""

import os
import sys
import numpy as np

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from simulator import (
    build_hashfree_sorted_rulebook,
    build_reference_dict_rulebook,
    evaluate_all_pathways,
    generate_lidar_point_cloud,
    verify_dense_vs_sparse_fp64_parity,
)


def test_dense_vs_sparse_exact_fp64_parity():
    rel_err, mismatches = verify_dense_vs_sparse_fp64_parity(seed=123)
    assert mismatches == 0, f"Expected 0 rulebook mismatches, got {mismatches}"
    assert rel_err < 1e-13, f"Expected exact FP64 parity <1e-13, got {rel_err}"


def test_center_offset_matches_all_active_voxels():
    shape = (64, 64, 16)
    coords = generate_lidar_point_cloud(shape=shape, num_rings=6, points_per_ring=60, num_objects=4, seed=7)
    rb, bitmasks, _ = build_hashfree_sorted_rulebook(coords, shape)
    # Offset index 13 is (0, 0, 0) in (-1,0,1)^3
    in_idx, out_idx = rb[13]
    assert in_idx.size == coords.shape[0]
    assert np.array_equal(in_idx, out_idx)
    assert np.all((bitmasks & np.uint32(1 << 13)) != 0)


def test_rulebook_offset_symmetry():
    shape = (32, 32, 16)
    coords = generate_lidar_point_cloud(shape=shape, num_rings=4, points_per_ring=40, num_objects=3, seed=11)
    rb, _, _ = build_hashfree_sorted_rulebook(coords, shape)
    for k_id in range(27):
        opp_id = 26 - k_id  # -(dx, dy, dz)
        assert rb[k_id][0].size == rb[opp_id][0].size


def test_bitmask_fused_beats_explicit_and_dense():
    res = evaluate_all_pathways(shape=(256, 256, 32), c_in=64, c_out=64, seed=42)
    dense = res["Dense-3D-Conv-Fallback"]
    explicit = res["Naive-27Launch-ExplicitGather-SSC"]
    fused = res["BitmaskFused-ImplicitGEMM-SSC"]

    assert fused.rel_l2_error < 1e-13
    assert fused.kernel_launches == 1
    assert explicit.kernel_launches == 27
    assert dense.effective_gflops > 500.0 * fused.effective_gflops
    assert explicit.hbm_traffic_mb > 3.0 * fused.hbm_traffic_mb
    assert explicit.peak_buffer_mb > 2.0 * fused.peak_buffer_mb


def test_open_address_high_load_probes_explode():
    res = evaluate_all_pathways(shape=(256, 256, 32), c_in=64, c_out=64, seed=42)
    oa = res["OpenAddress-Hash-HighLoad-Rulebook"]
    hf = res["HashFree-SortedRadix-Rulebook"]
    assert oa.max_lookup_probes > 5 * hf.max_lookup_probes
    assert oa.avg_lookup_probes > hf.avg_lookup_probes
