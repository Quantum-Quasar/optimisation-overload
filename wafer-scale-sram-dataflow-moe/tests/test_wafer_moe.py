"""Unit and numerical-parity tests for `wafer-scale-sram-dataflow-moe/`."""

import os
import sys
import numpy as np

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB_DIR)

from simulator import (
    HBMGpuSpec,
    MoELayerSpec,
    WaferMeshSpec,
    compute_sram_capacity_wall,
    construct_1vc_deadlock_workload,
    evaluate_decode_step,
    place_experts_affinity_center,
    place_experts_row_major,
    sample_moe_routes,
    simulate_wormhole_noc,
    verify_spatial_systolic_moe_fp64_parity,
)


def test_fp64_spatial_systolic_moe_parity():
    res = verify_spatial_systolic_moe_fp64_parity(grid_n=4, batch_size=8, d_model=32, d_ff=16, top_k=2, seed=99)
    assert res["max_abs_err"] < 1e-12
    assert res["hbm_weight_bytes_read"] == 0.0
    assert res["total_xy_hops"] > 0.0


def test_xy_deadlock_free_vs_adaptive_1vc_deadlock():
    pkts = construct_1vc_deadlock_workload()
    xy = simulate_wormhole_noc(4, pkts, routing="xy", flits_per_pkt=6)
    ad = simulate_wormhole_noc(4, pkts, routing="adaptive_1vc", flits_per_pkt=6)
    assert xy["deadlocked"] == 0.0
    assert xy["delivered_packets"] == 4.0
    assert ad["deadlocked"] == 1.0
    assert ad["deadlock_cycle_len"] == 4.0
    assert ad["delivered_packets"] == 0.0


def test_affinity_center_placement_beats_row_major_under_zipf():
    routes, coact = sample_moe_routes(256, 64, 2, alpha=1.2, seed=7)
    freq = np.bincount(routes.ravel(), minlength=64).astype(np.float64)
    p_aff = place_experts_affinity_center(8, freq, coact)
    p_row = place_experts_row_major(8, 64)

    # Verify bijective placement
    assert len(set(p_aff.values())) == 64
    assert len(set(p_row.values())) == 64

    pkts_aff = [((b % 8, (b // 8) % 8), p_aff[int(routes[b, k])], 0) for b in range(64) for k in range(2)]
    pkts_row = [((b % 8, (b // 8) % 8), p_row[int(routes[b, k])], 0) for b in range(64) for k in range(2)]
    noc_aff = simulate_wormhole_noc(8, pkts_aff, routing="xy", flits_per_pkt=8)
    noc_row = simulate_wormhole_noc(8, pkts_row, routing="xy", flits_per_pkt=8)

    assert noc_aff["deadlocked"] == 0.0
    assert noc_aff["avg_hops"] < noc_row["avg_hops"]
    assert noc_aff["makespan_cycles"] < noc_row["makespan_cycles"]


def test_wafer_sram_beats_hbm3e_low_batch():
    moe, wafer, gpu = MoELayerSpec(), WaferMeshSpec(), HBMGpuSpec()
    b1 = evaluate_decode_step(moe, wafer, gpu, batch_size=1, alpha=1.2, seed=42)
    assert b1["wafer_hbm_weight_bytes"] == 0.0
    assert b1["gpu_hbm_weight_bytes"] > 40e6
    assert b1["speedup_vs_hbm"] >= 9.5
    assert b1["energy_reduction_vs_hbm"] >= 35.0


def test_sram_capacity_wall_monotone_in_ctx():
    moe, wafer = MoELayerSpec(), WaferMeshSpec()
    c8 = compute_sram_capacity_wall(moe, wafer, ctx_len=8192)
    c32 = compute_sram_capacity_wall(moe, wafer, ctx_len=32768)
    assert c8["b_max_zero_spill"] == 4 * c32["b_max_zero_spill"]
    assert c32["b_max_zero_spill"] == 16.0
