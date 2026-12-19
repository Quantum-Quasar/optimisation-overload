"""Pytest suite for FineGrain-MoEScale (Wave 28)."""

from __future__ import annotations

import math

from sim import (
    ClusterSpec,
    MoEConfig,
    find_optimal_granularity,
    gemm_arithmetic_intensity,
    log2_comb,
    run_sweep,
    simulate_point,
)
from verify import verify_lean_proofs


def test_lean4_proofs_compile_cleanly():
    n_theorems = verify_lean_proofs()
    assert n_theorems >= 8


def test_exact_parameter_and_flop_invariance():
    cfg = MoEConfig()
    cluster = ClusterSpec(num_gpus=128)
    pts = [simulate_point(G, cluster, cfg) for G in (1, 2, 4, 8, 16, 32)]
    base = pts[0]
    for p in pts[1:]:
        assert p.total_params == base.total_params
        assert p.active_params == base.active_params
        assert p.active_flops_per_token == base.active_flops_per_token
        assert p.num_experts * p.d_ff == base.num_experts * base.d_ff


def test_combinatorial_expressivity_strict_growth():
    vals = [log2_comb(8 * G, 2 * G) for G in (1, 2, 4, 8, 16, 32)]
    # Exact base checks: C(8,2)=28, C(16,4)=1820
    assert math.isclose(vals[0], math.log2(28), rel_tol=1e-9)
    assert math.isclose(vals[1], math.log2(1820), rel_tol=1e-9)
    for a, b in zip(vals, vals[1:]):
        assert b > a


def test_gemm_arithmetic_intensity_drops_below_h100_ridge():
    cfg = MoEConfig()
    cluster = ClusterSpec(num_gpus=256)
    ais = [simulate_point(G, cluster, cfg).gemm_arithmetic_intensity for G in (1, 2, 4, 8, 16, 32)]
    for a, b in zip(ais, ais[1:]):
        assert b < a
    assert ais[0] > cluster.ridge_point_bf16
    assert ais[-1] < cluster.ridge_point_bf16
    # Verify exact closed-form AI helper
    assert math.isclose(gemm_arithmetic_intensity(512, 4096, 384, 2), (2 * 512 * 4096 * 384) / (2 * (512 * 4096 + 4096 * 384 + 512 * 384)))


def test_interior_optimal_granularity_across_cluster_scales():
    sweep = run_sweep(gpu_counts=(64, 128, 256, 512))
    for gpus, pts in sweep.items():
        opt_fg = find_optimal_granularity(pts, "finegrain")
        opt_nv = find_optimal_granularity(pts, "naive")
        assert opt_fg.granularity == 4, f"Expected G*=4 on {gpus} GPUs"
        assert opt_nv.granularity == 1, f"Naive should stall at G*=1 on {gpus} GPUs"
        assert opt_fg.qps_finegrain > opt_nv.qps_naive * 1.15


def test_node_limited_routing_and_coalescing_dominate():
    cfg = MoEConfig()
    cluster = ClusterSpec(num_gpus=512)
    p16 = simulate_point(16, cluster, cfg)
    p32 = simulate_point(32, cluster, cfg)
    assert p16.a2a_messages_finegrain < p16.a2a_messages_naive
    assert p32.a2a_messages_finegrain < p32.a2a_messages_naive
    assert p16.a2a_ms_finegrain < p16.a2a_ms_naive / 20.0
    assert p32.a2a_ms_finegrain < p32.a2a_ms_naive / 40.0


def test_node_cap_sensitivity_monotonic():
    cfg = MoEConfig()
    cluster = ClusterSpec(num_gpus=256)
    tight = simulate_point(16, cluster, cfg, node_cap=2)
    mid = simulate_point(16, cluster, cfg, node_cap=4)
    loose = simulate_point(16, cluster, cfg, node_cap=8)
    assert tight.a2a_ms_finegrain < mid.a2a_ms_finegrain < loose.a2a_ms_finegrain


def test_determinism_across_repeated_sweeps():
    s1 = run_sweep()
    s2 = run_sweep()
    assert s1 == s2
