"""Thorough pytest suite for L2Swizzle-TileOpt (compiler-polyhedral-tiling-l2-swizzle)."""

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import sim


def test_lru_cache_exact_eviction_and_hit_accounting():
    cache = sim.LRUCache(capacity_bytes=100)
    assert not cache.access(("A", 0, 0), 60)
    assert not cache.access(("B", 0, 0), 40)
    assert cache.used == 100
    assert cache.access(("A", 0, 0), 60)  # Hit -> A becomes MRU, B is LRU
    assert not cache.access(("B", 1, 0), 40)  # Evicts B0, keeps A0
    assert cache.access(("A", 0, 0), 60)  # Still resident!
    assert cache.hits == 2
    assert cache.misses == 3
    assert cache.miss_bytes == 140


def test_cta_order_bijection_all_policies():
    gm, gn = 16, 12
    expected = {(m, n) for m in range(gm) for n in range(gn)}
    for policy in sim.POLICIES:
        order = sim.generate_cta_order(gm, gn, policy, group_m=4)
        assert len(order) == gm * gn
        assert set(order) == expected


def test_optimal_group_m_respects_l2_capacity():
    for sname, shape in sim.GEMM_SHAPES.items():
        g_star = sim.choose_optimal_group_m(shape, l2_bytes=sim.H100_L2_BYTES)
        assert 1 <= g_star <= (shape.M + shape.bm - 1) // shape.bm
        group_a_bytes = g_star * shape.bm * shape.K * sim.BF16_BYTES
        assert group_a_bytes < sim.H100_L2_BYTES, f"G*={g_star} overflows L2 on {sname}"


def test_l2swizzle_dominates_all_baselines_every_shape():
    data = sim.run_all_benchmarks()
    for sname, sdata in data["shapes"].items():
        opt = sdata["l2swizzle_tileopt"]
        for base in ("row_major", "col_major", "naive_oversized_g"):
            assert opt["dram_traffic_mb"] < sdata[base]["dram_traffic_mb"], (
                f"l2swizzle_tileopt did not beat {base} on {sname}"
            )
            assert opt["l2_hit_rate"] > sdata[base]["l2_hit_rate"]


def test_square_and_massive_dram_reduction_targets():
    data = sim.run_all_benchmarks()["shapes"]
    assert data["square_8192"]["l2swizzle_tileopt"]["dram_reduction_vs_row_major"] > 1.75
    assert data["wide_vocab_4096x16384"]["l2swizzle_tileopt"]["dram_reduction_vs_row_major"] > 3.10
    assert data["massive_12288"]["l2swizzle_tileopt"]["dram_reduction_vs_row_major"] > 2.50


def test_graveyard_oversized_swizzle_and_directional_thrashing():
    data = sim.run_all_benchmarks()["shapes"]
    # Column-major collapses on tall_prefill
    assert data["tall_prefill_16384x4096"]["col_major"]["l2_hit_rate"] < 0.70
    # Row-major collapses on wide_vocab
    assert data["wide_vocab_4096x16384"]["row_major"]["l2_hit_rate"] < 0.70
    # Naive oversized group regresses below row-major on tall_prefill
    assert (
        data["tall_prefill_16384x4096"]["naive_oversized_g"]["dram_traffic_mb"]
        > data["tall_prefill_16384x4096"]["row_major"]["dram_traffic_mb"]
    )


def test_rectangular_skinny_tile_penalty():
    diag = sim.run_rectangular_tile_diagnostic()
    assert abs(diag["square_ai_flops_per_byte"] - 64.0) < 1e-9
    assert diag["rect_ai_flops_per_byte"] < 31.0
    assert abs(diag["perimeter_ratio_rect_over_sq"] - 2.125) < 1e-9
    assert diag["rect_dram_mb"] > 1.85 * diag["square_dram_mb"]


def test_deterministic_reproducibility():
    r1 = sim.simulate_gemm_l2(sim.GEMM_SHAPES["square_8192"], "l2swizzle_tileopt")
    r2 = sim.simulate_gemm_l2(sim.GEMM_SHAPES["square_8192"], "l2swizzle_tileopt")
    assert r1 == r2
