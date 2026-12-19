"""Pytest suite for Lean 4 Hong-Kung I/O Complexity & Cache-Oblivious Recursive GEMM."""

import numpy as np
import pytest

import sim
import verify


def test_lean4_proofs_compile_pure_init() -> None:
    count = verify.verify_lean_proofs()
    assert count >= 16


def test_loomis_whitney_random_3d_subsets() -> None:
    rng = np.random.default_rng(1234)
    for _ in range(50):
        cube = rng.integers(0, 2, size=(6, 6, 6))
        v = int(cube.sum())
        p_xy = int(cube.any(axis=2).sum())
        p_yz = int(cube.any(axis=0).sum())
        p_xz = int(cube.any(axis=1).sum())
        assert v * v <= p_xy * p_yz * p_xz


def test_cache_oblivious_exact_gemm_output() -> None:
    rng = np.random.default_rng(55)
    A = rng.standard_normal((32, 32))
    B = rng.standard_normal((32, 32))
    cache = sim.LRUCacheSim(M=256, B=4)
    C_co = sim.run_cache_oblivious_rec(A, B, cache, base=4)
    C_ref = A @ B
    assert float(np.max(np.abs(C_co - C_ref))) < 1e-12


def test_red_blue_pebble_phase_work_bound() -> None:
    rng = np.random.default_rng(77)
    A = rng.standard_normal((32, 32))
    B = rng.standard_normal((32, 32))
    for M in (64, 256, 1024):
        cache = sim.LRUCacheSim(M=M, B=4)
        sim.run_cache_oblivious_rec(A, B, cache, base=4)
        assert cache.max_phase_work <= (2.0 * M) ** 1.5


def test_all_schedules_satisfy_hong_kung_lower_bound() -> None:
    data = sim.run_all_benchmarks(N=32, B=4)
    for r in data["levels"]:
        q_lb = r["q_hong_kung_lb"]
        assert r["q_naive"] >= q_lb
        assert r["q_fixed_b4"] >= q_lb
        assert r["q_fixed_b16"] >= q_lb
        assert r["q_cache_oblivious"] >= q_lb


def test_multilevel_cache_oblivious_optimality_without_tuning() -> None:
    data = sim.run_all_benchmarks(N=64, B=4)
    ratios = [r["co_over_hong_kung_ratio"] for r in data["levels"]]
    # Same unchanging algorithm stays within ~12x of Hong-Kung across 64x cache range
    assert max(ratios) < 13.0
    assert max(ratios) / min(ratios) < 1.05


def test_sqrt_m_scaling_law_exact() -> None:
    data = sim.run_all_benchmarks(N=64, B=4)
    qs = [r["q_cache_oblivious"] for r in data["levels"]]
    # M quadruples at each step -> Q must drop by ~2.0x (sqrt(4))
    for i in range(len(qs) - 1):
        assert 1.9 <= qs[i] / qs[i + 1] <= 2.1


def test_fixed_tile_thrashing_vs_underutilization() -> None:
    data = sim.run_all_benchmarks(N=64, B=4)
    diag = data["diagnostics"]
    # b=16 thrashes at M=64 (3*16^2 = 768 > 64)
    assert diag["fixed_b16_thrash_over_co_at_M64_x"] > 2.0
    # b=4 under-utilizes M=4096
    assert diag["fixed_b4_underutil_over_co_at_M4096_x"] > 4.0
    # Naive suffers massive blowup
    assert diag["naive_over_co_at_M4096_x"] > 15.0


def test_deterministic_reproducibility() -> None:
    r1 = sim.run_all_benchmarks(N=32, B=4, seed=123)
    r2 = sim.run_all_benchmarks(N=32, B=4, seed=123)
    assert r1 == r2
