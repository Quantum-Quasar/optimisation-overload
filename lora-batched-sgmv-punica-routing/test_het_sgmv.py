"""Unit and numerical-parity tests for `lora-batched-sgmv-punica-routing`."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from sim import (  # noqa: E402
    HardwareConfig,
    RANKS,
    adapter_size_bytes,
    build_value_density_pinned_set,
    generate_zipf_workload,
    naive_lora_reference,
    padded_uniform_rank_forward,
    run_adapter_scale_sweep,
    sgmv_heterogeneous_forward,
    simulate_method,
    verify_exact_sgmv_numerical_parity,
)


def test_exact_sgmv_and_padded_fp64_parity() -> None:
    par = verify_exact_sgmv_numerical_parity(seed=2025)
    assert par["sgmv_max_err"] < 1e-12
    assert par["padded_max_err"] < 1e-12
    assert par["padding_inflation_ratio"] > 1.5


def test_sgmv_handles_single_adapter_and_all_unique_adapters() -> None:
    rng = np.random.default_rng(11)
    d = 64
    W_base = rng.standard_normal((d, d)) * 0.02
    A_list = [rng.standard_normal((r, d)) * 0.05 for r in RANKS]
    B_list = [rng.standard_normal((d, r)) * 0.05 for r in RANKS]
    scales = [16.0 / r for r in RANKS]
    X = rng.standard_normal((16, d))

    # Case 1: all requests hit single adapter 0 (r=8)
    ids_single = [0] * 16
    y_ref = naive_lora_reference(X, W_base, ids_single, A_list, B_list, scales)
    y_sgmv, work = sgmv_heterogeneous_forward(X, W_base, ids_single, A_list, B_list, scales)
    assert np.max(np.abs(y_sgmv - y_ref)) < 1e-12
    assert work == 16 * 8

    # Case 2: uniform mix across all 4 ranks
    ids_mix = [i % 4 for i in range(16)]
    y_ref2 = naive_lora_reference(X, W_base, ids_mix, A_list, B_list, scales)
    y_sgmv2, work2 = sgmv_heterogeneous_forward(X, W_base, ids_mix, A_list, B_list, scales)
    y_pad2, pad_work2 = padded_uniform_rank_forward(X, W_base, ids_mix, A_list, B_list, scales, r_max=64)
    assert np.max(np.abs(y_sgmv2 - y_ref2)) < 1e-12
    assert np.max(np.abs(y_pad2 - y_ref2)) < 1e-12
    assert work2 == 4 * (8 + 16 + 32 + 64)
    assert pad_work2 == 16 * 64


def test_adapter_size_scales_linearly_with_rank() -> None:
    hw = HardwareConfig()
    s8 = adapter_size_bytes(8, hw)
    s16 = adapter_size_bytes(16, hw)
    s32 = adapter_size_bytes(32, hw)
    s64 = adapter_size_bytes(64, hw)
    assert s16 == 2 * s8
    assert s32 == 4 * s8
    assert s64 == 8 * s8


def test_value_density_pinning_respects_hbm_budget() -> None:
    hw = HardwareConfig(hbm_cache_budget_gb=2.0)
    ranks, probs, _ = generate_zipf_workload(num_adapters=500, num_batches=10, batch_size=32, seed=7)
    pinned = build_value_density_pinned_set(ranks, probs, hw)
    total_pinned_bytes = sum(adapter_size_bytes(int(ranks[i]), hw) for i in pinned)
    assert total_pinned_bytes <= int(hw.hbm_cache_budget_gb * (1024.0 ** 3))
    assert len(pinned) > 0


def test_value_density_pinning_beats_lru_under_zipf() -> None:
    sweep = run_adapter_scale_sweep(adapter_counts=(500, 1000, 2000))
    for n_ad in (500, 1000, 2000):
        het_hit = sweep[n_ad]["hetsgmv_loracache"].cache_hit_rate
        lru_hit = sweep[n_ad]["padded_uniform_rank"].cache_hit_rate
        assert het_hit > lru_hit + 0.12


def test_hetsgmv_dominates_all_baselines_across_scales() -> None:
    sweep = run_adapter_scale_sweep(adapter_counts=(100, 500, 1000, 2000))
    for n_ad, m in sweep.items():
        het = m["hetsgmv_loracache"]
        assert het.padding_waste_ratio == pytest.approx(1.0, abs=1e-12)
        assert het.avg_step_latency_ms < m["padded_uniform_rank"].avg_step_latency_ms
        assert het.avg_step_latency_ms < m["nocache_pcie_streaming"].avg_step_latency_ms
        assert het.avg_step_latency_ms < m["naive_sequential"].avg_step_latency_ms
        assert het.throughput_tok_per_s > m["padded_uniform_rank"].throughput_tok_per_s


def test_naive_sequential_launch_wall_and_nocache_pcie_wall() -> None:
    sweep = run_adapter_scale_sweep(adapter_counts=(2000,))
    m = sweep[2000]
    assert m["naive_sequential"].launch_overhead_ms > 75.0
    assert m["nocache_pcie_streaming"].cache_hit_rate == 0.0
    assert m["nocache_pcie_streaming"].pcie_exposed_ms > 30.0
    assert m["hetsgmv_loracache"].pcie_exposed_ms < 0.25 * m["nocache_pcie_streaming"].pcie_exposed_ms


def test_padded_uniform_rank_waste_exceeds_3x_at_large_n() -> None:
    sweep = run_adapter_scale_sweep(adapter_counts=(1000, 2000))
    assert sweep[1000]["padded_uniform_rank"].padding_waste_ratio > 3.0
    assert sweep[2000]["padded_uniform_rank"].padding_waste_ratio > 3.0


def test_simulator_determinism() -> None:
    hw = HardwareConfig()
    ranks, probs, batches = generate_zipf_workload(500, 40, 64, zipf_alpha=1.1, seed=123)
    r1 = simulate_method("hetsgmv_loracache", ranks, probs, batches, hw, 1.1)
    r2 = simulate_method("hetsgmv_loracache", ranks, probs, batches, hw, 1.1)
    assert r1 == r2
