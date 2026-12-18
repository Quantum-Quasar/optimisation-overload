"""Unit, numerical-parity, roofline, and adversarial-falsification tests for lora-multi-tenant-serving."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import (
    B200_SXM,
    H100_SXM5,
    LLAMA3_70B,
    LLAMA3_8B,
    generate_heterogeneous_ranks,
    lora_arithmetic_intensity,
    merged_hbm_oom_threshold,
    padding_waste_ratio,
    zipf_probabilities,
)
from exact_sgmv import (
    LoRAAdapterWeights,
    UnifiedPagedAdapterPool,
    forward_exact_sgmv,
    forward_merged_reference,
    forward_unmerged_per_request,
    run_exact_sgmv_parity_suite,
)
from serving_sim import (
    ServingConfig,
    generate_request_trace,
    run_belady_cyclic_thrashing_probe,
    simulate_policy,
)


def test_exact_sgmv_fp64_parity_and_12sigma_outliers() -> None:
    res = run_exact_sgmv_parity_suite(d_in=256, d_out=256, num_adapters=16, batch_size=128, seed=42)
    assert res["fp64_max_abs_err_sgmv_vs_merged"] < 1e-13
    assert res["fp64_max_abs_err_sgmv_vs_unmerged"] < 1e-13
    assert res["fp64_adversarial_12sigma_max_abs_err"] < 1e-13
    assert res["padding_waste_avoided_x"] > 2.0


def test_exact_sgmv_mixed_rank_edge_cases() -> None:
    """Single-token segments, duplicate adapters, and all 4 ranks {8, 16, 32, 64}."""
    rng = np.random.default_rng(123)
    d_in, d_out = 96, 64
    W = rng.standard_normal((d_out, d_in)) / np.sqrt(d_in)
    ranks = [8, 16, 32, 64]
    adapters = {
        i: LoRAAdapterWeights(
            adapter_id=i,
            rank=r,
            alpha=float(r),
            A=rng.standard_normal((r, d_in)) / np.sqrt(d_in),
            B=rng.standard_normal((d_out, r)) / np.sqrt(r),
        )
        for i, r in enumerate(ranks)
    }
    pool = UnifiedPagedAdapterPool.from_adapters(list(adapters.values()), dtype=np.float64)
    token_ids = np.array([3, 0, 2, 0, 1, 3, 0, 2, 2], dtype=np.int64)
    x = rng.standard_normal((len(token_ids), d_in))

    y_merged = forward_merged_reference(x, W, adapters, token_ids)
    y_unmerged = forward_unmerged_per_request(x, W, adapters, token_ids)
    y_sgmv, stats = forward_exact_sgmv(x, W, pool, token_ids)

    assert np.max(np.abs(y_sgmv - y_merged)) < 1e-13
    assert np.max(np.abs(y_sgmv - y_unmerged)) < 1e-13
    assert stats["num_segments"] == 4.0


def test_falsification_1_weight_merged_oom() -> None:
    max_fit_h100_70b_fp8, _ = merged_hbm_oom_threshold(H100_SXM5, LLAMA3_70B, dtype_bytes=1)
    max_fit_b200_70b_bf16, _ = merged_hbm_oom_threshold(B200_SXM, LLAMA3_70B, dtype_bytes=2)
    assert max_fit_h100_70b_fp8 == 1  # OOM at A >= 2
    assert max_fit_b200_70b_bf16 == 1  # OOM at A >= 2

    cfg = ServingConfig(
        gpu=B200_SXM, model=LLAMA3_70B, num_adapters=2, zipf_skew=1.2, num_requests=100, seed=42
    )
    m = simulate_policy(cfg, "merged_static")
    assert m.oom is True
    assert "HBM OOM" in m.oom_reason


def test_falsification_2_heterogeneous_padding_waste() -> None:
    ranks = generate_heterogeneous_ranks(1000, seed=49)
    assert padding_waste_ratio(np.full(100, 8)) == pytest.approx(1.0)
    # Mix of r=8 and r=64 (99% r=8, 1% r=64) -> ~7.5x waste
    mostly_r8 = np.array([8] * 99 + [64])
    assert padding_waste_ratio(mostly_r8) > 7.4
    # Realistic heterogeneous distribution -> >3x waste
    assert padding_waste_ratio(ranks) > 3.0
    w_zipf = zipf_probabilities(1000, 1.2)
    assert padding_waste_ratio(ranks, w_zipf) > 3.5


def test_arithmetic_intensity_monotone_in_batch() -> None:
    ai_1 = lora_arithmetic_intensity(LLAMA3_70B, rank=32, adapter_batch_size=1, dtype_bytes=2)
    ai_16 = lora_arithmetic_intensity(LLAMA3_70B, rank=32, adapter_batch_size=16, dtype_bytes=2)
    ai_64 = lora_arithmetic_intensity(LLAMA3_70B, rank=32, adapter_batch_size=64, dtype_bytes=2)
    assert ai_1 < 1.0
    assert ai_16 > 10.0 * ai_1
    assert ai_64 > ai_16


def test_falsification_3_unbounded_affinity_starvation() -> None:
    cfg = ServingConfig(
        gpu=H100_SXM5,
        model=LLAMA3_8B,
        num_adapters=1000,
        zipf_skew=0.0,
        num_requests=1000,
        arrival_rate_rps=400.0,
        slo_wait_slack_ms=15.0,
        affinity_target_batch=16,
        ttft_slo_ms=500.0,
        seed=42,
    )
    trace = generate_request_trace(cfg)
    m_unb = simulate_policy(cfg, "unbounded_affinity", trace)
    m_rc = simulate_policy(cfg, "rank_coalesce_lora", trace)
    assert m_unb.p99_ttft_ms > 2000.0
    assert m_unb.slo_attainment_pct < 20.0
    assert m_rc.p99_ttft_ms < 500.0
    assert m_rc.slo_attainment_pct == 100.0


def test_falsification_4_belady_cyclic_lru_thrashing() -> None:
    probe = run_belady_cyclic_thrashing_probe(H100_SXM5, LLAMA3_8B, pool_adapters=16, rank=32, cycles=40)
    assert probe["lru_hit_rate"] == 0.0
    assert probe["csf_pin_hit_rate"] == pytest.approx(16.0 / 17.0, abs=1e-9)
    assert probe["swap_stall_reduction_x"] == pytest.approx(17.0, abs=1e-9)


def test_rank_coalesce_lora_beats_slora_and_punica_under_skew() -> None:
    cfg = ServingConfig(
        gpu=H100_SXM5,
        model=LLAMA3_8B,
        num_adapters=1000,
        zipf_skew=1.2,
        num_requests=1500,
        arrival_rate_rps=2500.0,
        max_batch_tokens=64,
        adapter_pool_gb=4.0,
        slo_wait_slack_ms=10.0,
        seed=42,
    )
    trace = generate_request_trace(cfg)
    m_pn = simulate_policy(cfg, "punica_sgmv", trace)
    m_sl = simulate_policy(cfg, "slora_unified", trace)
    m_rc = simulate_policy(cfg, "rank_coalesce_lora", trace)

    assert m_rc.throughput_tok_s > 1.4 * m_sl.throughput_tok_s
    assert m_rc.throughput_tok_s > 1.7 * m_pn.throughput_tok_s
    assert m_rc.cache_hit_rate > m_sl.cache_hit_rate
    assert m_rc.padding_waste_x == pytest.approx(1.0, abs=1e-9)
    assert m_pn.padding_waste_x > 3.0


def test_simulator_determinism() -> None:
    cfg = ServingConfig(
        gpu=H100_SXM5, model=LLAMA3_8B, num_adapters=100, zipf_skew=1.2, num_requests=500, seed=77
    )
    m1 = simulate_policy(cfg, "rank_coalesce_lora")
    m2 = simulate_policy(cfg, "rank_coalesce_lora")
    assert m1 == m2
