"""Comprehensive unit tests for Problem 9 (MPK SM-Level Scheduler & DP Bucketization)."""

from __future__ import annotations

import numpy as np
import pytest

from bucket_dp import (
    estimate_bucket_vram_gb,
    evaluate_buckets,
    generate_token_distribution,
    make_linear_buckets,
    make_power_of_2_buckets,
    solve_buckets_dp_balanced_dnc,
    solve_buckets_dp_exact_dnc,
    solve_buckets_dp_quadratic,
)
from hardware_models import B200_SXM, H100_SXM5, LLAMA3_8B_TP1, LLAMA3_70B_TP8, compute_occupancy_and_spill
from hybrid_partition import all_contiguous_partitions, estimate_fused_group_resources, evaluate_hybrid_strategies
from sim_gpu import simulate_layer
from spill_analysis import run_phase_transition_sweep


def test_occupancy_and_spill_physics() -> None:
    """Verify 168-reg warp-group cliff, 255-reg spill wall, and Blackwell TMEM relief."""
    low = compute_occupancy_and_spill(H100_SXM5, regs_demand=64, smem_kb=64.0)
    mid = compute_occupancy_and_spill(H100_SXM5, regs_demand=168, smem_kb=164.0)
    cliff = compute_occupancy_and_spill(H100_SXM5, regs_demand=184, smem_kb=164.0)
    spill = compute_occupancy_and_spill(H100_SXM5, regs_demand=296, smem_kb=220.0)

    assert low.regs_spilled == 0
    assert mid.active_warps_per_sm == 12  # 384-thread CTA fits at 168 regs
    assert cliff.active_warps_per_sm == 8  # Drops warp-group above 168 regs
    assert spill.regs_spilled == 296 - 255
    assert spill.effective_slowdown > cliff.effective_slowdown > mid.effective_slowdown > low.effective_slowdown
    assert spill.residual_l1_kb <= 36.0
    assert spill.spill_l1_hit_rate < 0.9

    # Blackwell TMEM relieves register pressure relative to H100 at same demand
    b200_hi = compute_occupancy_and_spill(B200_SXM, regs_demand=255, smem_kb=196.0)
    h100_hi = compute_occupancy_and_spill(H100_SXM5, regs_demand=255, smem_kb=196.0)
    assert b200_hi.effective_slowdown < h100_hi.effective_slowdown


def test_pathway_a_simulator_ordering() -> None:
    """Verify tuned MPK beats Piecewise CG and Eager on launch-bound B=1 decode."""
    eager = simulate_layer("eager", H100_SXM5, LLAMA3_70B_TP8, num_tokens=1, kv_len=2048, launch_overhead_us=5.0)
    pw_cg = simulate_layer("piecewise_cg", H100_SXM5, LLAMA3_70B_TP8, num_tokens=1, kv_len=2048, launch_overhead_us=5.0)
    mpk = simulate_layer(
        "mpk", H100_SXM5, LLAMA3_70B_TP8, num_tokens=1, kv_len=2048, launch_overhead_us=5.0, mpk_regs_demand=144, mpk_smem_kb=144.0
    )

    assert mpk.total_time_us < pw_cg.total_time_us < eager.total_time_us
    assert mpk.hbm_bytes_saved_sram > 0.0
    assert mpk.launch_overhead_us < pw_cg.launch_overhead_us < eager.launch_overhead_us
    assert 0.0 < mpk.sm_utilization <= 1.0


def test_pathway_b_phase_transition_exists() -> None:
    """Verify exact phase transition where high register/SMEM pressure makes MPK lose to Piecewise CG."""
    res = run_phase_transition_sweep(
        gpu=H100_SXM5,
        model=LLAMA3_70B_TP8,
        num_tokens=1,
        kv_len=2048,
        is_prefill=False,
        reg_values=[96, 144, 168, 184, 240, 255, 288],
        smem_values=[112.0, 212.0],
    )
    cross = res["crossover_reg_by_smem_kb"]
    assert cross[212.0] is not None
    assert 168 < cross[212.0] <= 255


def test_pathway_c_dnc_dp_matches_quadratic_exact() -> None:
    """Verify O(K M log M) Divide-and-Conquer DP matches O(K M^2) reference DP to 1e-10."""
    x, p = generate_token_distribution("mixed_serving", max_tokens=256)
    for k in [1, 4, 8, 12]:
        b_dnc, cost_dnc = solve_buckets_dp_exact_dnc(x, p, k)
        b_quad, cost_quad = solve_buckets_dp_quadratic(x, p, k)
        assert abs(cost_dnc - cost_quad) < 1e-10
        assert len(b_dnc) == k
        assert b_dnc[-1] == 256
        assert b_dnc == sorted(set(b_dnc))


def test_pathway_c_dp_beats_baselines() -> None:
    """Verify DP-Optimal and DP-Balanced beat Power-of-2 and Linear buckets on padding waste."""
    x, p = generate_token_distribution("mixed_serving", max_tokens=4096)
    k = 16
    b_dp, _ = solve_buckets_dp_exact_dnc(x, p, k)
    b_bal, _ = solve_buckets_dp_balanced_dnc(x, p, k, rel_weight=0.25)
    b_p2 = make_power_of_2_buckets(4096, num_buckets=k)
    b_lin = make_linear_buckets(4096, num_buckets=k)

    ev_dp = evaluate_buckets("DP", b_dp, x, p)
    ev_bal = evaluate_buckets("DP-Bal", b_bal, x, p)
    ev_p2 = evaluate_buckets("P2", b_p2, x, p)
    ev_lin = evaluate_buckets("Lin", b_lin, x, p)

    assert ev_dp.padding_waste_pct < ev_p2.padding_waste_pct
    assert ev_dp.padding_waste_pct < ev_lin.padding_waste_pct
    assert ev_bal.padding_waste_pct < ev_p2.padding_waste_pct
    assert ev_bal.mean_relative_waste_pct < ev_dp.mean_relative_waste_pct
    assert estimate_bucket_vram_gb(b_dp) > 0.0


def test_pathway_d_hybrid_partitioning() -> None:
    """Verify 128 partitions, H100 4-way register-safe partition, and B200 2-way >85% capture."""
    assert len(all_contiguous_partitions(8)) == 128
    r_mono, s_mono = estimate_fused_group_resources(tuple(range(8)))
    r_pre, s_pre = estimate_fused_group_resources((0, 1, 2))
    assert r_mono > r_pre
    assert s_mono >= s_pre

    # H100: Best dynamic-Attn-safe partition stays <=168 regs, 0 spills, beats Piecewise CG & MPK-Real
    res_h100 = evaluate_hybrid_strategies(H100_SXM5, LLAMA3_70B_TP8, num_tokens=1, kv_len=2048, is_prefill=False)
    best_safe_h100 = res_h100["best_dynamic_attn_safe_partition"]
    assert best_safe_h100["dynamic_attn_isolated"] is True
    assert best_safe_h100["max_regs_spilled"] == 0
    assert best_safe_h100["max_regs"] <= 168
    assert best_safe_h100["time_us"] < res_h100["baselines"]["piecewise_cg_us"]
    assert best_safe_h100["time_us"] < res_h100["baselines"]["mpk_realistic_us"]
    assert best_safe_h100["ideal_mpk_gain_captured_pct"] > 70.0

    # B200 (with TMEM): 2-way Hybrid-2 captures >85% of idealized MPK speedup with 0 spills
    res_b200 = evaluate_hybrid_strategies(B200_SXM, LLAMA3_70B_TP8, num_tokens=1, kv_len=2048, is_prefill=False)
    h2_b200 = res_b200["named_hybrids"][1]
    assert h2_b200["max_regs_spilled"] == 0
    assert h2_b200["ideal_mpk_gain_captured_pct"] > 85.0
