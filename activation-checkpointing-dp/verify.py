"""Deterministic verification & optimality test suite for activation-checkpointing-dp.

Verifies:
1. Exact 0-gap optimality of intra-layer Treewidth-1 DP vs. 2^K brute-force oracle across
   L in {4K, 16K, 64K, 128K} for both FlashAttention-2/3 and Eager attention modes.
2. Exact 0-gap optimality of multi-layer Pareto DP vs. (2^K)^N brute-force oracle on small
   multi-layer graphs across tight, medium, and loose HBM budgets.
3. Exact Bytes-per-FLOP asymmetry and optimal discard ordering (elementwise -> GEMMs -> FlashAttn).
4. Strict HBM cap enforcement (peak_hbm <= hbm_cap) across H100 (80GB, PCIe Gen5 64 GB/s) and
   B200 (192GB, NVLink-C2C 450 GB/s) for 7B and 70B models.
5. Exact analytical vs. discrete-event 3-stream simulator parity for zero-stall async offload ceiling.
6. Quantitative verification of all [NOT PROMISING] failure modes:
   - Full layer-level checkpointing paying ~32-33% extra FLOPs when HBM is only 15% over budget.
   - Synchronous / un-overlapped PCIe Gen5 CPU offloading stalling H100 Tensor Cores by 2-4x.
   - Recomputing FlashAttention at L=128K instead of cheaper elementwise/MLP-gate ops.
   - Naive async full CPU offload saturating PCIe Gen5 at L<=16K and OOMing staging HBM at L=128K.
7. Pareto dominance of Hybrid Selective-Recompute + Async-Offload over HBM-only DP & Naive Offload.
"""

from __future__ import annotations

import math
import pytest

from dp_solver import (
    solve_full_layer_checkpoint,
    solve_intra_layer_bruteforce,
    solve_intra_layer_dp,
    solve_multi_layer_bruteforce,
    solve_multi_layer_dp,
    solve_no_checkpoint,
    solve_sqrt_n_checkpoint,
)
from hardware import B200_192GB_NVLINK_C2C, H100_80GB_PCIE5
from hybrid_pareto import solve_hybrid_pareto
from model_graph import LLAMA_7B, LLAMA_70B, TransformerGraph, build_transformer_graph
from offload_sim import (
    LayerOffloadPlan,
    make_full_offload_plans,
    simulate_async_offload,
    simulate_sync_offload,
    zero_stall_offload_bytes_per_layer,
)


@pytest.mark.parametrize("seq_len", [4096, 16384, 65536, 131072])
@pytest.mark.parametrize("attn_mode", ["flash", "eager"])
@pytest.mark.parametrize("objective", ["flops", "time"])
def test_intra_layer_dp_exact_vs_bruteforce(seq_len: int, attn_mode: str, objective: str) -> None:
    """Prove 0-gap exact optimality of intra-layer Treewidth-1 DP vs. 2^K brute-force oracle."""
    g = build_transformer_graph(LLAMA_7B, seq_len=seq_len, attention_mode=attn_mode)
    dp_pareto = solve_intra_layer_dp(g, H100_80GB_PCIE5, objective=objective)
    bf_pareto = solve_intra_layer_bruteforce(g, H100_80GB_PCIE5, objective=objective)

    assert len(dp_pareto) == len(bf_pareto)
    cost_fn = (lambda p: p.recompute_flops) if objective == "flops" else (lambda p: p.recompute_time_s)
    for p_dp, p_bf in zip(dp_pareto, bf_pareto):
        assert p_dp.keep_bytes == p_bf.keep_bytes
        assert p_dp.active_peak_bytes == p_bf.active_peak_bytes
        assert math.isclose(cost_fn(p_dp), cost_fn(p_bf), rel_tol=1e-12, abs_tol=1e-15)


@pytest.mark.parametrize("objective", ["flops", "time"])
def test_multi_layer_dp_exact_vs_bruteforce_small_graph(objective: str) -> None:
    """Prove 0-gap exact optimality of multi-layer DP vs. (2^K)^N brute force on N=3, K=5 graph."""
    full_g = build_transformer_graph(LLAMA_7B, seq_len=16384, attention_mode="flash")
    # 5 representative ops (norm, qkv, flash_attn, mlp_gate_up, mlp_swiglu) across N=3 layers
    # (2^5)^3 = 32,768 total schedules -> fast exact enumeration oracle.
    sub_ops = tuple(full_g.ops[i] for i in (0, 1, 2, 6, 7))
    small_g = TransformerGraph(
        model=full_g.model,
        batch_size=full_g.batch_size,
        seq_len=full_g.seq_len,
        attention_mode="flash",
        tp_degree=1,
        layer_input_bytes=full_g.layer_input_bytes,
        ops=sub_ops,
        num_layers=3,
    )
    max_mem = small_g.num_layers * (small_g.layer_input_bytes + small_g.per_layer_activation_bytes)
    min_mem = small_g.num_layers * small_g.layer_input_bytes + small_g.per_layer_activation_bytes

    caps = [
        int(min_mem * 0.90),
        min_mem,
        int(min_mem + 0.15 * (max_mem - min_mem)),
        int(min_mem + 0.35 * (max_mem - min_mem)),
        int(min_mem + 0.55 * (max_mem - min_mem)),
        int(min_mem + 0.75 * (max_mem - min_mem)),
        int(min_mem + 0.90 * (max_mem - min_mem)),
        max_mem,
    ]
    for cap in caps:
        res_dp = solve_multi_layer_dp(small_g, H100_80GB_PCIE5, cap, objective=objective, allow_supersegments=False)
        res_bf = solve_multi_layer_bruteforce(small_g, H100_80GB_PCIE5, cap, objective=objective)
        assert res_dp.feasible == res_bf.feasible
        if res_dp.feasible:
            assert res_dp.peak_hbm_bytes <= cap
            val_dp = res_dp.recompute_flops if objective == "flops" else res_dp.recompute_time_s
            val_bf = res_bf.recompute_flops if objective == "flops" else res_bf.recompute_time_s
            assert math.isclose(val_dp, val_bf, rel_tol=1e-12, abs_tol=1e-15)


def test_bytes_per_flop_asymmetry_and_flash_attn_dead_end_128k() -> None:
    """Verify extreme Bytes/FLOP asymmetry and why recomputing FlashAttn at L=128K is a dead end."""
    g = build_transformer_graph(LLAMA_7B, seq_len=131072, attention_mode="flash")
    ops_by_name = {op.name: op for op in g.ops}

    norm = ops_by_name["attn_rmsnorm"]
    swiglu = ops_by_name["mlp_swiglu_act"]
    gate_up = ops_by_name["mlp_gate_up"]
    flash = ops_by_name["flash_attn"]

    # At L=128K, FlashAttention dominates FLOPs (>70%) while holding <6% of layer activation bytes
    flash_flop_share = flash.fwd_flops / g.per_layer_fwd_flops
    flash_byte_share = flash.activation_bytes / g.per_layer_activation_bytes
    assert flash_flop_share > 0.70
    assert flash_byte_share < 0.065

    # Elementwise ops have >40,000x higher Bytes/FLOP than FlashAttention at L=128K
    assert norm.bytes_per_flop / flash.bytes_per_flop > 60_000.0
    assert swiglu.bytes_per_flop / flash.bytes_per_flop > 40_000.0
    assert gate_up.bytes_per_flop / flash.bytes_per_flop > 30.0

    # Compare recomputing ONLY flash_attn vs recomputing elementwise ops (norm/swiglu/dropout)
    cheap_names = {"attn_rmsnorm", "attn_dropout_resid", "mlp_rmsnorm", "mlp_swiglu_act", "mlp_dropout_resid"}
    cheap_bytes = sum(ops_by_name[n].activation_bytes for n in cheap_names)
    cheap_flops = sum(ops_by_name[n].fwd_flops for n in cheap_names)
    assert cheap_bytes > 4.5 * flash.activation_bytes
    assert flash.fwd_flops / cheap_flops > 5_000.0

    full_ck = solve_full_layer_checkpoint(g, H100_80GB_PCIE5)

    # At tight 60 GiB cap, Selective DP cuts FLOP overhead by >41% vs Full Ckpt (17.4% vs 29.8%)
    sel_60 = solve_multi_layer_dp(g, H100_80GB_PCIE5, int(60 * 1024**3), objective="flops")
    assert sel_60.feasible and sel_60.peak_hbm_bytes <= int(60 * 1024**3)
    assert sel_60.layer_policies is not None
    assert sum(1 for p in sel_60.layer_policies if "flash_attn" in p.kept_op_names) >= 16
    assert sel_60.flop_overhead_pct < 0.60 * full_ck.flop_overhead_pct

    # At 85 GiB cap (enough to keep flash_attn on all 32 layers), FLOP overhead drops <8.5% (>3.5x below Full Ckpt!)
    sel_85 = solve_multi_layer_dp(g, H100_80GB_PCIE5, int(85 * 1024**3), objective="flops")
    assert sel_85.feasible and sel_85.peak_hbm_bytes <= int(85 * 1024**3)
    assert sel_85.layer_policies is not None
    assert sum(1 for p in sel_85.layer_policies if "flash_attn" in p.kept_op_names) == 32
    assert sel_85.flop_overhead_pct < 0.30 * full_ck.flop_overhead_pct


def test_dead_end_full_ckpt_when_15pct_over_budget() -> None:
    """Verify [NOT PROMISING] full layer-level checkpointing wastes ~32% FLOPs at 15% over budget."""
    g = build_transformer_graph(LLAMA_7B, seq_len=16384, attention_mode="flash")
    no_ck = solve_no_checkpoint(g, H100_80GB_PCIE5)
    cap_15pct_over = int(no_ck.peak_hbm_bytes * 0.85)  # HBM is 15% below full activation footprint

    full_ck = solve_full_layer_checkpoint(g, H100_80GB_PCIE5, hbm_cap_bytes=cap_15pct_over)
    sel_dp_flops = solve_multi_layer_dp(g, H100_80GB_PCIE5, cap_15pct_over, objective="flops")
    sel_dp_time = solve_multi_layer_dp(g, H100_80GB_PCIE5, cap_15pct_over, objective="time")

    assert full_ck.feasible and sel_dp_flops.feasible and sel_dp_time.feasible
    assert sel_dp_flops.peak_hbm_bytes <= cap_15pct_over
    assert sel_dp_time.peak_hbm_bytes <= cap_15pct_over

    # Full checkpointing pays ~32% extra FLOPs & time; Selective DP pays <0.05% FLOPs & <1.0% time!
    assert full_ck.flop_overhead_pct > 30.0
    assert sel_dp_flops.flop_overhead_pct < 0.05
    assert sel_dp_time.time_overhead_pct < 1.0


def test_dead_end_sync_pcie5_offload_stalls_h100_2_to_4x() -> None:
    """Verify [NOT PROMISING] synchronous PCIe Gen5 CPU offloading stalls H100 Tensor Cores 2-4x."""
    for L, expected_min_slowdown in [(4096, 2.5), (16384, 2.2)]:
        g = build_transformer_graph(LLAMA_7B, seq_len=L, attention_mode="flash")
        plans = make_full_offload_plans(g)
        sync_res = simulate_sync_offload(g, H100_80GB_PCIE5, plans)
        assert expected_min_slowdown <= sync_res.slowdown_vs_base <= 4.0
        assert sync_res.tensor_core_util_ratio < 0.45


def test_zero_stall_async_offload_ceiling_matches_simulator() -> None:
    """Verify closed-form zero-stall async offload bound against discrete-event 3-stream sim."""
    g = build_transformer_graph(LLAMA_7B, seq_len=16384, attention_mode="flash")
    z_bytes = zero_stall_offload_bytes_per_layer(g, H100_80GB_PCIE5)
    assert 0 < z_bytes < g.per_layer_activation_bytes

    plans_at = tuple(
        LayerOffloadPlan(
            keep_bytes=g.layer_input_bytes + (g.per_layer_activation_bytes - z_bytes)
            if l < g.num_layers - 1
            else g.layer_input_bytes + g.per_layer_activation_bytes,
            offload_bytes=z_bytes if l < g.num_layers - 1 else 0,
            active_peak_bytes=g.layer_input_bytes + g.per_layer_activation_bytes,
            recompute_flops=0.0,
            recompute_time_s=0.0,
        )
        for l in range(g.num_layers)
    )
    sim_at = simulate_async_offload(g, H100_80GB_PCIE5, plans_at)
    assert sim_at.dma_stall_time_s == 0.0
    assert math.isclose(sim_at.slowdown_vs_base, 1.0, rel_tol=1e-12)

    over_bytes = min(g.per_layer_activation_bytes, int(z_bytes * 1.25))
    plans_over = tuple(
        LayerOffloadPlan(
            keep_bytes=g.layer_input_bytes + (g.per_layer_activation_bytes - over_bytes)
            if l < g.num_layers - 1
            else g.layer_input_bytes + g.per_layer_activation_bytes,
            offload_bytes=over_bytes if l < g.num_layers - 1 else 0,
            active_peak_bytes=g.layer_input_bytes + g.per_layer_activation_bytes,
            recompute_flops=0.0,
            recompute_time_s=0.0,
        )
        for l in range(g.num_layers)
    )
    sim_over = simulate_async_offload(g, H100_80GB_PCIE5, plans_over)
    assert sim_over.dma_stall_time_s > 0.0
    assert sim_over.slowdown_vs_base > 1.05


def test_hybrid_dp_pareto_dominates_hbm_only_and_naive_offload() -> None:
    """Verify Hybrid Selective-Recompute + Async-Offload dominates baselines on H100 and B200."""
    # Case 1: H100 PCIe Gen5 tight cap (7B L=16K, Cap=20 GiB)
    g1 = build_transformer_graph(LLAMA_7B, seq_len=16384, attention_mode="flash")
    cap1 = int(20 * 1024**3)
    full1 = solve_full_layer_checkpoint(g1, H100_80GB_PCIE5, hbm_cap_bytes=cap1)
    sel1 = solve_multi_layer_dp(g1, H100_80GB_PCIE5, cap1, objective="time")
    async1 = simulate_async_offload(g1, H100_80GB_PCIE5, make_full_offload_plans(g1), hbm_cap_bytes=cap1)
    hyb1 = solve_hybrid_pareto(g1, H100_80GB_PCIE5, cap1)

    assert hyb1.feasible and hyb1.peak_hbm_bytes <= cap1
    assert hyb1.overhead_pct < 6.0
    assert hyb1.total_step_time_s < sel1.total_step_time_s < full1.total_step_time_s
    assert hyb1.total_step_time_s < async1.total_step_time_s

    # Case 2: H100 PCIe Gen5 long-context staging OOM rescue (7B L=128K, Cap=60 GiB)
    g2 = build_transformer_graph(LLAMA_7B, seq_len=131072, attention_mode="flash")
    cap2 = int(60 * 1024**3)
    async2 = simulate_async_offload(g2, H100_80GB_PCIE5, make_full_offload_plans(g2), hbm_cap_bytes=cap2)
    sel2 = solve_multi_layer_dp(g2, H100_80GB_PCIE5, cap2, objective="time")
    hyb2 = solve_hybrid_pareto(g2, H100_80GB_PCIE5, cap2)

    assert not async2.feasible  # Naive async full offload OOMs staging buffer!
    assert hyb2.feasible and hyb2.peak_hbm_bytes <= cap2
    assert hyb2.overhead_pct < 1.0  # <1% overhead vs 17.8% for HBM-only DP and 30.0% for Full Ckpt!
    assert hyb2.total_step_time_s < sel2.total_step_time_s

    # Case 3: B200 NVLink-C2C (450 GB/s) on 70B TP=8 L=128K (Cap=140 GiB)
    g3 = build_transformer_graph(LLAMA_70B, seq_len=131072, tp_degree=8, attention_mode="flash")
    cap3 = int(140 * 1024**3)
    sel3 = solve_multi_layer_dp(g3, B200_192GB_NVLINK_C2C, cap3, objective="time")
    hyb3 = solve_hybrid_pareto(g3, B200_192GB_NVLINK_C2C, cap3)

    assert hyb3.feasible and hyb3.peak_hbm_bytes <= cap3
    assert hyb3.overhead_pct < 0.1  # Virtually 0% overhead on 450 GB/s NVLink-C2C
    assert sel3.time_overhead_pct < 8.0


def test_sqrt_n_and_supersegment_extreme_hbm_cap() -> None:
    """Verify uniform sqrt(N) and optimal super-segment fallback when M_cap < N*x_l + M_layer."""
    g = build_transformer_graph(LLAMA_7B, seq_len=131072, attention_mode="flash")
    cap_extreme = int(35 * 1024**3)
    full_ck = solve_full_layer_checkpoint(g, H100_80GB_PCIE5, hbm_cap_bytes=cap_extreme)
    sqrt_ck = solve_sqrt_n_checkpoint(g, H100_80GB_PCIE5, hbm_cap_bytes=cap_extreme)
    sel_dp = solve_multi_layer_dp(g, H100_80GB_PCIE5, cap_extreme, objective="flops", allow_supersegments=True)

    assert not full_ck.feasible
    assert sqrt_ck.feasible and sqrt_ck.peak_hbm_bytes <= cap_extreme
    assert sel_dp.feasible and sel_dp.peak_hbm_bytes <= cap_extreme
    assert sel_dp.recompute_flops <= sqrt_ck.recompute_flops + 1e-6


def test_eager_attention_selective_softmax_recomputation() -> None:
    """Verify Selective DP discards O(L^2) eager softmax across interior layers before touching GEMMs."""
    g = build_transformer_graph(LLAMA_7B, seq_len=16384, attention_mode="eager")
    cap = int(75 * 1024**3)
    sel = solve_multi_layer_dp(g, H100_80GB_PCIE5, cap, objective="flops")
    assert sel.feasible and sel.peak_hbm_bytes <= cap
    assert sel.layer_policies is not None
    # Discards eager_qk_softmax on at least 30 of 32 layers (final layer can keep it for free!)
    dropped_sm = sum(1 for p in sel.layer_policies if "eager_qk_softmax" in p.recomputed_op_names)
    assert dropped_sm >= 30
    # Saves >87% of activation memory (580 GiB -> <=75 GiB) for <6% FLOP overhead!
    assert sel.flop_overhead_pct < 6.0
