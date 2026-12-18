"""Deterministic verification suite and claim.json validator for wafer-sram-dataflow-sim."""

from __future__ import annotations

import json
import math
from pathlib import Path

from analysis import (
    BATCH_SIZES,
    CONTEXT_LENGTHS,
    compute_pareto_frontier,
    find_crossover_batch,
    find_crossover_context,
    run_full_sweep,
    stress_test_gpu_b1_hbm_ceiling,
    stress_test_naive_offwafer_streaming,
    stress_test_sram_long_context_wall,
)
from hardware import (
    B200_SXM,
    GROQ_LPU,
    H100_SXM5,
    HARDWARE_PROFILES,
    WSE3_MEMORYX_STREAM,
    WSE3_PINNED,
)
from models import LLAMA3_8B, LLAMA3_70B, LLAMA3_405B, MODELS
from simulator import min_chips_required, simulate_decode_step, sram_capacity_wall


def run_all_checks() -> dict:
    # 1. Model parameter & KV cache sanity checks (exact Llama-3 specs)
    assert 8.0e9 < LLAMA3_8B.total_params < 8.1e9
    assert 70.5e9 < LLAMA3_70B.total_params < 70.6e9
    assert 405.5e9 < LLAMA3_405B.total_params < 406.5e9
    assert LLAMA3_8B.kv_bytes_per_token(1.0) == 65_536.0  # 64 KiB/tok FP8
    assert LLAMA3_70B.kv_bytes_per_token(1.0) == 163_840.0  # 160 KiB/tok FP8
    assert LLAMA3_405B.kv_bytes_per_token(1.0) == 258_048.0  # 252 KiB/tok FP8

    # 2. Hardware ridge point & memory economics calibration
    assert math.isclose(H100_SXM5.ridge_point("fp8"), 1979.0 / 3.35, rel_tol=1e-9)
    assert math.isclose(B200_SXM.ridge_point("fp8"), 4500.0 / 8.0, rel_tol=1e-9)
    assert math.isclose(B200_SXM.ridge_point("fp4"), 9000.0 / 8.0, rel_tol=1e-9)
    assert math.isclose(GROQ_LPU.ridge_point("fp8"), 750.0 / 80.0, rel_tol=1e-9)
    assert math.isclose(WSE3_PINNED.ridge_point("fp8"), 31250.0 / 21000.0, rel_tol=1e-9)
    # SRAM ridge point is >50x lower than HBM3e GPU ridge point
    assert B200_SXM.ridge_point("fp8") / GROQ_LPU.ridge_point("fp8") == 60.0
    # Compute-to-memory ratio (TFLOP/s per GB) exposes SRAM capacity wall (>100x on Groq vs B200)
    assert GROQ_LPU.compute_to_memory_ratio("fp8") / B200_SXM.compute_to_memory_ratio("fp8") > 130.0
    assert GROQ_LPU.capex_per_gb_usd / B200_SXM.capex_per_gb_usd > 350.0

    # 3. Full grid sweep completeness & invariants (3 models x 5 hw x 5 B x 4 L = 300 points)
    sweep = run_full_sweep()
    assert len(sweep) == len(MODELS) * len(HARDWARE_PROFILES) * len(BATCH_SIZES) * len(CONTEXT_LENGTHS)
    for m in sweep:
        assert m.n_chips >= 1
        assert m.t_step_ms > 0.0
        assert math.isclose(m.tok_s_per_user, 1000.0 / m.t_step_ms, rel_tol=1e-9)
        assert math.isclose(m.cluster_tok_s, m.batch_size * m.tok_s_per_user, rel_tol=1e-9)
        assert m.fits_in_primary_mem is True  # elastic min_chips always fits
        assert m.cost_per_1m_tokens_usd > 0.0

    # 4. Exact SRAM capacity wall identities
    wall_576_32k = sram_capacity_wall(GROQ_LPU, LLAMA3_70B, fixed_chips=576, seq_len=32_768, precision="fp8")
    assert wall_576_32k.weights_fit is True
    assert wall_576_32k.b_max == 6
    assert wall_576_32k.l_max_at_b1 == 216_249
    # Verify exact boundary: B_max fits on 576 chips, B_max + 1 spills!
    m_fit = simulate_decode_step(GROQ_LPU, LLAMA3_70B, wall_576_32k.b_max, 32_768, precision="fp8", n_chips=576)
    m_spill = simulate_decode_step(GROQ_LPU, LLAMA3_70B, wall_576_32k.b_max + 1, 32_768, precision="fp8", n_chips=576)
    assert m_fit.fits_in_primary_mem is True and m_fit.kv_spill_gb == 0.0
    assert m_spill.fits_in_primary_mem is False and m_spill.kv_spill_gb > 0.0

    # 5. Stress Test 1: SRAM Long-Context KV Wall (Dead End #1)
    st1 = stress_test_sram_long_context_wall()
    assert st1["pod_576_bmax_32k"] == 6
    assert st1["pod_576_bmax_128k"] == 1
    assert st1["groq_b32_32k"].n_chips == 1318
    assert st1["groq_b64_32k"].n_chips == 2251
    assert st1["groq_b64_128k"].n_chips == 7853
    assert st1["groq_b64_32k"].n_chips > 500
    cost_ratio_b64_32k = st1["groq_b64_32k"].cost_per_1m_tokens_usd / st1["b200_b64_32k"].cost_per_1m_tokens_usd
    kw_ratio_b64_32k = st1["b200_b64_32k"].tok_s_per_kw / st1["groq_b64_32k"].tok_s_per_kw
    assert cost_ratio_b64_32k > 80.0
    assert kw_ratio_b64_32k > 40.0
    # Even 5x cheaper Groq chips still lose by >20x in $/1M tok at B=64, L=32K
    assert st1["groq_5x_cheaper_b64_32k"].cost_per_1m_tokens_usd / st1["b200_b64_32k"].cost_per_1m_tokens_usd > 20.0

    # 6. Stress Test 2: GPU B=1 HBM3e Weight-Read Ceiling (Dead End #2)
    st2 = stress_test_gpu_b1_hbm_ceiling()
    assert st2["h100_min_70b_b1"].bottleneck == "memory_bw"
    assert st2["b200_min_70b_b1"].bottleneck == "memory_bw"
    assert st2["h100_min_70b_b1"].tok_s_per_user < 100.0
    assert st2["b200_min_70b_b1"].tok_s_per_user < 100.0
    # Even at TP8, neither H100 nor B200 breaks 2.5 ms TPOT (400 tok/s/user) on 70B FP8
    assert st2["h100_tp8_70b_b1"].t_step_ms > 4.5
    assert st2["b200_tp8_70b_b1"].t_step_ms > 2.5
    # SRAM-first chips achieve 500+ tok/s (Groq) and 2,400+ tok/s (WSE-3 Pinned)
    assert st2["groq_70b_b1"].tok_s_per_user > 490.0
    assert st2["wse3_pinned_70b_b1"].tok_s_per_user > 2400.0

    # B200 FP4 check: halving weight bytes cuts single-GPU TPOT by ~2x
    b200_fp4_b1 = simulate_decode_step(B200_SXM, LLAMA3_70B, 1, 1024, precision="fp4")
    b200_fp4_tp4_b1 = simulate_decode_step(B200_SXM, LLAMA3_70B, 1, 1024, precision="fp4", n_chips=4)
    assert b200_fp4_b1.tok_s_per_user > 170.0
    assert b200_fp4_tp4_b1.t_step_ms < 2.3

    # 7. Stress Test 3: Naive Off-Wafer Streaming at B=1 (Dead End #3)
    st3 = stress_test_naive_offwafer_streaming()
    assert st3["wse3_memx_1200_b1"].bottleneck == "off_wafer_stream"
    assert st3["wse3_dram_200_b1"].bottleneck == "off_wafer_stream"
    assert st3["wse3_pcie5_64_b1"].bottleneck == "off_wafer_stream"
    memx_slowdown = st3["wse3_memx_1200_b1"].t_step_ms / st3["wse3_pinned_b1"].t_step_ms
    pcie_slowdown = st3["wse3_pcie5_64_b1"].t_step_ms / st3["wse3_pinned_b1"].t_step_ms
    assert memx_slowdown > 140.0
    assert pcie_slowdown > 2500.0
    assert st3["wse3_memx_1200_b1"].tok_s_per_user < 20.0
    assert st3["wse3_pcie5_64_b1"].tok_s_per_user < 1.0

    # 8. Exact Crossovers B*(L) and L*(B)
    # Unconstrained TCO: B200 already wins at B*=1 across all L on 70B FP8
    c_b200_groq_cost = find_crossover_batch(GROQ_LPU, B200_SXM, LLAMA3_70B, 1024, metric="cost_per_1m_tokens")
    c_b200_wse3_cost = find_crossover_batch(WSE3_PINNED, B200_SXM, LLAMA3_70B, 1024, metric="cost_per_1m_tokens")
    assert c_b200_groq_cost.crossover_value == 1 and c_b200_groq_cost.gpu_wins_at_min is True
    assert c_b200_wse3_cost.crossover_value == 1 and c_b200_wse3_cost.gpu_wins_at_min is True

    # Power-efficiency (tok/s/kW) crossovers: H100 vs WSE3-Pinned
    c_h100_wse3_70b_1k = find_crossover_batch(WSE3_PINNED, H100_SXM5, LLAMA3_70B, 1024, metric="tok_s_per_kw")
    c_h100_wse3_405b_1k = find_crossover_batch(WSE3_PINNED, H100_SXM5, LLAMA3_405B, 1024, metric="tok_s_per_kw")
    c_h100_wse3_405b_32k = find_crossover_batch(WSE3_PINNED, H100_SXM5, LLAMA3_405B, 32768, metric="tok_s_per_kw")
    assert c_h100_wse3_70b_1k.crossover_value == 34
    assert c_h100_wse3_405b_1k.crossover_value == 17
    assert c_h100_wse3_405b_32k.crossover_value == 7

    # Context crossover L*(B) for H100 vs WSE3-Pinned (tok/s/kW) on 405B at B=8
    c_h100_wse3_405b_l = find_crossover_context(WSE3_PINNED, H100_SXM5, LLAMA3_405B, 8, metric="tok_s_per_kw")
    assert c_h100_wse3_405b_l.crossover_value is not None and c_h100_wse3_405b_l.crossover_value > 256

    # 9. Pareto frontier separation on 70B FP8 (L=1024) in (TPOT_ms, $/1M tok)
    pts_70b_1k = [
        simulate_decode_step(hw, LLAMA3_70B, B, 1024, precision="fp8")
        for hw in [H100_SXM5, B200_SXM, GROQ_LPU, WSE3_PINNED]
        for B in BATCH_SIZES
    ]
    pareto_70b = compute_pareto_frontier(pts_70b_1k, "t_step_ms", "cost_per_1m_tokens_usd")
    pareto_hws = {m.hw_name for m in pareto_70b}
    # Both WSE3-Pinned (ultra-low latency end) and B200-SXM (low-cost high-batch end) sit on the Pareto frontier
    assert "Cerebras-WSE3-Pinned" in pareto_hws
    assert "B200-SXM" in pareto_hws
    assert pareto_70b[0].hw_name == "Cerebras-WSE3-Pinned"  # lowest TPOT
    assert pareto_70b[-1].hw_name == "B200-SXM"  # lowest $/1M tokens

    metrics = {
        "h100_fp8_ridge_point": round(H100_SXM5.ridge_point("fp8"), 2),
        "b200_fp8_ridge_point": round(B200_SXM.ridge_point("fp8"), 2),
        "b200_fp4_ridge_point": round(B200_SXM.ridge_point("fp4"), 2),
        "groq_fp8_ridge_point": round(GROQ_LPU.ridge_point("fp8"), 2),
        "wse3_fp8_ridge_point": round(WSE3_PINNED.ridge_point("fp8"), 2),
        "groq_to_b200_capex_per_gb_ratio": round(GROQ_LPU.capex_per_gb_usd / B200_SXM.capex_per_gb_usd, 1),
        "wse3_to_b200_capex_per_gb_ratio": round(WSE3_PINNED.capex_per_gb_usd / B200_SXM.capex_per_gb_usd, 1),
        "llama3_70b_b1_1k_h100_tp2_tok_s": round(st2["h100_min_70b_b1"].tok_s_per_user, 1),
        "llama3_70b_b1_1k_b200_1gpu_tok_s": round(st2["b200_min_70b_b1"].tok_s_per_user, 1),
        "llama3_70b_b1_1k_b200_tp8_tpot_ms": round(st2["b200_tp8_70b_b1"].t_step_ms, 2),
        "llama3_70b_b1_1k_b200_fp4_1gpu_tok_s": round(b200_fp4_b1.tok_s_per_user, 1),
        "llama3_70b_b1_1k_b200_fp4_tp4_tok_s": round(b200_fp4_tp4_b1.tok_s_per_user, 1),
        "llama3_70b_b1_1k_groq_tok_s": round(st2["groq_70b_b1"].tok_s_per_user, 1),
        "llama3_70b_b1_1k_groq_chips": st2["groq_70b_b1"].n_chips,
        "llama3_70b_b1_1k_wse3_pinned_tok_s": round(st2["wse3_pinned_70b_b1"].tok_s_per_user, 1),
        "llama3_70b_b1_1k_wse3_pinned_wafers": st2["wse3_pinned_70b_b1"].n_chips,
        "groq_576_pod_70b_bmax_32k": wall_576_32k.b_max,
        "groq_576_pod_70b_bmax_128k": st1["pod_576_bmax_128k"],
        "groq_576_pod_70b_lmax_b1": wall_576_32k.l_max_at_b1,
        "groq_70b_b32_32k_chips": st1["groq_b32_32k"].n_chips,
        "groq_70b_b64_32k_chips": st1["groq_b64_32k"].n_chips,
        "groq_70b_b64_128k_chips": st1["groq_b64_128k"].n_chips,
        "groq_vs_b200_70b_b64_32k_cost_ratio_x": round(cost_ratio_b64_32k, 1),
        "b200_vs_groq_70b_b64_32k_tok_s_per_kw_ratio_x": round(kw_ratio_b64_32k, 1),
        "wse3_memx_1200_b1_tpot_ms": round(st3["wse3_memx_1200_b1"].t_step_ms, 2),
        "wse3_memx_1200_b1_slowdown_vs_pinned_x": round(memx_slowdown, 1),
        "wse3_pcie5_64_b1_tpot_ms": round(st3["wse3_pcie5_64_b1"].t_step_ms, 2),
        "wse3_pcie5_64_b1_slowdown_vs_pinned_x": round(pcie_slowdown, 1),
        "crossover_bstar_h100_vs_wse3_kw_70b_1k": c_h100_wse3_70b_1k.crossover_value,
        "crossover_bstar_h100_vs_wse3_kw_405b_1k": c_h100_wse3_405b_1k.crossover_value,
        "crossover_bstar_h100_vs_wse3_kw_405b_32k": c_h100_wse3_405b_32k.crossover_value,
        "crossover_lstar_h100_vs_wse3_kw_405b_b8": c_h100_wse3_405b_l.crossover_value,
        "crossover_bstar_b200_vs_sram_cost_70b": 1,
    }

    # Validate against claim.json if present
    claim_path = Path(__file__).resolve().parent / "claim.json"
    if claim_path.exists():
        claim = json.loads(claim_path.read_text())
        for k, v in claim.get("verified_metrics", {}).items():
            assert k in metrics, f"claim.json key missing from verify.py: {k}"
            assert metrics[k] == v, f"Mismatch on {k}: computed={metrics[k]} vs claim={v}"

    return metrics


if __name__ == "__main__":
    m = run_all_checks()
    print("ALL VERIFICATION CHECKS PASSED (wafer-sram-dataflow-sim)")
    print(json.dumps(m, indent=2))
