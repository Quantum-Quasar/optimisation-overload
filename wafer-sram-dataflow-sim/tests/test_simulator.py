"""Pytest suite for wafer-sram-dataflow-sim."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis import (
    compute_pareto_frontier,
    find_crossover_batch,
    find_crossover_context,
    run_full_sweep,
    stress_test_gpu_b1_hbm_ceiling,
    stress_test_naive_offwafer_streaming,
    stress_test_sram_long_context_wall,
)
from hardware import B200_SXM, GROQ_LPU, H100_SXM5, WSE3_MEMORYX_STREAM, WSE3_PINNED
from models import LLAMA3_8B, LLAMA3_70B, LLAMA3_405B
from simulator import min_chips_required, simulate_decode_step, sram_capacity_wall
from verify import run_all_checks


def test_llama3_model_dimensions_and_kv():
    assert LLAMA3_8B.kv_bytes_per_token(1.0) == 65_536.0
    assert LLAMA3_70B.kv_bytes_per_token(1.0) == 163_840.0
    assert LLAMA3_405B.kv_bytes_per_token(1.0) == 258_048.0
    # Arithmetic intensity grows monotonically with batch size at fixed context
    ai_1 = LLAMA3_70B.arithmetic_intensity(1, 1024)
    ai_16 = LLAMA3_70B.arithmetic_intensity(16, 1024)
    ai_64 = LLAMA3_70B.arithmetic_intensity(64, 1024)
    assert ai_1 < ai_16 < ai_64


def test_hardware_ridge_points_and_economics():
    assert math.isclose(H100_SXM5.ridge_point("fp8"), 590.7462686567164, rel_tol=1e-9)
    assert math.isclose(B200_SXM.ridge_point("fp8"), 562.5, rel_tol=1e-9)
    assert math.isclose(B200_SXM.ridge_point("fp4"), 1125.0, rel_tol=1e-9)
    assert math.isclose(GROQ_LPU.ridge_point("fp8"), 9.375, rel_tol=1e-9)
    assert WSE3_PINNED.ridge_point("fp8") < 2.0
    assert GROQ_LPU.capex_per_gb_usd > 300.0 * B200_SXM.capex_per_gb_usd


def test_sram_capacity_wall_exact_boundary():
    wall = sram_capacity_wall(GROQ_LPU, LLAMA3_70B, fixed_chips=576, seq_len=32_768, precision="fp8")
    assert wall.b_max == 6
    assert wall.l_max_at_b1 == 216_249
    ok = simulate_decode_step(GROQ_LPU, LLAMA3_70B, wall.b_max, 32_768, precision="fp8", n_chips=576)
    spill = simulate_decode_step(GROQ_LPU, LLAMA3_70B, wall.b_max + 1, 32_768, precision="fp8", n_chips=576)
    assert ok.fits_in_primary_mem and ok.kv_spill_gb == 0.0
    assert not spill.fits_in_primary_mem and spill.kv_spill_gb > 0.0
    assert spill.t_step_ms > ok.t_step_ms


def test_min_chips_monotonic_in_batch_and_context():
    for hw in [H100_SXM5, B200_SXM, GROQ_LPU, WSE3_PINNED]:
        n1 = min_chips_required(hw, LLAMA3_70B, 1, 1024)
        n2 = min_chips_required(hw, LLAMA3_70B, 64, 32768)
        n3 = min_chips_required(hw, LLAMA3_70B, 256, 131072)
        assert n1 <= n2 <= n3


def test_dead_end_1_sram_long_context_wall():
    st1 = stress_test_sram_long_context_wall()
    assert st1["groq_b32_32k"].n_chips > 1000
    assert st1["groq_b64_32k"].n_chips > 2000
    assert st1["groq_b64_128k"].n_chips > 7000
    assert st1["groq_b64_32k"].cost_per_1m_tokens_usd > 80.0 * st1["b200_b64_32k"].cost_per_1m_tokens_usd


def test_dead_end_2_gpu_b1_hbm_ceiling():
    st2 = stress_test_gpu_b1_hbm_ceiling()
    assert st2["h100_min_70b_b1"].bottleneck == "memory_bw"
    assert st2["b200_min_70b_b1"].bottleneck == "memory_bw"
    assert st2["b200_tp8_70b_b1"].t_step_ms > 2.5
    assert st2["wse3_pinned_70b_b1"].tok_s_per_user > 20.0 * st2["b200_min_70b_b1"].tok_s_per_user


def test_dead_end_3_naive_offwafer_streaming():
    st3 = stress_test_naive_offwafer_streaming()
    assert st3["wse3_memx_1200_b1"].bottleneck == "off_wafer_stream"
    assert st3["wse3_memx_1200_b1"].t_step_ms > 100.0 * st3["wse3_pinned_b1"].t_step_ms
    assert st3["wse3_pcie5_64_b1"].tok_s_per_user < 1.0


def test_crossovers_and_pareto_frontier():
    c_kw = find_crossover_batch(WSE3_PINNED, H100_SXM5, LLAMA3_70B, 1024, metric="tok_s_per_kw")
    assert c_kw.crossover_value == 34
    c_ctx = find_crossover_context(WSE3_PINNED, H100_SXM5, LLAMA3_405B, 8, metric="tok_s_per_kw")
    assert c_ctx.crossover_value is not None and c_ctx.crossover_value > 256
    pts = run_full_sweep(models={"70B": LLAMA3_70B}, context_lengths=[1024])
    frontier = compute_pareto_frontier(pts, "t_step_ms", "cost_per_1m_tokens_usd")
    assert len(frontier) >= 2
    assert frontier[0].hw_name == "Cerebras-WSE3-Pinned"
    assert frontier[-1].hw_name == "B200-SXM"


def test_verify_script_contract():
    metrics = run_all_checks()
    assert metrics["groq_576_pod_70b_bmax_32k"] == 6
    assert metrics["crossover_bstar_h100_vs_wse3_kw_70b_1k"] == 34
