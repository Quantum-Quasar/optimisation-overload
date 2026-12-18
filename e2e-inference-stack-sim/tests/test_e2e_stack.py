"""
Unit, Roofline-Parity, Controller, and Collision Tests for `e2e-inference-stack-sim`.
Run via: pytest e2e-inference-stack-sim/tests
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from controller import (  # noqa: E402
    analyze_stack_composition,
    compute_exact_specdec_dvfs_alpha_star,
    solve_omniserve_control,
)
from hardware_models import (  # noqa: E402
    B200_SXM_8X,
    DEEPSEEK_671B_MOE,
    H100_SXM5_8X,
    LLAMA_70B,
    compute_decode_step_breakdown,
    eagle3_crossover_batch_size,
    eagle3_expected_accepted_tokens,
    layerwise_pipelined_ttft_s,
    tiergate_admission_threshold,
)
from simulator import build_standard_stack_configs, simulate_rack_serving  # noqa: E402


def test_hardware_power_calibration_exact_tdp():
    assert abs(H100_SXM5_8X.gpu_power_w(H100_SXM5_8X.f_max_mhz, 1.0) - 700.0) < 1e-6
    assert abs(B200_SXM_8X.gpu_power_w(B200_SXM_8X.f_max_mhz, 1.0) - 1000.0) < 1e-6
    # Inverse power-cap roundtrip
    f_cap = H100_SXM5_8X.max_freq_for_power_w(450.0, sm_activity=0.95)
    assert abs(H100_SXM5_8X.gpu_power_w(f_cap, 0.95) - 450.0) < 0.05


def test_grounded_kv_compression_ratios():
    gqa_bf16 = LLAMA_70B.kv_bytes_per_token("gqa_bf16")
    assert gqa_bf16 == 327680.0
    mla_bf16 = DEEPSEEK_671B_MOE.kv_bytes_per_token("mla_bf16")
    assert 4.65 <= (gqa_bf16 / mla_bf16) <= 4.67
    assert abs((gqa_bf16 / LLAMA_70B.kv_bytes_per_token("kivi3b_quest")) - 4.21) < 1e-6
    assert abs((gqa_bf16 / LLAMA_70B.kv_bytes_per_token("kivi2b_quest")) - 5.71) < 1e-6


def test_layerwise_pipelined_flowshop_identity():
    # Exact two-stage flow-shop makespan: max(Tp, Tx) + min(Tp, Tx)/NL + t_setup
    t_pipe = layerwise_pipelined_ttft_s(1.0, 0.8, num_layers=80, pipelined=True, t_setup_s=0.0)
    assert abs(t_pipe - (1.0 + 0.8 / 80.0)) < 1e-12
    t_block = layerwise_pipelined_ttft_s(1.0, 0.8, num_layers=80, pipelined=False, t_setup_s=0.0)
    assert abs(t_block - 1.8) < 1e-12
    assert t_pipe < t_block


def test_tiergate_kv_threshold_bounds():
    p_star = tiergate_admission_threshold(0.048, 0.036, 1.25)
    assert abs(p_star - (0.084 / 1.25)) < 1e-12
    assert 0.0 < p_star < 1.0


def test_amdahl_subadditive_and_bottleneck_migration():
    aud = analyze_stack_composition(B200_SXM_8X, DEEPSEEK_671B_MOE, tp_gpus=8, batch_size=8, avg_seq_len=65536)
    assert aud["naive_multiplicative_speedup"] > aud["true_composed_speedup"] * 100.0
    assert aud["amdahl_subadditive_ratio"] < 0.01
    # Verify bottleneck leaves kv_attn_ms after MLA+NSA
    assert aud["bottleneck_migration_path"][0] == "kv_attn_ms"
    assert aud["bottleneck_migration_path"][-1] != "kv_attn_ms"


def test_specdec_dvfs_energy_crossover_upward_shift():
    a_max = compute_exact_specdec_dvfs_alpha_star(
        H100_SXM5_8X, LLAMA_70B, tp_gpus=2, batch_size=16, avg_seq_len=4096,
        weight_precision="fp8", kv_mode="kivi3b_quest", tree_nodes=16,
        compare_against_dvfs_ar=False,
    )
    a_dvfs = compute_exact_specdec_dvfs_alpha_star(
        H100_SXM5_8X, LLAMA_70B, tp_gpus=2, batch_size=16, avg_seq_len=4096,
        weight_precision="fp8", kv_mode="kivi3b_quest", tree_nodes=16,
        compare_against_dvfs_ar=True,
    )
    assert a_dvfs > a_max + 0.15


def test_omniserve_control_conserves_rack_power_cap():
    for hw in (H100_SXM5_8X, B200_SXM_8X):
        for batch in (1, 8, 32, 64):
            dec = solve_omniserve_control(
                hw=hw,
                model=LLAMA_70B,
                tp_gpus=1 if "B200" in hw.name else 2,
                total_replicas=8 if "B200" in hw.name else 4,
                prefill_work_rate=0.45,
                decode_work_rate_ar=0.55,
                prev_n_prefill=2,
                active_decode_batch=batch,
                avg_seq_len=8192,
                weight_precision="fp8",
                kv_mode="kivi3b_quest",
                alpha_hat=0.78,
                tpot_slo_ms=25.0,
            )
            tp = 1 if "B200" in hw.name else 2
            total_w = (dec.n_prefill_replicas * tp * dec.p_prefill_gpu_w) + (
                dec.n_decode_replicas * tp * dec.p_decode_gpu_w
            )
            assert total_w <= hw.rack_gpu_power_cap_w + 1.0
            # Never deploy large tree above batch crossover
            if dec.spec_tree_nodes > 0:
                assert batch <= eagle3_crossover_batch_size(dec.spec_tree_nodes, hw.name) * 1.16


def test_omniserve_beats_baseline_and_collisions_on_b200_moe_rag():
    cfgs = {c.name: c for c in build_standard_stack_configs(DEEPSEEK_671B_MOE, B200_SXM_8X)}
    s0 = simulate_rack_serving(B200_SXM_8X, DEEPSEEK_671B_MOE, "long_rag", cfgs["S0_BF16_GQA8_Coloc_Base"], seed=42)
    s5 = simulate_rack_serving(B200_SXM_8X, DEEPSEEK_671B_MOE, "long_rag", cfgs["S5_OmniServe_Full_Stack"], seed=42)
    x1 = simulate_rack_serving(B200_SXM_8X, DEEPSEEK_671B_MOE, "long_rag", cfgs["X1_Naive_All_On_Collision"], seed=42)
    x2 = simulate_rack_serving(B200_SXM_8X, DEEPSEEK_671B_MOE, "long_rag", cfgs["X2_SpecDec_DVFS_Inversion"], seed=42)
    x4 = simulate_rack_serving(B200_SXM_8X, DEEPSEEK_671B_MOE, "long_rag", cfgs["X4_Blocking_100G_GQA_NoMLA"], seed=42)

    assert s5.joint_slo_pct == 100.0
    assert s0.joint_slo_pct == 0.0
    assert s5.energy_j_per_out_tok < s0.energy_j_per_out_tok / 30.0
    assert s5.rack_cap_violations == 0
    assert x1.joint_slo_pct < 5.0
    assert x2.energy_j_per_out_tok > s5.energy_j_per_out_tok * 3.0
    assert x4.joint_slo_pct < 10.0


def test_diurnal_static_pd_collision_vs_omniserve():
    cfgs = {c.name: c for c in build_standard_stack_configs(DEEPSEEK_671B_MOE, B200_SXM_8X)}
    s5 = simulate_rack_serving(B200_SXM_8X, DEEPSEEK_671B_MOE, "diurnal_shift", cfgs["S5_OmniServe_Full_Stack"], seed=42)
    x3 = simulate_rack_serving(B200_SXM_8X, DEEPSEEK_671B_MOE, "diurnal_shift", cfgs["X3_Static_PD_Diurnal"], seed=42)
    assert s5.joint_slo_pct >= 98.5
    assert x3.joint_slo_pct < 10.0
    assert s5.goodput_tok_s > x3.goodput_tok_s * 50.0


def test_lean_and_claim_json_hygiene():
    lean_text = (LAB_DIR / "proofs.lean").read_text(encoding="utf-8")
    assert "sorry" not in lean_text
    assert "import Mathlib" not in lean_text
    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "e2e-inference-stack-sim"
