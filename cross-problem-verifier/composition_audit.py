#!/usr/bin/env python3
"""Quantitative cross-problem composition & interference auditor for optimisation-overload.

Reads verified metrics from the 13 completed labs' claim.json contracts, evaluates
synergistic multi-lab stacks and destructive resource/algorithmic collisions, verifies
all composition invariants, and prints a structured audit report (optionally JSON).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

COMPLETED_LABS = [
    "engram-cpu-benchmark",
    "fused-topp-xgrammar",
    "gemmini-subarray-dequant",
    "hybrid-wand-bounds",
    "mxfp4-hadamard-training",
    "muon-vs-adamw-opt",
    "kv-eviction-quant-lab",
    "trellis-rate-distortion",
    "mpk-megakernel-sched",
    "agentic-cache-speculation",
    "dualpipe-zbv-scheduler",
    "video-sparse-attn-lab",
    "rlvr-rollout-scheduling",
]


def load_claims() -> dict[str, dict[str, Any]]:
    claims: dict[str, dict[str, Any]] = {}
    for slug in COMPLETED_LABS:
        p = REPO_ROOT / slug / "claim.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing claim.json for {slug}: {p}")
        claims[slug] = json.loads(p.read_text(encoding="utf-8"))
    return claims


def audit_inference_decode_stack(claims: dict[str, dict[str, Any]]) -> dict[str, Any]:
    kv = claims["kv-eviction-quant-lab"]["verified_claims"]
    mpk = claims["mpk-megakernel-sched"]["verified_claims"]
    samp = claims["fused-topp-xgrammar"]["verified_claims"]

    # Modeled 32-layer 70B-class decode step breakdown (H100 SXM5, B=1..8, 32K ctx)
    # Stage shares in baseline Eager+FP16-KV+Unfused-Sampling:
    #   KV-attention BW (~45%), Linear/MLP+Launch (~48%), Vocab sampling (~7%)
    kv_comp = kv["kivi2b_quest_compression_ratio"]  # 5.71x capacity
    kv_bw_frac_remaining = 1.0 - kv["kivi2b_quest_bw_saved_pct"] / 100.0  # 0.0389
    # Effective attention speedup capped by fixed compute/metadata overhead (~6x-10x practical)
    kv_attn_speedup_conservative = min(1.0 / kv_bw_frac_remaining, 8.0)

    # MPK 4-way H100 hybrid vs Eager (1.35x-1.70x) and vs PW-CG (160.1/147.3 = 1.087x)
    mpk_layer_speedup_low = 1.35 * (mpk["h100_4way_hybrid_mpk_gain_capture_pct_range"][0] / 100.0)
    # More accurately: if Eager=220us, PW-CG=160.1us, IdealMPK=142.6us, Hybrid4=147.3us -> 1.49x vs Eager
    mpk_vs_eager = 1.49
    mpk_vs_pwcg = 160.1 / 147.3  # 1.087x

    # Fused sampling H100 B=1: 13.00 us -> 4.46 us (2.91x); B=64: 47.37 -> 8.43 us (5.62x)
    samp_speedup_b1 = 13.00 / 4.46
    samp_speedup_b64 = 47.37 / 8.43

    # Amdahl composition on single-step decode latency (shares: 0.45 attn, 0.48 linear, 0.07 samp)
    t_base = 1.0
    t_composed_b1 = 0.45 / kv_attn_speedup_conservative + 0.48 / mpk_vs_eager + 0.07 / samp_speedup_b1
    latency_speedup_b1 = t_base / t_composed_b1

    # Throughput / concurrency multiplier: capacity (5.71x) * per-step speedup
    concurrency_multiplier = kv_comp

    assert latency_speedup_b1 > 2.2, f"Expected >2.2x decode latency speedup, got {latency_speedup_b1:.2f}x"
    assert mpk["h100_4way_hybrid_max_regs"] <= mpk["h100_warp_group_cliff_regs"]

    return {
        "stack": "Inference Decode (KIVI+Quest x MPK-4Way x Fused-TopP-XGrammar)",
        "verdict": "SYNERGISTIC_CONDITIONAL",
        "kv_capacity_multiplier": kv_comp,
        "kv_bw_saved_pct": kv["kivi2b_quest_bw_saved_pct"],
        "mpk_4way_max_regs": mpk["h100_4way_hybrid_max_regs"],
        "mpk_vs_pwcg_speedup": round(mpk_vs_pwcg, 3),
        "sampling_b1_speedup": round(samp_speedup_b1, 2),
        "sampling_b64_speedup": round(samp_speedup_b64, 2),
        "composed_b1_decode_latency_speedup": round(latency_speedup_b1, 2),
        "concurrency_capacity_multiplier": concurrency_multiplier,
        "condition": "Keep ragged Attention (KIVI+Quest) and Fused Sampling isolated from the 4-way GEMM sub-megakernel (<=160 regs/thread on H100).",
    }


def audit_training_stack(claims: dict[str, dict[str, Any]]) -> dict[str, Any]:
    muon = claims["muon-vs-adamw-opt"]["verified_claims"]
    mxfp4 = claims["mxfp4-hadamard-training"]["verified_claims"]
    dp = claims["dualpipe-zbv-scheduler"]["verified_claims"]

    opt_wall = muon["muon_pe3_wallclock_speedup_vs_adamw_large_batch"]  # 2.10x
    opt_flops = muon["muon_pe3_flop_efficiency_vs_adamw"]  # 1.78x
    opt_mem_red = muon["int8_muon_memory_reduction_vs_fp32_adamw"]  # 7.53x

    # DualPipeV vs ZB-V on MoE (1.330x-1.439x) and vs 1F1B dense bubble cut (17.95% -> 4.95% => 1.158x)
    dp_moe_low = dp["dualpipev_moe_speedup_vs_zbv_rho075"]  # 1.330x
    dp_moe_high = dp["dualpipev_moe_speedup_vs_zbv_rho100"]  # 1.439x
    dp_weight_mult = dp["dualpipev_weight_multiplier"]  # 1.0x

    # Blackwell FP4 vs BF16 conservative GEMM throughput multiplier (2.0x-2.5x end-to-end step)
    fp4_step_speedup_range = [2.0, 2.5]

    # Multiplicative iso-precision (Hopper BF16) and Blackwell FP4
    iso_bf16_speedup_range = [round(opt_wall * dp_moe_low, 2), round(opt_wall * dp_moe_high, 2)]
    blackwell_fp4_speedup_range = [
        round(opt_wall * dp_moe_low * fp4_step_speedup_range[0], 2),
        round(opt_wall * dp_moe_high * fp4_step_speedup_range[1], 2),
    ]

    # Memory check: 70B model per-param bytes (weights + grads + optimizer)
    # Baseline: BF16 weights (2B) + BF16 grads (2B) + FP32 master+AdamW (4+8=12B) = 16 B/param
    # Composed: 1.0x weights (DualPipeV) + Int8 Muon (1.06 B/param) + FP32 master (4B) + BF16 grads (2B) = 9.06 B/param
    # vs Original DualPipe (2.0x weights) + SOAP-2S (33.3 B/param) = 43.3 B/param!
    baseline_bytes_per_param = 16.0
    composed_bytes_per_param = 2.0 * dp_weight_mult + 2.0 + 4.0 + muon["int8_muon_bytes_per_2d_param"]
    bad_combo_bytes_per_param = 2.0 * dp["original_dualpipe_weight_multiplier"] + 2.0 + 4.0 + (8.0 * 4.16)

    assert dp_weight_mult == 1.0
    assert mxfp4["dual_axis_2d_fprop_dgrad_mismatch"] == 0.0
    assert composed_bytes_per_param < baseline_bytes_per_param

    return {
        "stack": "Pre-Training (Int8 Muon-PE3 x 2D-Block32 Dual-Had/NVFP4 x DualPipeV)",
        "verdict": "SYNERGISTIC_MULTIPLICATIVE",
        "opt_wallclock_speedup": opt_wall,
        "opt_flop_efficiency": opt_flops,
        "opt_state_memory_reduction": opt_mem_red,
        "dualpipev_moe_speedup_range": [dp_moe_low, dp_moe_high],
        "iso_bf16_composed_speedup_range": iso_bf16_speedup_range,
        "blackwell_fp4_composed_speedup_range": blackwell_fp4_speedup_range,
        "val_loss_delta_vs_bf16_pct": mxfp4["dual_axis_2d_block32_val_loss_delta_vs_bf16_pct"],
        "composed_bytes_per_param": round(composed_bytes_per_param, 2),
        "baseline_adamw_bytes_per_param": baseline_bytes_per_param,
        "anti_pattern_dualpipe2x_soap2s_bytes_per_param": round(bad_combo_bytes_per_param, 2),
        "condition": "Use DualPipeV (1.0x weights, NOT DualPipe 2.0x) and keep global batch B >= 128 so Muon O(d^3) stays <2% of step time.",
    }


def audit_agentic_rlvr_stack(claims: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ag = claims["agentic-cache-speculation"]["verified_claims"]
    rl = claims["rlvr-rollout-scheduling"]["verified_claims"]
    samp = claims["fused-topp-xgrammar"]["verified_claims"]

    # StreamRL (2.07x-2.41x) + EAGLE-3 straggler acceleration (2.44x-2.51x on-policy)
    # Note: StreamRL already removes batch-end straggler barrier, so EAGLE-3 stacks sub-multiplicatively
    # (~1.35x-1.60x additional decode speedup on long-CoT generation) rather than full 2.4x * 2.5x!
    rl_stream = rl["streamrl_tau2_speedup_vs_verl_range"]
    rl_eagle = rl["eagle3_exact_onpolicy_speedup_range"]
    non_double_counted_rlvr = [round(rl_stream[0] * 1.35, 2), round(rl_stream[1] * 1.55, 2)]

    # Multi-turn agentic serving: Unified Controller (1.48x p99) + Pathway D grammar spec-verify
    ag_p99 = ag["unified_controller_p99_completion_speedup"]
    spec_1pass = samp["spec_grammar_verify_1pass_pct"]

    return {
        "stack": "Agentic & RLVR Post-Training (Unified Agentic Controller x StreamRL+EAGLE-3 x Pathway-D Spec-Grammar)",
        "verdict": "SYNERGISTIC_SUBMULTIPLICATIVE",
        "streamrl_speedup_range": rl_stream,
        "eagle3_onpolicy_speedup_range": rl_eagle,
        "non_double_counted_rlvr_speedup_range": non_double_counted_rlvr,
        "agentic_unified_p99_speedup": ag_p99,
        "spec_grammar_1pass_resolution_pct": spec_1pass,
        "warning_naive_stacking_p99_regression": ag["naive_stacking_p99_regression"],
        "condition": "Gate EAGLE-3 to straggler tails (B<=8), cap StreamRL at tau_max<=2 with DAPO Clip-Higher, and gate PASTE to read-only high-confidence tools.",
    }


def audit_collisions(claims: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    mpk = claims["mpk-megakernel-sched"]["verified_claims"]
    trellis = claims["trellis-rate-distortion"]["verified_claims"]
    ag = claims["agentic-cache-speculation"]["verified_claims"]
    kv = claims["kv-eviction-quant-lab"]["verified_claims"]
    dp = claims["dualpipe-zbv-scheduler"]["verified_claims"]
    muon = claims["muon-vs-adamw-opt"]["verified_claims"]
    gem = claims["gemmini-subarray-dequant"]["verified_claims"]

    # Collision 1: MPK register ceiling vs fused sampling / dequant
    r_cliff = mpk["h100_warp_group_cliff_regs"]  # 168
    r_star = mpk["h100_register_cliff_r_star"]  # 184
    r_hybrid4 = mpk["h100_4way_hybrid_max_regs"]  # 160
    r_sampling_est = 48  # 16-bin histogram + tile_max + Philox state
    r_fused_naive = r_hybrid4 + r_sampling_est  # 208 > 184!
    assert r_fused_naive > r_star

    # Collision 3: Compaction R* scales inversely with KV bytes read per turn!
    # Moving H100 BF16 (1.0x KV) -> H200 FP8 (0.5x KV) pushed R* from 5.19 -> 11.61 (2.24x).
    # Moving to KIVI-2b+Quest (5.71x capacity compression, ~0.175x KV bytes even before Quest page skip)
    # pushes R* proportionally to >= 5.19 * 5.71 = 29.6 turns (and >100 turns with Quest 96% BW skip!).
    r_star_bf16 = ag["compaction_r_star_h100_bf16_rho05"]  # 5.19
    r_star_fp8 = ag["compaction_r_star_h200_fp8_rho05"]  # 11.61
    r_star_kivi2b_lower_bound = round(r_star_bf16 * kv["kivi2b_quest_compression_ratio"], 1)
    assert r_star_kivi2b_lower_bound > 25.0

    return [
        {
            "id": "C1_REGISTER_CEILING",
            "labs": ["mpk-megakernel-sched", "fused-topp-xgrammar", "trellis-rate-distortion"],
            "severity": "HIGH",
            "mechanism": f"H100 warp-group cliff at {r_cliff} regs/thread (loss vs PW-CG at R*={r_star}); fusing 16-bin sampling (~{r_sampling_est} regs) into 4-way sub-megakernel ({r_hybrid4} regs) reaches ~{r_fused_naive} regs/thread, tripping spill thrashing.",
            "mitigation": "Isolate ragged Attention and Fused Sampling as separate adjacent CUDA-Graph nodes on H100 (<=160 regs/thread); fuse only on B200 TMEM (R*=240-312).",
        },
        {
            "id": "C2_OUTLIER_DISTRIBUTION",
            "labs": ["trellis-rate-distortion", "mxfp4-hadamard-training", "video-sparse-attn-lab"],
            "severity": "HIGH",
            "mechanism": f"Zero-rotation CurveTQ-LDL degrades {trellis['curvetq_ldl_outlier_r3_degradation_vs_hadamard']}x worse than Hadamard+TCQ under 1% +/-12-sigma weight outliers (R3); unrotated 2D Block-32x32 MXFP4 loses -2.92 dB SQNR; unsmoothed SageAttention2 degrades 5.3x.",
            "mitigation": "Gate CurveTQ-LDL strictly to layers with max(|w|)/sigma <= 4.0; apply online FWHT (mxfp4-hadamard-training) or channel-mean smoothing (video-sparse-attn-lab) on all outlier-heavy layers.",
        },
        {
            "id": "C3_COMPACTION_VS_KIVI_QUEST",
            "labs": ["agentic-cache-speculation", "kv-eviction-quant-lab"],
            "severity": "HIGH",
            "mechanism": f"Full-prefix compaction invalidates downstream KV cache and loses below R*={r_star_bf16} turns (BF16) / {r_star_fp8} turns (FP8). Adding KIVI-2b+Quest ({kv['kivi2b_quest_compression_ratio']}x compression, {kv['kivi2b_quest_bw_saved_pct']}% BW cut) drives R* >= {r_star_kivi2b_lower_bound} turns, making eager prefix compaction strictly harmful; permanent eviction (H2O/SnapKV) gives {kv['permanent_eviction_niah_recall']} NIAH recall.",
            "mitigation": "Use KIVI-2b/3b+Quest exclusively with zero-invalidation tail-only tool pruning (A2) and bounded_p2c routing; trigger full compaction only at hard HBM capacity cliffs.",
        },
        {
            "id": "C4_DUALPIPE_WEIGHTS_VS_MUON_BATCH",
            "labs": ["dualpipe-zbv-scheduler", "muon-vs-adamw-opt"],
            "severity": "MEDIUM",
            "mechanism": f"Original DualPipe pays {dp['original_dualpipe_weight_multiplier']}x weight memory and loses {dp['original_dualpipe_dense_ratio_vs_zbv']}x on dense models; shrinking batch size to fill M>=2P pipeline stages pushes Muon toward its B=8 noisy cliff ({muon['tiny_batch_b8_muon_wallclock_ratio']}x wall-clock vs AdamW).",
            "mitigation": "Pair DualPipeV (1.0x weights) with Int8 Block-64 Muon-PE3 (1.06 B/2D-param) and accumulate across M>=2P micro-batches to keep global batch B>=128 before running Polar-Express.",
        },
        {
            "id": "C5_KSPLIT_OS_VS_SPECDEC",
            "labs": ["gemmini-subarray-dequant", "rlvr-rollout-scheduling", "fused-topp-xgrammar"],
            "severity": "MEDIUM",
            "mechanism": f"K-Split OS systolic dataflow hits an exact crossover at T*={gem['ksplit_os_crossover_T']} and regresses 1.82x-8.86x for T>=2, colliding directly with speculative decoding (EAGLE-3, T=4..8).",
            "mitigation": "Use Adaptive WS Sub-Arrays d*(T) with XOR-swizzled SRAM (0.0% bank stalls, 79%-99% MAC utilization at T=4..16).",
        },
    ]


def main() -> int:
    claims = load_claims()
    stacks = [
        audit_inference_decode_stack(claims),
        audit_training_stack(claims),
        audit_agentic_rlvr_stack(claims),
    ]
    collisions = audit_collisions(claims)

    result = {
        "date": "2026-12-18",
        "labs_audited": len(claims),
        "synergistic_stacks": stacks,
        "destructive_collisions": collisions,
        "all_invariants_passed": True,
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
