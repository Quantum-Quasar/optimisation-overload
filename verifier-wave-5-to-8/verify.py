#!/usr/bin/env python3
"""Fast contract & quantitative cross-wave composition verifier for verifier-wave-5-to-8.

Verifies:
1. Completeness and 25/25 PASS status of verification_report.json (Waves 4-8, Labs #14-38),
   0 stray ELF binaries, and 25/25 README/claim.json/ledger presence.
2. Live quantitative invariants for all 6 newly verified multiplicative stacks (Stacks 4-9)
   and 8 destructive collision guardrails (C6-C13) in COMPOSITION_ADDENDUM.md by reading
   each lab's claim.json directly.
3. Presence of all required verifier deliverables (run_verifier.py, verify.py,
   verification_report.json, COMPOSITION_ADDENDUM.md, claim.json, README.md, ledger).

Run `python3 verifier-wave-5-to-8/run_verifier.py` to re-execute all 25 lab subprocesses.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

VERIFIER_DIR = Path(__file__).resolve().parent
REPO_ROOT = VERIFIER_DIR.parent
REPORT_PATH = VERIFIER_DIR / "verification_report.json"
LEDGER_PATH = REPO_ROOT / "knowledge" / "ledgers" / "verifier-wave-5-to-8.md"


def load_claim(slug: str) -> dict[str, Any]:
    path = REPO_ROOT / slug / "claim.json"
    assert path.is_file(), f"Missing claim.json for {slug}"
    return json.loads(path.read_text(encoding="utf-8"))


def check_deliverables() -> None:
    required = [
        VERIFIER_DIR / "run_verifier.py",
        VERIFIER_DIR / "verify.py",
        VERIFIER_DIR / "verification_report.json",
        VERIFIER_DIR / "COMPOSITION_ADDENDUM.md",
        VERIFIER_DIR / "claim.json",
        VERIFIER_DIR / "README.md",
        LEDGER_PATH,
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in required if not p.is_file()]
    assert not missing, f"Missing required verifier deliverables: {missing}"
    print(f"[PASS] Deliverables: {len(required)}/{len(required)} required files present")


def check_verification_report() -> None:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    summary = report["summary"]
    assert summary["total_labs"] == 25, f"Expected 25 labs, got {summary['total_labs']}"
    assert summary["passed"] == 25, f"Expected 25/25 PASS, got {summary['passed']}/25"
    assert summary["failed"] == 0, f"Unexpected failures: {summary['failed_labs']}"
    assert summary["timeout"] == 0, f"Unexpected timeouts: {summary['timeout_labs']}"
    assert summary["missing_readme_count"] == 0, "Missing README(s) reported"
    assert summary["missing_claim_json_count"] == 0, "Missing claim.json(s) reported"
    assert summary["missing_ledger_count"] == 0, "Missing ledger(s) reported"
    assert summary["stray_elf_binary_count"] == 0, f"Stray ELF binaries: {summary['stray_elf_binaries']}"
    assert summary["semantically_complete_claim_count"] == 25, "Not all claim.json files semantically complete"
    assert len(report["labs"]) == 25, "Expected 25 per-lab records"
    for entry in report["labs"]:
        assert entry["status"] == "PASS", f"Lab {entry['lab']} status={entry['status']}"
    print(
        f"[PASS] Verification Report: 25/25 PASS ({summary['pass_rate_pct']:.1f}%), "
        f"0 FAIL, 0 TIMEOUT, 0 stray ELFs, total={report['total_runtime_sec']:.2f}s"
    )


def check_composition_invariants() -> None:
    # Stack 4 + C11: MLA-NSA x Disaggregated PD x Context-Parallel Ring x DVFS
    mla = load_claim("mla-nsa-attention-lab")["verified_claims"]
    pd = load_claim("disaggregated-pd-routing")["verified_claims"]
    cp = load_claim("context-parallel-ring-attn")["verified_claims"]
    dvfs = load_claim("dvfs-energy-pareto")["verified_metrics"]

    assert mla["mla_kv_compression_vs_gqa8"] >= 3.5
    assert mla["hybrid_mla_nsa_1g_attn_speedup_vs_gqa8_128k"] > 45.0
    assert mla["mla_naive_materialized_slowdown_vs_absorbed"] > 40.0  # C11
    assert pd["b200_100g_mla_pipe_vs_gqa_block_goodput_gain"] >= 7.0
    assert pd["static_pd_4_4_diurnal_slo_pct"] < 20.0  # C11
    assert pd["mooncake_pool_diurnal_speedup_vs_static_4_4"] > 5.0
    assert any(c["id"] == "C4_mla_latent_ring_rdma_regime_inversion" for c in cp)
    assert dvfs["h100_slo_aware_kernel_dvfs_energy_savings_pct"] > 25.0
    assert dvfs["h100_static_pl_350w_joint_slo_pct"] < 15.0  # C12
    print("[PASS] Stack 4 & C11 invariants verified (MLA-NSA x PD x CP-Ring x DVFS)")

    # Stack 5 + C9: FP8/FP4 Microscaling x Activation-Ckpt DP x Async P2P Ckpt x MoE EP x DiLoCo/DeMo
    fp = load_claim("fp8-fp4-microscaling-formats")["verified_claims"]
    ac = load_claim("activation-checkpointing-dp")["verified_claims"]
    ck = load_claim("async-checkpoint-recovery")["verified_claims"]
    moe = load_claim("moe-ep-alltoall-overlap")["verified_claims"]
    dl = load_claim("diloco-demo-comms")["verified_claims"]

    assert fp["nvfp4_vs_mxfp4_total_gain_outlier_12s_db"] > 6.0
    assert fp["mxfp8_e4m3_b32_grad_underflow_rate"] == 0.0
    assert fp["dead_end_nvfp4_b16_wide_grad_underflow_rate"] > 0.30  # C9
    assert fp["dead_end_fp8_e4m3_tensor_grad_underflow_rate"] > 0.35  # C9
    assert ac["intra_layer_dp_vs_bruteforce_mismatches"] == 0
    assert ac["7b_128k_60gb_h100_hybrid_dp_oh_pct"] <= 0.5
    assert ac["7b_4k_h100_sync_pcie5_offload_slowdown_x"] > 2.5  # C9
    assert any(c["id"] == "C4_elastic_hot_spare_straggler_eviction" for c in ck)
    assert any(c["id"] == "F2_every_step_pfs_backpressure" for c in ck)  # C9
    assert any(c["id"] == "C1_aux_loss_free_dynamic_bias" for c in moe)
    assert any(c["id"] == "C3_hierarchical_demo_diloco" for c in dl)
    print("[PASS] Stack 5 & C9 invariants verified (NVFP4/MXFP8 x ActCkpt-DP x Async-P2P x MoE x DiLoCo)")

    # Stack 6 + C10: BLT x On-Policy GKD x RegMix/Data Mixing
    blt = load_claim("byte-latent-tokenizer-lab")["verified_claims"]
    gkd = load_claim("distill-onpolicy-logit-lab")["verified_claims"]
    dm = load_claim("data-mixing-scaling-laws")["verified_claims"]

    assert blt["roundtrip_byte_mismatches"] == 0
    assert blt["blt_70b_code_p8_vs_bpe128k_flop_reduction_x"] > 1.9
    assert blt["dead_end_blt_70b_base64_collapse_decode_b64_slowdown_x"] > 8.0  # C10
    assert gkd["sparse_v128k_bucket_topk_max_grad_err"] == 0.0
    assert gkd["sparse_v128k_k64_compression_vs_fp16"] > 600.0
    assert gkd["topk_train_naive_k32_true_fkl"] > 2.0  # C10
    assert gkd["topk_train_bucket_k32_true_fkl"] < 0.1
    assert dm["smooth_10x_regmix_token_speedup_vs_prop"] > 1.5
    assert dm["smooth_10x_doremi_rawloss_token_speedup_vs_prop"] < 0.3  # C10
    assert dm["emergent_100x_grad_cosine_sim"] < -0.3  # C10
    print("[PASS] Stack 6 & C10 invariants verified (BLT x On-Policy GKD x RegMix)")

    # Stack 7 + C12 + C13: SpecTree x TTC x COCONUT x SSM Hybrid
    spec = load_claim("speculative-tree-medusa-eagle")["verified_claims"]
    ttc = load_claim("ttc-budget-forcing-lab")["verified_claims"]
    coco = load_claim("latent-reasoning-coconut")["verified_claims"]
    ssm = load_claim("ssm-hybrid-state-routing")["verified_claims"]

    assert spec["h100_fp8_eagle3_mid_alpha_optimal_speedup_by_B"]["B1_N64"] > 4.9
    assert spec["dead_end_static_n64_low_alpha_b16_speedup"] < 0.8  # C12
    assert spec["uncalibrated_T2_8_eagle_regression_pct"] < -50.0  # C12
    assert ttc["adaptive_vs_uniform_maj16_flop_reduction_x"] > 6.0
    assert ttc["dead_end_s1_easy_overforcing_r8_drop"] < -0.5  # C12
    assert dvfs["specdec_h100_b64_k4_alpha_star_energy_both_dvfs"] > dvfs["specdec_h100_b64_k4_alpha_star_energy_max_clock"]  # C12
    assert coco["stability_unnormalized_k32_norm_ratio"] > 18.0  # C13
    assert coco["stability_rmsnorm_residual_k32_effective_rank"] > 45.0
    assert coco["carry_k32_pure_latent_acc"] < 0.1  # C13
    assert coco["carry_k32_hybrid_p2_acc"] == 1.0
    assert ssm["niah_L8192_N64_jamba_12_5pct"] == 1.0
    assert ssm["niah_L8192_N64_deltanet_selective"] < 0.6  # C13
    print("[PASS] Stack 7, C12 & C13 invariants verified (SpecTree x TTC x COCONUT x SSM)")

    # Stack 8 + C7 + C8: Diffusion Caching x Speech Codec x VLM Pruning x RaBitQ
    diff = load_claim("diffusion-caching-step-distill")["verified_claims"]
    sp = load_claim("speech-codec-streaming-lab")["verified_claims"]
    vlm = load_claim("vlm-token-pruning-lab")["verified_claims"]
    rq = load_claim("rabitq-seismic-retrieval")["verified_claims"]

    assert diff["hybrid_reflow2_s12_taylorseer_m2_n2_speedup"] > 6.0
    assert diff["dead_end_teacache_on_4step_distill_d045_fid_vs_native_2step_ratio"] >= 13.0  # C7
    assert diff["dead_end_unaligned_taylor_bf16_m4_n5_theory_amp_x"] > 290.0  # C7
    mimi_claim = next(c for c in sp if c["id"] == "mimi_split_semantic_depth_duplex_breakthrough")
    assert mimi_claim["metrics"]["kv_compression_vs_75hz_q9_flat"] == 54.0
    assert mimi_claim["metrics"]["m2e_p95_tau0_ms"] < 200.0
    assert any(c["id"] == "dead_end_75hz_q9_flattened_ar_saturation" for c in sp)  # C8
    assert any(c["id"] == "hf_reversible_hybrid_breakthrough" for c in vlm)
    assert rq["rabitq_vs_ivfpq_and_bq"]["rabitq_1bit_pure"]["bytes_per_doc"] == 108.0
    print("[PASS] Stack 8, C7 & C8 invariants verified (Diffusion x Speech Codec x VLM x RaBitQ)")

    # Stack 9 + C6 + C13: T-MAC LUT x Monarch x Wafer-SRAM x Sketching SVD
    tmac = load_claim("tmac-lut-gemv-kernel")["verified_claims"]
    mon = load_claim("structured-linear-monarch")["verified_claims"]
    sram = load_claim("wafer-sram-dataflow-sim")["verified_metrics"]
    svd = load_claim("randomized-sketching-svd")["verified_claims"]

    assert tmac["tmac_exact_int_err"] == 0
    assert tmac["b1_4096x4096_1bit_speedup_vs_deq_fma"] > 13.0
    assert tmac["analytical_amx_int8_crossover_B_star"] <= 2  # C6
    assert tmac["measured_int4_b64_vnni_speedup_over_tmac"] > 1.7  # C6
    assert mon["monarch_posthoc_dense_gaussian_rel_fro_err_n256"] > 0.85  # C6
    assert mon["h100_n16384_b1024_monarch_sram_fused_speedup"] > 24.0
    assert sram["groq_to_b200_capex_per_gb_ratio"] > 350.0  # C6
    assert sram["groq_vs_b200_70b_b64_32k_cost_ratio_x"] > 80.0  # C6
    assert sram["llama3_70b_b1_1k_wse3_pinned_tok_s"] > 2400.0
    assert svd["kv_needle_countsketch_fail_rate_gt10pct"] > 0.70  # C13
    assert svd["kv_needle_countsketch_precond_mean_err"] == 0.0
    assert svd["galore_warm_start_q1_speedup_vs_exact"] > 4.0
    print("[PASS] Stack 9, C6 & C13 invariants verified (T-MAC x Monarch x Wafer-SRAM x Sketching)")


def main() -> int:
    check_deliverables()
    check_verification_report()
    check_composition_invariants()
    print("\nALL VERIFIER-WAVE-5-TO-8 GATES PASSED (25/25 labs + Stacks 4-9 + Collisions C6-C13).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
