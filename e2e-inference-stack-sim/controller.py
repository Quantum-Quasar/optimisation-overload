"""
Novel Cross-Layer Co-Optimization Algorithms for `e2e-inference-stack-sim`:
  1. `OmniServe-Control` (Joint-SLO Stack Controller):
     Closed-form joint optimizer coupling:
       - SpecDec-Aware Dynamic Elastic PD ratio r_PD*(t) = W_P / (W_P + W_D / tau(N*))
         with queue-pressure feedback & hysteresis damping
       - Batch- and DVFS-aware EAGLE-3 tree sizing N*(B, alpha, f_D)
       - Rack-PD-PowerShift + ridge-clamped Op-KKT-DVFS frequencies (f_P*, f_D*)
       - TierGate-KV admission threshold p*_reuse + Transfer-vs-Recompute gate
  2. `Bottleneck-Migration Amdahl Auditor`:
     Quantifies exact Amdahl sub-additive composition gap vs. naive multiplicative
     speedup product and tracks stage-by-stage bottleneck migration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from hardware_models import (
    ModelSpec,
    RackHardwareSpec,
    compute_decode_step_breakdown,
    eagle3_crossover_batch_size,
    eagle3_expected_accepted_tokens,
    tiergate_admission_threshold,
)


@dataclass(frozen=True)
class OmniServeDecision:
    n_prefill_replicas: int
    n_decode_replicas: int
    spec_tree_nodes: int
    f_prefill_mhz: float
    f_decode_mhz: float
    p_prefill_gpu_w: float
    p_decode_gpu_w: float
    shifted_power_w: float
    tiergate_p_star: float
    expected_tau: float
    decode_energy_j_per_tok: float


def compute_exact_specdec_dvfs_alpha_star(
    hw: RackHardwareSpec,
    model: ModelSpec,
    tp_gpus: int,
    batch_size: int,
    avg_seq_len: int,
    weight_precision: str,
    kv_mode: str,
    tree_nodes: int,
    fused_sampling: bool = True,
    compare_against_dvfs_ar: bool = True,
) -> float:
    """
    Computes exact energy break-even acceptance rate alpha*(B, N) where
    E_SD(B, N) / tau(alpha*, N) == E_AR(B) via monotone bisection (<1e-12 residual).
    When `compare_against_dvfs_ar=True`, compares against ridge-DVFS-optimized AR
    (exposing the exact upward shift in alpha* proved in dvfs-energy-pareto).
    """
    if tree_nodes <= 0:
        return 0.0

    _, _, ai_ar = compute_decode_step_breakdown(
        hw, model, tp_gpus, batch_size, avg_seq_len, weight_precision, kv_mode,
        freq_mhz=hw.f_max_mhz, spec_tree_nodes=0, fused_sampling=fused_sampling,
    )
    f_ar = hw.ridge_frequency_mhz(ai_ar, weight_precision) if compare_against_dvfs_ar else hw.f_max_mhz
    stages_ar, p_ar_w, _ = compute_decode_step_breakdown(
        hw, model, tp_gpus, batch_size, avg_seq_len, weight_precision, kv_mode,
        freq_mhz=f_ar, spec_tree_nodes=0, fused_sampling=fused_sampling,
    )
    t_ar_s = sum(stages_ar.values()) * 1e-3
    e_ar_per_tok_j = (p_ar_w * tp_gpus * t_ar_s) / max(1, batch_size)

    _, _, ai_sd = compute_decode_step_breakdown(
        hw, model, tp_gpus, batch_size, avg_seq_len, weight_precision, kv_mode,
        freq_mhz=hw.f_max_mhz, spec_tree_nodes=tree_nodes, fused_sampling=fused_sampling,
    )
    f_sd = hw.ridge_frequency_mhz(ai_sd, weight_precision) if compare_against_dvfs_ar else hw.f_max_mhz
    stages_sd, p_sd_w, _ = compute_decode_step_breakdown(
        hw, model, tp_gpus, batch_size, avg_seq_len, weight_precision, kv_mode,
        freq_mhz=f_sd, spec_tree_nodes=tree_nodes, fused_sampling=fused_sampling,
    )
    t_sd_s = sum(stages_sd.values()) * 1e-3
    e_sd_step_per_seq_j = (p_sd_w * tp_gpus * t_sd_s) / max(1, batch_size)

    req_tau = e_sd_step_per_seq_j / max(1e-12, e_ar_per_tok_j)
    if req_tau <= 1.0:
        return 0.0
    if req_tau >= eagle3_expected_accepted_tokens(0.98, tree_nodes):
        return 0.99

    lo, hi = 0.0, 0.98
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if eagle3_expected_accepted_tokens(mid, tree_nodes) < req_tau:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_omniserve_control(
    hw: RackHardwareSpec,
    model: ModelSpec,
    tp_gpus: int,
    total_replicas: int,
    prefill_work_rate: float,
    decode_work_rate_ar: float,
    prev_n_prefill: int,
    active_decode_batch: int,
    avg_seq_len: int,
    weight_precision: str,
    kv_mode: str,
    alpha_hat: float,
    tpot_slo_ms: float,
    prefill_queue_ratio: float = 0.0,
    t_nvme_write_ms: float = 0.048,
    t_nvme_read_ms: float = 0.036,
    t_recompute_block_ms: float = 1.25,
    hysteresis_margin: float = 0.12,
    fused_sampling: bool = True,
) -> OmniServeDecision:
    """
    Closed-form `OmniServe-Control` joint optimizer:
      Step 1: Jointly optimize (N_tree*, f_D*) over N in {0, 4, 8, 16, 32, 64} to maximize
              goodput/Watt subject to B <= B*(N), f_D >= f_ridge(I_D), and TPOT <= tpot_slo_ms.
      Step 2: Couple SpecDec speedup tau(N*) into the Elastic PD ratio:
              r_PD*(t) = W_P / (W_P + W_D_AR / tau(N*)) + queue-pressure boost,
              with hysteresis damping to eliminate oscillation.
      Step 3: Shift unused Decode power headroom (P_cap_uniform - P_D) to Prefill GPUs
              under the exact rack cap n_P * P_P + n_D * P_D <= P_rack (`Rack-PD-PowerShift`).
      Step 4: Compute exact `TierGate-KV` threshold p*_reuse.
    """
    # 1. Joint (N_tree, f_D) optimization maximizing goodput/Watt without energy inversion
    b = max(1, active_decode_batch)
    candidates = [0, 4, 8, 16, 32, 64]
    best_score = -1.0
    best_cfg = None

    for n_tree in candidates:
        # Guardrail C12: never deploy tree N above hardware batch crossover B*(N)
        if n_tree > 0 and b > eagle3_crossover_batch_size(n_tree, hw.name) * 1.15:
            continue

        _, _, ai = compute_decode_step_breakdown(
            hw, model, tp_gpus, b, avg_seq_len, weight_precision, kv_mode,
            freq_mhz=hw.f_max_mhz, spec_tree_nodes=n_tree, fused_sampling=fused_sampling,
        )
        f_ridge = hw.ridge_frequency_mhz(ai, weight_precision)
        tau = eagle3_expected_accepted_tokens(alpha_hat, n_tree)

        stages_r, p_r_w, _ = compute_decode_step_breakdown(
            hw, model, tp_gpus, b, avg_seq_len, weight_precision, kv_mode,
            freq_mhz=f_ridge, spec_tree_nodes=n_tree, fused_sampling=fused_sampling,
        )
        tpot_r_ms = sum(stages_r.values()) / tau
        f_d = f_ridge
        if tpot_r_ms > tpot_slo_ms * 0.90 and f_ridge < hw.f_max_mhz:
            scale = min(hw.f_max_mhz / max(1.0, f_ridge), tpot_r_ms / max(1.0, tpot_slo_ms * 0.88))
            f_d = min(hw.f_max_mhz, f_ridge * scale)
            stages_r, p_r_w, _ = compute_decode_step_breakdown(
                hw, model, tp_gpus, b, avg_seq_len, weight_precision, kv_mode,
                freq_mhz=f_d, spec_tree_nodes=n_tree, fused_sampling=fused_sampling,
            )
            tpot_r_ms = sum(stages_r.values()) / tau

        step_s = sum(stages_r.values()) * 1e-3
        tok_per_s = (b * tau) / max(1e-9, step_s)
        total_w_rep = p_r_w * tp_gpus
        j_per_tok = total_w_rep / max(1e-9, tok_per_s)
        slo_factor = 1.0 if tpot_r_ms <= tpot_slo_ms else max(0.05, tpot_slo_ms / tpot_r_ms) ** 3
        score = (tok_per_s / max(1.0, total_w_rep)) * slo_factor

        if score > best_score:
            best_score = score
            best_cfg = (n_tree, f_d, p_r_w, tau, j_per_tok)

    assert best_cfg is not None
    n_tree_star, f_d_star, p_d_gpu_w, tau_star, j_per_tok_star = best_cfg

    # 2. SpecDec-Coupled Elastic PD split: faster decode shifts optimal r_PD* upward toward Prefill!
    eff_decode_work = decode_work_rate_ar / max(1.0, tau_star)
    total_w = max(1e-9, prefill_work_rate + eff_decode_work)
    r_target = prefill_work_rate / total_w
    # Queue-pressure feedback: if prefill queue wait approaches SLO, add headroom
    if prefill_queue_ratio > 0.25:
        r_target = min(0.88, r_target + 0.25 * min(1.0, prefill_queue_ratio))

    raw_n_p = int(round(r_target * total_replicas))
    raw_n_p = max(1, min(total_replicas - 1, raw_n_p)) if total_replicas >= 2 else 1

    prev_r = prev_n_prefill / max(1, total_replicas)
    if (
        prefill_queue_ratio <= 0.35
        and abs(r_target - prev_r) < hysteresis_margin
        and 1 <= prev_n_prefill <= max(1, total_replicas - 1)
    ):
        n_p = prev_n_prefill
    else:
        n_p = raw_n_p
    n_d = max(0, total_replicas - n_p)

    # 3. Rack-PD-PowerShift: exact rack power-budget conservation
    n_p_gpus = n_p * tp_gpus
    n_d_gpus = n_d * tp_gpus
    uniform_cap_w = hw.rack_gpu_power_cap_w / hw.num_gpus

    max_d_gpu_w = min(hw.tdp_w, hw.rack_gpu_power_cap_w / max(1, hw.num_gpus))
    if p_d_gpu_w > max_d_gpu_w:
        f_d_star = hw.max_freq_for_power_w(max_d_gpu_w, sm_activity=0.75)
        _, p_d_gpu_w, _ = compute_decode_step_breakdown(
            hw, model, tp_gpus, b, avg_seq_len, weight_precision, kv_mode,
            freq_mhz=f_d_star, spec_tree_nodes=n_tree_star, fused_sampling=fused_sampling,
        )

    rem_rack_w = max(0.0, hw.rack_gpu_power_cap_w - n_d_gpus * p_d_gpu_w)
    if n_p_gpus > 0:
        p_p_budget_gpu_w = min(hw.tdp_w, rem_rack_w / n_p_gpus)
        f_p_star = hw.max_freq_for_power_w(p_p_budget_gpu_w, sm_activity=1.0)
        p_p_actual_gpu_w = hw.gpu_power_w(f_p_star, sm_activity=1.0)
        shifted_w = max(0.0, n_d_gpus * (uniform_cap_w - p_d_gpu_w))
    else:
        p_p_actual_gpu_w = 0.0
        f_p_star = hw.f_max_mhz
        shifted_w = 0.0

    # 4. Exact TierGate-KV admission threshold
    p_star_reuse = tiergate_admission_threshold(t_nvme_write_ms, t_nvme_read_ms, t_recompute_block_ms)

    return OmniServeDecision(
        n_prefill_replicas=n_p,
        n_decode_replicas=n_d,
        spec_tree_nodes=n_tree_star,
        f_prefill_mhz=f_p_star,
        f_decode_mhz=f_d_star,
        p_prefill_gpu_w=p_p_actual_gpu_w,
        p_decode_gpu_w=p_d_gpu_w,
        shifted_power_w=shifted_w,
        tiergate_p_star=p_star_reuse,
        expected_tau=tau_star,
        decode_energy_j_per_tok=j_per_tok_star,
    )


def analyze_stack_composition(
    hw: RackHardwareSpec,
    model: ModelSpec,
    tp_gpus: int,
    batch_size: int = 8,
    avg_seq_len: int = 65536,
    alpha_hat: float = 0.78,
) -> Dict[str, object]:
    """
    Bottleneck-Migration Amdahl Auditor:
    Traces incremental stacking from BF16 GQA-8 baseline -> +MLA/KIVI+Quest -> +FP8
    -> +EAGLE-3 -> +Fused Top-p/XGrammar -> +OmniServe-Control, computing:
      - Stage-by-stage latency breakdown (ms/out_tok)
      - Dominant bottleneck at each layer (tracking KV-BW -> Compute -> Sampling -> Launch/Net)
      - True composed end-to-end speedup vs. naive multiplicative product of isolated gains
      - Exact Amdahl sub-additive gap ratio
    """
    kv_opt_mode = "mla_nsa_fp8" if model.has_native_mla else "kivi3b_quest"
    weight_opt_prec = "mxfp4" if (model.is_moe and "H100" in hw.name) else "fp8"

    configs = [
        ("S0_BF16_GQA8_Base", "bf16", "gqa_bf16", 0, False, hw.f_max_mhz),
        ("S1_KV_Opt_Precision", weight_opt_prec, kv_opt_mode, 0, False, hw.f_max_mhz),
        ("S2_Plus_EAGLE3", weight_opt_prec, kv_opt_mode, 16 if batch_size <= 16 else 8, False, hw.f_max_mhz),
        ("S3_Plus_Fused_Sampling", weight_opt_prec, kv_opt_mode, 16 if batch_size <= 16 else 8, True, hw.f_max_mhz),
    ]

    _, _, ai_opt = compute_decode_step_breakdown(
        hw, model, tp_gpus, batch_size, avg_seq_len, weight_opt_prec, kv_opt_mode,
        freq_mhz=hw.f_max_mhz, spec_tree_nodes=16 if batch_size <= 16 else 8, fused_sampling=True,
    )
    f_ridge = hw.ridge_frequency_mhz(ai_opt, weight_opt_prec)
    configs.append(("S4_OmniServe_DVFS", weight_opt_prec, kv_opt_mode, 16 if batch_size <= 16 else 8, True, f_ridge))

    rows: List[Dict[str, object]] = []
    base_tpot_ms = None
    base_j_per_tok = None
    base_stages = None

    for name, w_prec, kv_m, n_tree, fused_s, f_mhz in configs:
        stages, p_w, _ = compute_decode_step_breakdown(
            hw, model, tp_gpus, batch_size, avg_seq_len, w_prec, kv_m,
            freq_mhz=f_mhz, spec_tree_nodes=n_tree, fused_sampling=fused_s,
        )
        tau = eagle3_expected_accepted_tokens(alpha_hat, n_tree)
        step_ms = sum(stages.values())
        tpot_ms = step_ms / tau
        j_per_tok = (p_w * tp_gpus * (step_ms * 1e-3)) / (batch_size * tau)
        dom_stage = max(stages.items(), key=lambda kv: kv[1])[0]
        dom_share_pct = 100.0 * stages[dom_stage] / max(1e-9, step_ms)

        if base_tpot_ms is None:
            base_tpot_ms = tpot_ms
            base_j_per_tok = j_per_tok
            base_stages = stages
        rows.append({
            "stage_name": name,
            "tpot_ms": round(tpot_ms, 4),
            "step_ms": round(step_ms, 4),
            "speedup_vs_base": round(base_tpot_ms / tpot_ms, 3),
            "energy_j_per_tok": round(j_per_tok, 5),
            "energy_savings_pct": round(100.0 * (1.0 - j_per_tok / base_j_per_tok), 2),
            "dominant_bottleneck": dom_stage,
            "dominant_share_pct": round(dom_share_pct, 1),
            "freq_mhz": round(f_mhz, 1),
            "tau": round(tau, 3),
            "stages_ms": {k: round(v, 4) for k, v in stages.items()},
        })

    assert base_stages is not None
    final_stages = rows[-1]["stages_ms"]
    s_kv = base_stages["kv_attn_ms"] / max(1e-6, final_stages["kv_attn_ms"])
    s_weight = base_stages["weight_compute_ms"] / max(1e-6, final_stages["weight_compute_ms"])
    s_samp = base_stages["sampling_ms"] / max(1e-6, final_stages["sampling_ms"])
    s_spec = rows[-1]["tau"]
    naive_mult_speedup = s_kv * s_weight * s_samp * s_spec
    true_composed_speedup = rows[-1]["speedup_vs_base"]

    return {
        "hardware": hw.name,
        "model": model.name,
        "batch_size": batch_size,
        "avg_seq_len": avg_seq_len,
        "stages": rows,
        "isolated_speedups": {
            "kv_attn": round(s_kv, 2),
            "weight_precision": round(s_weight, 2),
            "sampling_xgrammar": round(s_samp, 2),
            "specdec_tau": round(s_spec, 2),
        },
        "naive_multiplicative_speedup": round(naive_mult_speedup, 2),
        "true_composed_speedup": true_composed_speedup,
        "amdahl_subadditive_ratio": round(true_composed_speedup / max(1e-9, naive_mult_speedup), 4),
        "bottleneck_migration_path": [r["dominant_bottleneck"] for r in rows],
    }
