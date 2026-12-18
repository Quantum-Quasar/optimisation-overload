"""
Deterministic Discrete-Event + Roofline Full-Stack LLM Serving Simulator
for `e2e-inference-stack-sim` (Wave 13, Loop 9/10).

Models 8x H100-SXM5 and 8x B200-SXM racks serving Llama-3.1-70B and DeepSeek-V3-671B-MoE
across 3 production workloads:
  (a) short_chat     : Short-prompt bursty interactive chat (512-2048 in, 256-512 out)
  (b) long_rag       : 64K-128K Long-Context RAG with shared prefix corpus & Zipf reuse
  (c) diurnal_shift  : 3-phase diurnal shift (Prefill-heavy RAG -> Chat -> Decode-heavy Reasoning)

Tracks end-to-end:
  TTFT (p50/p99), TPOT/ITL (p50/p99), Joint SLO Attainment (%), Goodput (tok/s/rack),
  Energy (J/out_tok), $/1M output tokens, peak rack power & cap violations, NVMe writes (GB),
  and dominant stage bottleneck.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from controller import solve_omniserve_control
from hardware_models import (
    B200_SXM_8X,
    DEEPSEEK_671B_MOE,
    H100_SXM5_8X,
    INTERCONNECT_BW_GB_S,
    LLAMA_70B,
    ModelSpec,
    RackHardwareSpec,
    compute_decode_step_breakdown,
    compute_prefill_time_and_power,
    eagle3_expected_accepted_tokens,
    layerwise_pipelined_ttft_s,
    tiergate_admission_threshold,
)


@dataclass(frozen=True)
class RequestSpec:
    req_id: int
    arrival_s: float
    prompt_len: int
    output_len: int
    prefix_hit_frac: float
    reuse_prob: float
    phase: str
    ttft_slo_ms: float
    tpot_slo_ms: float


@dataclass(frozen=True)
class StackConfig:
    name: str
    weight_precision: str           # "bf16" | "fp8" | "mxfp4"
    kv_mode: str                    # "gqa_bf16" | "gqa_fp8" | "kivi3b_quest" | "kivi2b_quest" | "mla_bf16" | "mla_nsa_fp8"
    pd_mode: str                    # "colocated_fcfs" | "colocated_cp512" | "static_pd_4_4" | "dynamic_pd" | "omniserve"
    interconnect: str               # "100g_eth" | "400g_ib" | "nvlink"
    pipelined_kv: bool
    specdec_mode: str               # "off" | "fixed_n64" | "adaptive_eagle3" | "omniserve_gated"
    fused_sampling: bool
    dvfs_mode: str                  # "max_clock_uniform_cap" | "static_power_cap" | "aggressive_underclock" | "omniserve_powershift"
    tiergate_kv: bool
    lookahead_prefetch: bool
    alpha_hat: float = 0.78
    static_cap_w: Optional[float] = None
    forced_batch_floor: int = 1


@dataclass(frozen=True)
class SimulationResult:
    config_name: str
    hardware: str
    model: str
    workload: str
    num_requests: int
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    itl_p99_ms: float
    joint_slo_pct: float
    goodput_tok_s: float
    total_tok_s: float
    energy_j_per_out_tok: float
    cost_usd_per_1m_out_tok: float
    goodput_per_watt: float
    peak_rack_power_w: float
    avg_rack_power_w: float
    rack_cap_violations: int
    nvme_writes_gb: float
    dominant_bottleneck: str
    shifted_power_avg_w: float


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def generate_workload(workload: str, hw: RackHardwareSpec, model: ModelSpec, seed: int = 42) -> List[RequestSpec]:
    """
    Deterministic production trace generator calibrated to ~70-85% of optimized rack capacity
    across all 3 workloads (short_chat, long_rag, diurnal_shift).
    """
    rng = random.Random(seed)
    reqs: List[RequestSpec] = []
    hw_scale = 2.15 if "B200" in hw.name else 1.0
    moe_scale = 2.6 if model.is_moe else 1.0

    if workload == "short_chat":
        n_reqs = 180
        t = 0.0
        base_rps = 16.0 * hw_scale * (1.5 if model.is_moe else 1.0)
        for i in range(n_reqs):
            burst = 1.75 if (i % 30) < 10 else 0.78
            dt = rng.expovariate(base_rps * burst)
            t += dt
            prompt_len = rng.randint(512, 2048)
            output_len = rng.randint(256, 512)
            reuse_p = 0.03 if rng.random() < 0.75 else 0.35
            hit_f = 0.10 if rng.random() < 0.30 else 0.0
            reqs.append(RequestSpec(
                req_id=i, arrival_s=t, prompt_len=prompt_len, output_len=output_len,
                prefix_hit_frac=hit_f, reuse_prob=reuse_p, phase="chat",
                ttft_slo_ms=500.0, tpot_slo_ms=25.0,
            ))

    elif workload == "long_rag":
        n_reqs = 90
        t = 0.0
        # Calibrated to ~75% of optimized 8-GPU rack prefill capacity for 64K-128K prompts
        base_rps = 0.34 * hw_scale * moe_scale
        for i in range(n_reqs):
            dt = rng.expovariate(base_rps)
            t += dt
            prompt_len = rng.randint(65536, 131072)
            output_len = rng.randint(128, 256)
            is_hot = rng.random() < 0.55
            hit_f = 0.75 if is_hot else 0.0
            reuse_p = 0.45 if is_hot else 0.02
            reqs.append(RequestSpec(
                req_id=i, arrival_s=t, prompt_len=prompt_len, output_len=output_len,
                prefix_hit_frac=hit_f, reuse_prob=reuse_p, phase="rag",
                ttft_slo_ms=6000.0, tpot_slo_ms=35.0,
            ))

    elif workload == "diurnal_shift":
        # 3-phase diurnal shift:
        #   Phase 1 (0..44): 32K-64K RAG (prefill-heavy, r* ~ 0.85)
        #   Phase 2 (45..104): Balanced Chat (r* ~ 0.45)
        #   Phase 3 (105..164): Long-output Reasoning (decode-heavy, r* ~ 0.15)
        t = 0.0
        idx = 0
        # Phase 1: Prefill-heavy RAG
        for _ in range(45):
            t += rng.expovariate(0.78 * hw_scale * moe_scale)
            reqs.append(RequestSpec(
                req_id=idx, arrival_s=t, prompt_len=rng.randint(32768, 65536),
                output_len=rng.randint(96, 192), prefix_hit_frac=0.50 if rng.random() < 0.5 else 0.0,
                reuse_prob=0.35 if rng.random() < 0.5 else 0.02, phase="diurnal_rag",
                ttft_slo_ms=4000.0, tpot_slo_ms=30.0,
            ))
            idx += 1
        # Phase 2: Balanced Chat
        for _ in range(60):
            t += rng.expovariate(8.0 * hw_scale * (1.4 if model.is_moe else 1.0))
            reqs.append(RequestSpec(
                req_id=idx, arrival_s=t, prompt_len=rng.randint(1024, 4096),
                output_len=rng.randint(256, 512), prefix_hit_frac=0.15 if rng.random() < 0.3 else 0.0,
                reuse_prob=0.15, phase="diurnal_chat",
                ttft_slo_ms=1200.0, tpot_slo_ms=30.0,
            ))
            idx += 1
        # Phase 3: Decode-heavy Reasoning
        for _ in range(60):
            t += rng.expovariate(6.0 * hw_scale * (1.4 if model.is_moe else 1.0))
            reqs.append(RequestSpec(
                req_id=idx, arrival_s=t, prompt_len=rng.randint(512, 1536),
                output_len=rng.randint(1024, 2048), prefix_hit_frac=0.0,
                reuse_prob=0.02, phase="diurnal_reasoning",
                ttft_slo_ms=1200.0, tpot_slo_ms=30.0,
            ))
            idx += 1
    else:
        raise ValueError(f"Unknown workload: {workload}")

    return reqs


def _determine_tp_and_replicas(hw: RackHardwareSpec, model: ModelSpec, weight_precision: str) -> Tuple[int, int]:
    """
    Determines minimum feasible tensor-parallelism degree `tp_gpus` per replica on an 8-GPU rack
    leaving room for KV cache, and total replicas = 8 // tp_gpus.
    """
    w_gb = model.weight_bytes_total(weight_precision) / 1e9
    for tp in (1, 2, 4, 8):
        if w_gb <= 0.75 * tp * hw.hbm_gb_per_gpu:
            return tp, hw.num_gpus // tp
    return 8, 1


def simulate_rack_serving(
    hw: RackHardwareSpec,
    model: ModelSpec,
    workload: str,
    cfg: StackConfig,
    seed: int = 42,
) -> SimulationResult:
    """
    Runs a deterministic discrete-event + roofline simulation of `cfg` on `hw` serving `model`.
    """
    reqs = generate_workload(workload, hw, model, seed=seed)
    tp_gpus, total_replicas = _determine_tp_and_replicas(hw, model, cfg.weight_precision)

    if total_replicas == 1:
        virtual_lanes = 8
        lane_tp = 1
        eff_tp_for_model = 8
    else:
        virtual_lanes = total_replicas
        lane_tp = tp_gpus
        eff_tp_for_model = tp_gpus

    interconnect_bw = INTERCONNECT_BW_GB_S[cfg.interconnect]
    uniform_gpu_cap_w = hw.rack_gpu_power_cap_w / hw.num_gpus

    # Compute HBM KV capacity per rack (GB)
    w_total_gb = (model.weight_bytes_total(cfg.weight_precision) / 1e9) * total_replicas
    hbm_kv_cap_gb = max(16.0, hw.total_hbm_gb - w_total_gb - 8.0 * hw.num_gpus)

    lane_free_s = [0.0 for _ in range(virtual_lanes)]
    decode_active_until: List[Tuple[float, int, float]] = []

    ttfts_ms: List[float] = []
    tpots_ms: List[float] = []
    itls_ms: List[float] = []
    slo_hits = 0
    total_out_tokens = 0
    goodput_out_tokens = 0
    total_energy_j = 0.0
    nvme_writes_gb = 0.0
    rack_cap_violations = 0
    peak_rack_power_w = 0.0
    rack_power_samples: List[float] = []
    shifted_power_samples: List[float] = []
    stage_accum_ms = {
        "weight_compute_ms": 0.0,
        "kv_attn_ms": 0.0,
        "sampling_ms": 0.0,
        "tier_net_ms": 0.0,
        "launch_sync_ms": 0.0,
    }

    n_p_lanes = max(1, virtual_lanes // 2)
    prev_phase = reqs[0].phase
    drain_penalty_s = 0.0

    for idx, req in enumerate(reqs):
        now = req.arrival_s

        decode_active_until = [x for x in decode_active_until if x[0] > now]
        active_dec_count = len(decode_active_until)
        active_kv_gb = sum(x[2] for x in decode_active_until)

        win_start = max(0, idx - 8)
        win_reqs = reqs[win_start : idx + 1]
        avg_in = sum(r.prompt_len for r in win_reqs) / len(win_reqs)
        avg_out = sum(r.output_len for r in win_reqs) / len(win_reqs)

        t_p_est_s, _ = compute_prefill_time_and_power(
            hw, model, eff_tp_for_model, int(avg_in), cfg.weight_precision, cfg.kv_mode, hw.f_max_mhz
        )
        stages_est, _, _ = compute_decode_step_breakdown(
            hw, model, eff_tp_for_model, max(1, min(32, active_dec_count + 1)),
            int(avg_in + 0.5 * avg_out), cfg.weight_precision, cfg.kv_mode,
            hw.f_max_mhz, spec_tree_nodes=0, fused_sampling=cfg.fused_sampling,
        )
        t_d_est_s = (sum(stages_est.values()) * 1e-3) * avg_out / max(1.0, min(16.0, active_dec_count + 2.0))
        w_p_rate = t_p_est_s
        w_d_rate = t_d_est_s

        is_disagg = cfg.pd_mode in ("static_pd_4_4", "dynamic_pd", "omniserve")
        batch_per_decode_lane = max(
            cfg.forced_batch_floor,
            int(math.ceil((active_dec_count + 1) / max(1, virtual_lanes - n_p_lanes if is_disagg else virtual_lanes))),
        )

        # Current prefill queue pressure (normalized to TTFT SLO)
        cur_p_wait_ms = max(0.0, min(lane_free_s[: max(1, n_p_lanes)]) - now) * 1e3
        p_queue_ratio = cur_p_wait_ms / max(1.0, req.ttft_slo_ms)

        if cfg.pd_mode == "omniserve":
            dec = solve_omniserve_control(
                hw=hw,
                model=model,
                tp_gpus=lane_tp,
                total_replicas=virtual_lanes,
                prefill_work_rate=w_p_rate,
                decode_work_rate_ar=w_d_rate,
                prev_n_prefill=n_p_lanes,
                active_decode_batch=batch_per_decode_lane,
                avg_seq_len=int(req.prompt_len + 0.5 * req.output_len),
                weight_precision=cfg.weight_precision,
                kv_mode=cfg.kv_mode,
                alpha_hat=cfg.alpha_hat,
                tpot_slo_ms=req.tpot_slo_ms,
                prefill_queue_ratio=p_queue_ratio,
                fused_sampling=cfg.fused_sampling,
            )
            if dec.n_prefill_replicas != n_p_lanes:
                drain_penalty_s = 0.25
                n_p_lanes = dec.n_prefill_replicas
            else:
                drain_penalty_s = 0.0
            n_d_lanes = max(1, virtual_lanes - n_p_lanes)
            spec_nodes = dec.spec_tree_nodes if cfg.specdec_mode != "off" else 0
            f_p_mhz = dec.f_prefill_mhz
            f_d_mhz = dec.f_decode_mhz
            shifted_w = dec.shifted_power_w
            p_star_reuse = dec.tiergate_p_star
        else:
            shifted_w = 0.0
            p_star_reuse = tiergate_admission_threshold(0.048, 0.036, 1.25)
            if cfg.pd_mode == "static_pd_4_4":
                n_p_lanes = max(1, virtual_lanes // 2)
                n_d_lanes = max(1, virtual_lanes - n_p_lanes)
                drain_penalty_s = 0.0
            elif cfg.pd_mode == "dynamic_pd":
                r_opt = w_p_rate / max(1e-9, w_p_rate + w_d_rate)
                if p_queue_ratio > 0.30:
                    r_opt = min(0.85, r_opt + 0.20)
                new_np = max(1, min(virtual_lanes - 1, int(round(r_opt * virtual_lanes))))
                if abs(new_np - n_p_lanes) >= 1 and (req.phase != prev_phase or p_queue_ratio > 0.40):
                    drain_penalty_s = 0.25
                    n_p_lanes = new_np
                else:
                    drain_penalty_s = 0.0
                n_d_lanes = max(1, virtual_lanes - n_p_lanes)
            else:
                n_p_lanes = virtual_lanes
                n_d_lanes = virtual_lanes
                drain_penalty_s = 0.0

            if cfg.specdec_mode == "off":
                spec_nodes = 0
            elif cfg.specdec_mode == "fixed_n64":
                spec_nodes = 64
            elif cfg.specdec_mode == "adaptive_eagle3":
                if batch_per_decode_lane <= 4:
                    spec_nodes = 64
                elif batch_per_decode_lane <= 16:
                    spec_nodes = 16
                elif batch_per_decode_lane <= 32:
                    spec_nodes = 8
                else:
                    spec_nodes = 4
            else:
                spec_nodes = 16 if batch_per_decode_lane <= 16 else 4

            if cfg.dvfs_mode == "max_clock_uniform_cap":
                f_p_mhz = hw.max_freq_for_power_w(uniform_gpu_cap_w, sm_activity=0.95)
                f_d_mhz = hw.max_freq_for_power_w(uniform_gpu_cap_w, sm_activity=0.60)
            elif cfg.dvfs_mode == "static_power_cap":
                cap_w = cfg.static_cap_w if cfg.static_cap_w is not None else (350.0 if "H100" in hw.name else 500.0)
                f_p_mhz = hw.max_freq_for_power_w(cap_w, sm_activity=0.95)
                f_d_mhz = hw.max_freq_for_power_w(cap_w, sm_activity=0.60)
            elif cfg.dvfs_mode == "aggressive_underclock":
                f_p_mhz = hw.max_freq_for_power_w(uniform_gpu_cap_w, sm_activity=0.95)
                f_d_mhz = hw.f_min_mhz
            else:
                f_p_mhz = hw.max_freq_for_power_w(uniform_gpu_cap_w, sm_activity=0.95)
                f_d_mhz = hw.max_freq_for_power_w(uniform_gpu_cap_w, sm_activity=0.60)

        prev_phase = req.phase

        # --- Prefill + KV Transfer + Prefix Tiering ---
        kv_bytes_full = model.kv_bytes_per_token(cfg.kv_mode) * req.prompt_len
        kv_gb_full = kv_bytes_full / 1e9

        eff_prompt_tokens = req.prompt_len
        prefix_fetch_s = 0.0
        if req.prefix_hit_frac > 0.0 and cfg.pd_mode in ("dynamic_pd", "omniserve"):
            hit_tokens = int(req.prompt_len * req.prefix_hit_frac)
            hit_kv_gb = (model.kv_bytes_per_token(cfg.kv_mode) * hit_tokens) / 1e9
            t_recomp_hit_s, _ = compute_prefill_time_and_power(
                hw, model, eff_tp_for_model, hit_tokens, cfg.weight_precision, cfg.kv_mode, f_p_mhz
            )
            fetch_bw = hw.cxl_bw_gb_s if active_kv_gb < hw.cxl_dram_gb_per_rack * 0.5 else hw.nvme_raid0_bw_gb_s
            t_fetch_hit_s = hit_kv_gb / fetch_bw
            if t_fetch_hit_s < t_recomp_hit_s:
                eff_prompt_tokens = max(128, req.prompt_len - hit_tokens)
                prefix_fetch_s = t_fetch_hit_s

        lane_speed_scale = (virtual_lanes / total_replicas) if total_replicas == 1 else 1.0
        t_prefill_raw_s, p_prefill_gpu_w = compute_prefill_time_and_power(
            hw, model, eff_tp_for_model, eff_prompt_tokens, cfg.weight_precision, cfg.kv_mode, f_p_mhz
        )
        t_prefill_s = t_prefill_raw_s * lane_speed_scale + prefix_fetch_s

        if is_disagg:
            t_transfer_s = kv_gb_full / interconnect_bw
            t_exec_ttft_s = layerwise_pipelined_ttft_s(
                t_prefill_s, t_transfer_s, model.num_layers, pipelined=cfg.pipelined_kv
            )
        else:
            t_transfer_s = 0.0
            t_exec_ttft_s = t_prefill_s

        p_lane_range = range(0, n_p_lanes)
        best_p_lane = min(p_lane_range, key=lambda l: lane_free_s[l])
        start_s = max(now, lane_free_s[best_p_lane]) + drain_penalty_s
        queue_wait_s = max(0.0, start_s - now)

        lane_hold_s = t_exec_ttft_s if (is_disagg and not cfg.pipelined_kv) else max(t_prefill_s, t_transfer_s * 0.35)
        lane_free_s[best_p_lane] = start_s + lane_hold_s
        ttft_ms = (queue_wait_s + t_exec_ttft_s) * 1e3

        # --- KV Tiering Spill & NVMe Write Accounting ---
        spilled_to_nvme = (active_kv_gb + kv_gb_full) > hbm_kv_cap_gb
        tier_stall_ms = 0.0
        if spilled_to_nvme:
            admit_nvme = (not cfg.tiergate_kv) or (req.reuse_prob >= p_star_reuse)
            if admit_nvme:
                nvme_writes_gb += kv_gb_full
            if not cfg.lookahead_prefetch:
                tier_stall_ms = min(140.0, (kv_gb_full / hw.nvme_raid0_bw_gb_s) * 1e3 * 0.45)
            else:
                tier_stall_ms = min(2.5, (kv_gb_full / hw.cxl_bw_gb_s) * 1e3 * 0.08)

        # --- Decode Phase ---
        avg_dec_seq = int(req.prompt_len + 0.5 * req.output_len)
        stages, p_decode_gpu_w, _ = compute_decode_step_breakdown(
            hw=hw,
            model=model,
            tp_gpus=eff_tp_for_model,
            batch_size=batch_per_decode_lane,
            avg_seq_len=avg_dec_seq,
            weight_precision=cfg.weight_precision,
            kv_mode=cfg.kv_mode,
            freq_mhz=f_d_mhz,
            spec_tree_nodes=spec_nodes,
            fused_sampling=cfg.fused_sampling,
            tier_stall_ms=tier_stall_ms,
        )
        if total_replicas == 1:
            stages = {k: v * (virtual_lanes / max(1, n_d_lanes)) for k, v in stages.items()}

        tau = eagle3_expected_accepted_tokens(cfg.alpha_hat, spec_nodes)
        step_ms = sum(stages.values())
        base_tpot_ms = step_ms / tau

        if cfg.pd_mode == "colocated_fcfs":
            hol_stall_ms = min(4500.0, t_prefill_s * 1e3 * 0.65)
            itl_ms = base_tpot_ms + hol_stall_ms
            tpot_ms = base_tpot_ms + (hol_stall_ms / max(10.0, req.output_len * 0.15))
        elif cfg.pd_mode == "colocated_cp512":
            itl_ms = base_tpot_ms * 1.32
            tpot_ms = base_tpot_ms * 1.18
        else:
            decode_cap_tokens_s = n_d_lanes * (batch_per_decode_lane * tau) / max(1e-6, step_ms * 1e-3)
            demand_tokens_s = max(1.0, (active_dec_count + 1) * (1000.0 / max(1.0, req.tpot_slo_ms)))
            overload = max(1.0, demand_tokens_s / max(1.0, decode_cap_tokens_s * 1.6))
            tpot_ms = base_tpot_ms * overload
            itl_ms = tpot_ms * (1.06 if spec_nodes > 0 else 1.02)

        for k, v in stages.items():
            stage_accum_ms[k] += v / tau

        decode_dur_s = (tpot_ms * req.output_len) * 1e-3
        decode_active_until.append((start_s + t_exec_ttft_s + decode_dur_s, avg_dec_seq, kv_gb_full))

        # --- Rack Power & Energy Accounting ---
        if is_disagg:
            n_p_gpus = int(round(hw.num_gpus * (n_p_lanes / virtual_lanes)))
            n_d_gpus = hw.num_gpus - n_p_gpus
            inst_rack_power_w = n_p_gpus * p_prefill_gpu_w + n_d_gpus * p_decode_gpu_w
        else:
            inst_rack_power_w = hw.num_gpus * (0.45 * p_prefill_gpu_w + 0.55 * p_decode_gpu_w)

        if inst_rack_power_w > hw.rack_gpu_power_cap_w + 5.0:
            rack_cap_violations += 1
        peak_rack_power_w = max(peak_rack_power_w, inst_rack_power_w)
        rack_power_samples.append(inst_rack_power_w)
        shifted_power_samples.append(shifted_w)

        e_prefill_j = p_prefill_gpu_w * eff_tp_for_model * t_prefill_raw_s
        e_decode_j = (p_decode_gpu_w * eff_tp_for_model * decode_dur_s) / max(1, batch_per_decode_lane)
        total_energy_j += e_prefill_j + e_decode_j

        ttfts_ms.append(ttft_ms)
        tpots_ms.append(tpot_ms)
        itls_ms.append(itl_ms)
        total_out_tokens += req.output_len
        if ttft_ms <= req.ttft_slo_ms and tpot_ms <= req.tpot_slo_ms:
            slo_hits += 1
            goodput_out_tokens += req.output_len

    makespan_s = max(
        reqs[-1].arrival_s + 1.0,
        max(lane_free_s),
        max((x[0] for x in decode_active_until), default=1.0),
    )
    joint_slo_pct = 100.0 * slo_hits / max(1, len(reqs))
    total_tok_s = total_out_tokens / max(1e-6, makespan_s)
    goodput_tok_s = goodput_out_tokens / max(1e-6, makespan_s)
    avg_rack_power_w = sum(rack_power_samples) / max(1, len(rack_power_samples))
    energy_j_per_out_tok = total_energy_j / max(1, total_out_tokens)

    capex_usd = hw.rack_capex_usd_per_s * makespan_s
    elec_kwh = (avg_rack_power_w * makespan_s) / 3.6e6
    elec_usd = elec_kwh * hw.electricity_usd_per_kwh
    eff_tokens_for_cost = max(1.0, float(goodput_out_tokens)) if goodput_out_tokens > 0 else float(total_out_tokens)
    cost_usd_per_1m = ((capex_usd + elec_usd) / eff_tokens_for_cost) * 1e6

    dom_stage = max(stage_accum_ms.items(), key=lambda kv: kv[1])[0]

    return SimulationResult(
        config_name=cfg.name,
        hardware=hw.name,
        model=model.name,
        workload=workload,
        num_requests=len(reqs),
        ttft_p50_ms=round(percentile(ttfts_ms, 50), 2),
        ttft_p99_ms=round(percentile(ttfts_ms, 99), 2),
        tpot_p50_ms=round(percentile(tpots_ms, 50), 2),
        tpot_p99_ms=round(percentile(tpots_ms, 99), 2),
        itl_p99_ms=round(percentile(itls_ms, 99), 2),
        joint_slo_pct=round(joint_slo_pct, 2),
        goodput_tok_s=round(goodput_tok_s, 1),
        total_tok_s=round(total_tok_s, 1),
        energy_j_per_out_tok=round(energy_j_per_out_tok, 4),
        cost_usd_per_1m_out_tok=round(cost_usd_per_1m, 4),
        goodput_per_watt=round(goodput_tok_s / max(1.0, avg_rack_power_w), 4),
        peak_rack_power_w=round(peak_rack_power_w, 1),
        avg_rack_power_w=round(avg_rack_power_w, 1),
        rack_cap_violations=rack_cap_violations,
        nvme_writes_gb=round(nvme_writes_gb, 2),
        dominant_bottleneck=dom_stage,
        shifted_power_avg_w=round(sum(shifted_power_samples) / max(1, len(shifted_power_samples)), 1),
    )


def build_standard_stack_configs(model: ModelSpec, hw: RackHardwareSpec) -> List[StackConfig]:
    """Builds the canonical incremental stacking suite (S0..S5) + 5 destructive collisions (X1..X5)."""
    opt_w = "mxfp4" if (model.is_moe and "H100" in hw.name) else "fp8"
    opt_kv = "mla_nsa_fp8" if model.has_native_mla else "kivi3b_quest"

    return [
        # --- Incremental Stacking ---
        StackConfig(
            name="S0_BF16_GQA8_Coloc_Base",
            weight_precision="bf16" if not (model.is_moe and "H100" in hw.name) else "mxfp4",
            kv_mode="gqa_bf16",
            pd_mode="colocated_fcfs",
            interconnect="400g_ib",
            pipelined_kv=False,
            specdec_mode="off",
            fused_sampling=False,
            dvfs_mode="max_clock_uniform_cap",
            tiergate_kv=False,
            lookahead_prefetch=False,
        ),
        StackConfig(
            name="S1_Plus_KV_Opt_CP512",
            weight_precision=opt_w,
            kv_mode=opt_kv,
            pd_mode="colocated_cp512",
            interconnect="400g_ib",
            pipelined_kv=True,
            specdec_mode="off",
            fused_sampling=False,
            dvfs_mode="max_clock_uniform_cap",
            tiergate_kv=False,
            lookahead_prefetch=True,
        ),
        StackConfig(
            name="S2_Plus_Dynamic_PD",
            weight_precision=opt_w,
            kv_mode=opt_kv,
            pd_mode="dynamic_pd",
            interconnect="400g_ib",
            pipelined_kv=True,
            specdec_mode="off",
            fused_sampling=False,
            dvfs_mode="max_clock_uniform_cap",
            tiergate_kv=False,
            lookahead_prefetch=True,
        ),
        StackConfig(
            name="S3_Plus_EAGLE3",
            weight_precision=opt_w,
            kv_mode=opt_kv,
            pd_mode="dynamic_pd",
            interconnect="400g_ib",
            pipelined_kv=True,
            specdec_mode="adaptive_eagle3",
            fused_sampling=False,
            dvfs_mode="max_clock_uniform_cap",
            tiergate_kv=False,
            lookahead_prefetch=True,
        ),
        StackConfig(
            name="S4_Plus_Fused_Sampling",
            weight_precision=opt_w,
            kv_mode=opt_kv,
            pd_mode="dynamic_pd",
            interconnect="400g_ib",
            pipelined_kv=True,
            specdec_mode="adaptive_eagle3",
            fused_sampling=True,
            dvfs_mode="max_clock_uniform_cap",
            tiergate_kv=False,
            lookahead_prefetch=True,
        ),
        StackConfig(
            name="S5_OmniServe_Full_Stack",
            weight_precision=opt_w,
            kv_mode=opt_kv,
            pd_mode="omniserve",
            interconnect="400g_ib",
            pipelined_kv=True,
            specdec_mode="omniserve_gated",
            fused_sampling=True,
            dvfs_mode="omniserve_powershift",
            tiergate_kv=True,
            lookahead_prefetch=True,
        ),
        # --- Destructive Collisions (Adversarial Falsification) ---
        StackConfig(
            name="X1_Naive_All_On_Collision",
            weight_precision=opt_w,
            kv_mode=opt_kv,
            pd_mode="static_pd_4_4",
            interconnect="100g_eth",
            pipelined_kv=False,
            specdec_mode="fixed_n64",
            fused_sampling=True,
            dvfs_mode="static_power_cap",
            tiergate_kv=False,
            lookahead_prefetch=False,
            static_cap_w=350.0 if "H100" in hw.name else 500.0,
            forced_batch_floor=32,
        ),
        StackConfig(
            name="X2_SpecDec_DVFS_Inversion",
            weight_precision=opt_w,
            kv_mode=opt_kv,
            pd_mode="dynamic_pd",
            interconnect="400g_ib",
            pipelined_kv=True,
            specdec_mode="fixed_n64",
            fused_sampling=True,
            dvfs_mode="aggressive_underclock",
            tiergate_kv=True,
            lookahead_prefetch=True,
            alpha_hat=0.58,
            forced_batch_floor=32,
        ),
        StackConfig(
            name="X3_Static_PD_Diurnal",
            weight_precision=opt_w,
            kv_mode=opt_kv,
            pd_mode="static_pd_4_4",
            interconnect="400g_ib",
            pipelined_kv=True,
            specdec_mode="adaptive_eagle3",
            fused_sampling=True,
            dvfs_mode="max_clock_uniform_cap",
            tiergate_kv=True,
            lookahead_prefetch=True,
        ),
        StackConfig(
            name="X4_Blocking_100G_GQA_NoMLA",
            weight_precision=opt_w,
            kv_mode="gqa_bf16",
            pd_mode="dynamic_pd",
            interconnect="100g_eth",
            pipelined_kv=False,
            specdec_mode="adaptive_eagle3",
            fused_sampling=True,
            dvfs_mode="max_clock_uniform_cap",
            tiergate_kv=True,
            lookahead_prefetch=True,
        ),
        StackConfig(
            name="X5_Fixed_N64_HighBatch_B32",
            weight_precision=opt_w,
            kv_mode=opt_kv,
            pd_mode="dynamic_pd",
            interconnect="400g_ib",
            pipelined_kv=True,
            specdec_mode="fixed_n64",
            fused_sampling=True,
            dvfs_mode="max_clock_uniform_cap",
            tiergate_kv=True,
            lookahead_prefetch=True,
            forced_batch_floor=32,
        ),
    ]
