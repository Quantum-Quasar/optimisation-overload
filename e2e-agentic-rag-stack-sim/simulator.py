"""Deterministic End-to-End Multi-Turn Agentic Multimodal RAG Stack Simulator.

Composes all 7 verified Wave 1-12 component families:
  1. Retrieval: Hybrid-BMW + AR-RaBitQ / Certified Joint Seismic-RaBitQ-Hybrid
  2. VLM Pruning: ST-Submod-VLM + Rev-Delta-Paging (vs Full / VisionZip / Irreversible SIEVE)
  3. Prefix Routing & Compaction: Bounded-P2C + Tail-Only Compaction (vs Parrot-Strict / Full Compaction)
  4. Tool DAG & Speculation: CP-HEFT / CA-CP-Sched + Gated-PASTE + Calibrated Semantic Cache + Retry Budget
  5. Model Cascade: Split-CRC 3-Tier Cascade (8B -> 70B -> 400B) (vs Always-400B / Uncalibrated Cascade)
  6. Grammar Decoding: XGrammar Async Mask + Deterministic Fast-Forward (vs Naive JSON Scan)
  7. Cross-Layer Error-Budget Allocator: RiskBudget-AgentRAG (Convex KKT Lagrangian Optimizer)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import math
import random

from params import (
    RETRIEVAL_PARAMS,
    VLM_PARAMS,
    AGENTIC_CACHE_PARAMS,
    TOOL_DAG_PARAMS,
    CASCADE_PARAMS,
    GRAMMAR_PARAMS,
    WorkloadSpec,
    WORKLOADS,
)
from allocator import (
    default_stage_curves,
    solve_equal_split,
    solve_riskbudget_kkt,
    ca_cp_schedule_tool_dag,
)


@dataclass(frozen=True)
class StackConfig:
    name: str
    slug: str
    retrieval: str          # 'brute_force' | 'hybrid_bmw_seismic' | 'riskbudget_ret' | 'uncal_c0'
    vlm_pruning: str        # 'full' | 'st_submod_rev_delta' | 'visionzip_cls' | 'sieve_irrev'
    prefix_routing: str     # 'least_loaded' | 'bounded_p2c' | 'parrot_strict'
    compaction: str         # 'none' | 'tail_only' | 'full_prefix_k3'
    dag_scheduler: str      # 'sequential' | 'fifo' | 'cp_heft' | 'ca_cp'
    sem_cache: str          # 'none' | 'calibrated_092' | 'riskbudget_cache' | 'loose_078'
    paste_policy: str       # 'off' | 'gated' | 'blind'
    retry_policy: str       # 'budgeted_cb' | 'unbudgeted'
    cascade: str            # 'frontier_only' | 'split_crc_3t' | 'riskbudget_casc' | 'uncal_3t'
    grammar: str            # 'naive_scan' | 'xgrammar_async_ff'
    budget_mode: str = "none"   # 'none' | 'equal_split' | 'kkt_optimal'
    eps_total: float = 0.05


@dataclass(frozen=True)
class SimulationResult:
    workload_slug: str
    stack_slug: str
    stack_name: str
    p50_latency_ms: float
    p99_latency_ms: float
    mean_latency_ms: float
    cost_per_1k_tasks: float
    retrieval_ocr_recall: float
    final_task_accuracy: float
    silent_failure_rate: float
    slo_attainment: float
    total_eps_budget: float
    stage_eps: Dict[str, float]


def build_stack_configs() -> Dict[str, StackConfig]:
    """Canonical suite of baseline, conflict-free, novel KKT, and destructive collision stacks."""
    return {
        "unoptimized_baseline": StackConfig(
            name="Unoptimized ReAct + BF-10M + 400B-Only + Full-VLM + Naive-JSON",
            slug="unoptimized_baseline",
            retrieval="brute_force",
            vlm_pruning="full",
            prefix_routing="least_loaded",
            compaction="none",
            dag_scheduler="sequential",
            sem_cache="none",
            paste_policy="off",
            retry_policy="budgeted_cb",
            cascade="frontier_only",
            grammar="naive_scan",
            budget_mode="none",
            eps_total=0.05,
        ),
        "naive_equal_split": StackConfig(
            name="Conflict-Free Stack + Equal Error-Budget Split (eps_i = eps/M)",
            slug="naive_equal_split",
            retrieval="riskbudget_ret",
            vlm_pruning="st_submod_rev_delta",
            prefix_routing="bounded_p2c",
            compaction="tail_only",
            dag_scheduler="cp_heft",
            sem_cache="riskbudget_cache",
            paste_policy="gated",
            retry_policy="budgeted_cb",
            cascade="riskbudget_casc",
            grammar="xgrammar_async_ff",
            budget_mode="equal_split",
            eps_total=0.05,
        ),
        "composed_conflict_free": StackConfig(
            name="Conflict-Free Composed Agentic Stack (Static Per-Lab Defaults)",
            slug="composed_conflict_free",
            retrieval="hybrid_bmw_seismic",
            vlm_pruning="st_submod_rev_delta",
            prefix_routing="bounded_p2c",
            compaction="tail_only",
            dag_scheduler="cp_heft",
            sem_cache="calibrated_092",
            paste_policy="gated",
            retry_policy="budgeted_cb",
            cascade="split_crc_3t",
            grammar="xgrammar_async_ff",
            budget_mode="none",
            eps_total=0.05,
        ),
        "riskbudget_agentrag": StackConfig(
            name="RiskBudget-AgentRAG (KKT Error-Budget Allocator + CA-CP-Sched)",
            slug="riskbudget_agentrag",
            retrieval="riskbudget_ret",
            vlm_pruning="st_submod_rev_delta",
            prefix_routing="bounded_p2c",
            compaction="tail_only",
            dag_scheduler="ca_cp",
            sem_cache="riskbudget_cache",
            paste_policy="gated",
            retry_policy="budgeted_cb",
            cascade="riskbudget_casc",
            grammar="xgrammar_async_ff",
            budget_mode="kkt_optimal",
            eps_total=0.05,
        ),
        "collision_loose_cache_uncal_cascade": StackConfig(
            name="[COLLISION] Loose SemCache (0.78) + Uncalibrated 3T Cascade",
            slug="collision_loose_cache_uncal_cascade",
            retrieval="uncal_c0",
            vlm_pruning="st_submod_rev_delta",
            prefix_routing="bounded_p2c",
            compaction="tail_only",
            dag_scheduler="cp_heft",
            sem_cache="loose_078",
            paste_policy="gated",
            retry_policy="budgeted_cb",
            cascade="uncal_3t",
            grammar="xgrammar_async_ff",
        ),
        "collision_visionzip_ocr_destroy": StackConfig(
            name="[COLLISION] Naive VisionZip CLS Pruning (R=10%) Before RAG",
            slug="collision_visionzip_ocr_destroy",
            retrieval="hybrid_bmw_seismic",
            vlm_pruning="visionzip_cls",
            prefix_routing="bounded_p2c",
            compaction="tail_only",
            dag_scheduler="cp_heft",
            sem_cache="calibrated_092",
            paste_policy="gated",
            retry_policy="budgeted_cb",
            cascade="split_crc_3t",
            grammar="xgrammar_async_ff",
        ),
        "collision_full_compaction_parrot": StackConfig(
            name="[COLLISION] Full-Prefix Compaction (K=3 < R*) + Strict Parrot",
            slug="collision_full_compaction_parrot",
            retrieval="hybrid_bmw_seismic",
            vlm_pruning="st_submod_rev_delta",
            prefix_routing="parrot_strict",
            compaction="full_prefix_k3",
            dag_scheduler="fifo",
            sem_cache="calibrated_092",
            paste_policy="gated",
            retry_policy="budgeted_cb",
            cascade="split_crc_3t",
            grammar="xgrammar_async_ff",
        ),
        "collision_blind_paste_retry_storm": StackConfig(
            name="[COLLISION] Blind PASTE Under Tight Rate Limits + Unbudgeted Retries",
            slug="collision_blind_paste_retry_storm",
            retrieval="hybrid_bmw_seismic",
            vlm_pruning="st_submod_rev_delta",
            prefix_routing="bounded_p2c",
            compaction="tail_only",
            dag_scheduler="cp_heft",
            sem_cache="calibrated_092",
            paste_policy="blind",
            retry_policy="unbudgeted",
            cascade="split_crc_3t",
            grammar="xgrammar_async_ff",
        ),
    }


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _lognormal_jitter(rng: random.Random, sigma: float = 0.22) -> float:
    """Mean-1.0 lognormal multiplier."""
    return math.exp(rng.gauss(-0.5 * sigma * sigma, sigma))


def simulate_workload(
    workload: WorkloadSpec,
    config: StackConfig,
    seed: int = 20261218,
) -> SimulationResult:
    """Runs deterministic multi-turn DAG simulation for (workload, stack_config)."""
    rng = random.Random(seed)

    # 1. Resolve cross-stage error budget allocation if using RiskBudget-AgentRAG or Equal-Split
    curves = default_stage_curves(is_multimodal=workload.is_multimodal)
    stage_eps: Dict[str, float] = {}

    if config.budget_mode == "equal_split":
        alloc = solve_equal_split(curves, config.eps_total)
        stage_eps = alloc.allocations
    elif config.budget_mode == "kkt_optimal":
        alloc = solve_riskbudget_kkt(curves, config.eps_total)
        stage_eps = alloc.allocations
    else:
        stage_eps = {
            "retrieval": 0.0000 if config.retrieval in ("brute_force", "hybrid_bmw_seismic") else 0.0840,
            "vlm_prune": (
                0.0000 if (not workload.is_multimodal or config.vlm_pruning in ("full", "st_submod_rev_delta"))
                else (0.9850 if config.vlm_pruning == "visionzip_cls" else 0.5000)
            ),
            "sem_cache": (
                0.0000 if config.sem_cache == "none"
                else (TOOL_DAG_PARAMS["sem_cache_092_dag_err"] if config.sem_cache == "calibrated_092"
                      else TOOL_DAG_PARAMS["sem_cache_078_dag_err"])
            ),
            "cascade": (
                0.0000 if config.cascade == "frontier_only"
                else (CASCADE_PARAMS["crc_ood_recal_risk"] if config.cascade == "split_crc_3t"
                      else CASCADE_PARAMS["uncal_ood_risk"])
            ),
        }

    latencies_ms: List[float] = []
    total_cost_dollars = 0.0
    ret_ocr_hits = 0
    correct_tasks = 0
    silent_failures = 0
    slo_passes = 0

    # Precompute routing / queueing parameters
    if config.prefix_routing == "bounded_p2c":
        kv_hit_rate = AGENTIC_CACHE_PARAMS["bounded_p2c_kv_hit_rate"]
        queue_base_ms = 22.0 + 35.0 * (workload.arrival_rate_rps / 6.2)
    elif config.prefix_routing == "parrot_strict":
        kv_hit_rate = AGENTIC_CACHE_PARAMS["parrot_strict_kv_hit_rate"]
        skew_factor = max(1.0, workload.zipf_skew / 0.6) * max(1.0, workload.arrival_rate_rps / 2.5)
        imbalance = min(6.12, 1.42 * skew_factor)
        queue_base_ms = 65.0 * (imbalance ** 1.65)
    else:  # least_loaded
        kv_hit_rate = AGENTIC_CACHE_PARAMS["least_loaded_kv_hit_rate"]
        queue_base_ms = 34.0 + 55.0 * (workload.arrival_rate_rps / 6.2)

    for _ in range(workload.num_tasks):
        # Sample task difficulty tier (adjusted for workload OOD fraction)
        u_diff = rng.random()
        id_scale = 1.0 - workload.ood_fraction
        if u_diff < 0.526 * id_scale:
            tier = "easy"
        elif u_diff < 0.842 * id_scale:
            tier = "medium"
        elif u_diff < id_scale:
            tier = "hard"
        else:
            tier = "ood"

        task_lat_ms = 0.0
        task_cost = 0.0
        task_ret_ocr_ok = True
        task_cache_ok = True
        task_failed_timeout = False

        # --- Stage A: Multimodal VLM Visual Token Prefill (Turn 1 + Turn 2 BG) ---
        if workload.is_multimodal:
            jitter = _lognormal_jitter(rng, 0.16)
            if config.vlm_pruning == "full":
                task_lat_ms += VLM_PARAMS["full_prefill_ms"] * jitter
                task_cost += VLM_PARAMS["full_cost_per_1k_calls"] / 1000.0
                ocr_ok = True
                bg_ok = True
            elif config.vlm_pruning == "st_submod_rev_delta":
                eps_vlm = stage_eps.get("vlm_prune", 0.0)
                prefill_ms = VLM_PARAMS["full_prefill_ms"] * VLM_PARAMS["st_submod_flop_keep_ratio"]
                rehyd_ms = VLM_PARAMS["st_submod_rehydrate_ms"] if workload.has_turn2_bg_followup else 0.0
                task_lat_ms += (prefill_ms + rehyd_ms) * jitter
                task_cost += VLM_PARAMS["st_submod_cost_per_1k_calls"] / 1000.0
                ocr_ok = rng.random() >= (0.5 * eps_vlm)
                bg_ok = rng.random() >= (0.5 * eps_vlm)
            elif config.vlm_pruning == "visionzip_cls":
                prefill_ms = VLM_PARAMS["full_prefill_ms"] * VLM_PARAMS["visionzip_flop_keep_ratio"]
                task_lat_ms += prefill_ms * jitter
                task_cost += (VLM_PARAMS["st_submod_cost_per_1k_calls"] * 1.15) / 1000.0
                ocr_ok = rng.random() < VLM_PARAMS["visionzip_turn1_ocr_survival"]
                bg_ok = rng.random() < VLM_PARAMS["visionzip_turn2_bg_survival"]
            else:  # sieve_irrev
                prefill_ms = VLM_PARAMS["full_prefill_ms"] * 0.112
                task_lat_ms += prefill_ms * jitter
                task_cost += (VLM_PARAMS["st_submod_cost_per_1k_calls"] * 1.10) / 1000.0
                ocr_ok = rng.random() < VLM_PARAMS["sieve_irrev_turn1_ocr_survival"]
                bg_ok = rng.random() < VLM_PARAMS["sieve_irrev_turn2_bg_survival"]

            if not (ocr_ok and (bg_ok or not workload.has_turn2_bg_followup)):
                task_ret_ocr_ok = False

        # --- Stage B: Multi-Turn Agentic Tool DAG + Retrieval + LLM Cascade ---
        prefix_tokens = workload.avg_in_tokens_per_turn
        for turn in range(workload.turns):
            is_final_turn = (turn == workload.turns - 1)
            turn_jitter = _lognormal_jitter(rng, 0.18)

            # B1. Hybrid Retrieval Sidecar (10M corpus, 8 shards)
            if config.retrieval == "brute_force":
                ret_ms = RETRIEVAL_PARAMS["bf_10m_8shard_ms"] * turn_jitter
                ret_cost = RETRIEVAL_PARAMS["bf_cost_per_1k_queries"] / 1000.0
                ret_miss_p = 0.0
            elif config.retrieval == "hybrid_bmw_seismic":
                ret_ms = (RETRIEVAL_PARAMS["bf_10m_8shard_ms"] / RETRIEVAL_PARAMS["hybrid_bmw_corr_speedup"]) * turn_jitter
                ret_cost = RETRIEVAL_PARAMS["hybrid_bmw_cost_per_1k_queries"] / 1000.0
                ret_miss_p = 0.0
            elif config.retrieval == "riskbudget_ret":
                eps_ret_task = stage_eps.get("retrieval", 0.002)
                ret_miss_p = 1.0 - (1.0 - eps_ret_task) ** (1.0 / workload.turns)
                rerank_factor = 1.0 + 0.0035 / max(1e-4, eps_ret_task)
                ret_ms = (RETRIEVAL_PARAMS["bf_10m_8shard_ms"] / 48.0) * min(2.8, 0.7 + 0.3 * rerank_factor) * turn_jitter
                ret_cost = (RETRIEVAL_PARAMS["ar_rabitq_seismic_cost_per_1k_queries"] * min(4.0, rerank_factor)) / 1000.0
            else:  # uncal_c0
                ret_ms = (RETRIEVAL_PARAMS["bf_10m_8shard_ms"] / 42.0) * turn_jitter
                ret_cost = RETRIEVAL_PARAMS["ar_rabitq_seismic_cost_per_1k_queries"] / 1000.0
                ret_miss_p = (1.0 - RETRIEVAL_PARAMS["uncal_hybrid_c0_recall"]) / workload.turns

            if rng.random() < ret_miss_p:
                task_ret_ocr_ok = False
            task_cost += ret_cost

            # B2. Tool DAG + Semantic Cache + PASTE Speculation + Retry Stability
            base_tools = [
                ret_ms,
                95.0 * _lognormal_jitter(rng, 0.16),
                110.0 * _lognormal_jitter(rng, 0.16),
                135.0 * _lognormal_jitter(rng, 0.20),
                420.0 * _lognormal_jitter(rng, 0.24),  # critical straggler
            ]

            eff_tools = [base_tools[0]]
            for d_ms in base_tools[1:]:
                if config.sem_cache == "none":
                    eff_tools.append(d_ms)
                elif config.sem_cache == "calibrated_092":
                    if rng.random() < TOOL_DAG_PARAMS["sem_cache_092_hit_rate"]:
                        eff_tools.append(TOOL_DAG_PARAMS["cache_lookup_ms"])
                        if rng.random() < (TOOL_DAG_PARAMS["sem_cache_092_per_tool_fp"] / 4.0):
                            task_cache_ok = False
                    else:
                        eff_tools.append(d_ms)
                elif config.sem_cache == "riskbudget_cache":
                    eps_c = stage_eps.get("sem_cache", 0.01)
                    hit_p = min(0.90, 0.72 + 1.8 * math.sqrt(eps_c))
                    per_tool_fp = (1.0 - (1.0 - eps_c) ** (1.0 / (workload.turns * 4.0)))
                    if rng.random() < hit_p:
                        eff_tools.append(TOOL_DAG_PARAMS["cache_lookup_ms"])
                        if rng.random() < per_tool_fp:
                            task_cache_ok = False
                    else:
                        eff_tools.append(d_ms)
                else:  # loose_078
                    if rng.random() < TOOL_DAG_PARAMS["sem_cache_078_hit_rate"]:
                        eff_tools.append(TOOL_DAG_PARAMS["cache_lookup_ms"])
                        if rng.random() < (TOOL_DAG_PARAMS["sem_cache_078_per_tool_fp"] / 4.0):
                            task_cache_ok = False
                    else:
                        eff_tools.append(d_ms)

            dag_ms, _ = ca_cp_schedule_tool_dag(
                eff_tools,
                concurrency_cap=workload.concurrency_cap,
                policy=config.dag_scheduler,
            )

            # PASTE speculative overlap & rate-limit queue effects
            if config.paste_policy == "gated":
                if workload.api_rho < 0.75:
                    dag_ms *= (1.0 / AGENTIC_CACHE_PARAMS["paste_gated_mean_speedup"])
            elif config.paste_policy == "blind":
                if workload.api_rho >= 0.80:
                    blowup = _lognormal_jitter(rng, 0.45) * 6.5
                    dag_ms *= blowup
                    task_cost += 0.0025
                else:
                    dag_ms *= 0.92
                    task_cost += 0.0012

            # Retry policy under Bursty API brownouts (Workload C)
            if workload.api_rho >= 0.80:
                brownout = rng.random() < 0.14
                if brownout:
                    if config.retry_policy == "unbudgeted":
                        dag_ms += 4800.0 * _lognormal_jitter(rng, 0.40)
                        task_cost += 0.0040
                        if rng.random() < 0.45:
                            task_failed_timeout = True
                    else:
                        dag_ms += 240.0 * _lognormal_jitter(rng, 0.18)
                        if rng.random() < 0.020:
                            task_failed_timeout = True

            # B3. Prefix Routing + Compaction + KV Prefill Latency
            is_zipf_hot = (rng.random() < 0.35) if workload.zipf_skew >= 1.0 else False
            q_wait_ms = queue_base_ms * _lognormal_jitter(rng, 0.45 if config.prefix_routing == "parrot_strict" else 0.22)
            if config.prefix_routing == "parrot_strict" and is_zipf_hot:
                q_wait_ms *= 2.85

            compaction_penalty_ms = 0.0
            effective_kv_hit = kv_hit_rate
            if config.compaction == "full_prefix_k3" and turn > 0 and (turn % 3 == 0):
                compaction_penalty_ms = AGENTIC_CACHE_PARAMS["full_compaction_ttft_spike_ms"] * 0.65 * turn_jitter
                effective_kv_hit = 0.0
            elif config.compaction == "tail_only":
                prefix_tokens = int(prefix_tokens * 0.72) if turn > 0 else prefix_tokens

            # B4. Model Cascade Tier Selection (8B -> 70B -> 400B) & Decode Latency
            out_tokens = workload.final_turn_out_tokens if is_final_turn else workload.tool_turn_out_tokens
            if config.grammar == "xgrammar_async_ff":
                eff_out_tokens = out_tokens * (1.0 - workload.json_output_fraction * GRAMMAR_PARAMS["fast_forward_step_reduction"])
                grammar_ms_per_tok = 0.0
            else:
                eff_out_tokens = float(out_tokens)
                grammar_ms_per_tok = (GRAMMAR_PARAMS["naive_scan_us_per_tok"] / 1000.0) * workload.json_output_fraction

            if config.cascade == "frontier_only":
                tiers_run = ["frontier_400b"]
                final_tier = "frontier_400b"
            elif config.cascade == "uncal_3t":
                if tier == "easy":
                    tiers_run = ["small_8b"]
                elif tier == "medium":
                    tiers_run = ["small_8b", "mid_70b"] if rng.random() < 0.75 else ["small_8b"]
                elif tier == "hard":
                    tiers_run = ["small_8b", "mid_70b", "frontier_400b"] if rng.random() < 0.65 else ["small_8b", "mid_70b"]
                else:
                    tiers_run = ["small_8b", "mid_70b"] if rng.random() < 0.72 else ["small_8b", "mid_70b", "frontier_400b"]
                final_tier = tiers_run[-1]
            else:
                eps_casc = stage_eps.get("cascade", CASCADE_PARAMS["crc_alpha"])
                defer_pressure = max(0.0, min(1.0, 1.0 - 9.0 * eps_casc))
                # CA-CP-Sched uses hybrid pre-routing on hard/OOD queries to skip 3-tier p99 waterfall
                use_hybrid_preroute = (config.dag_scheduler == "ca_cp")
                if tier == "easy":
                    p_defer_70 = 0.04 + 0.28 * defer_pressure
                    tiers_run = ["small_8b", "mid_70b"] if rng.random() < p_defer_70 else ["small_8b"]
                elif tier == "medium":
                    p_defer_400 = 0.05 + 0.42 * defer_pressure
                    tiers_run = ["small_8b", "mid_70b", "frontier_400b"] if rng.random() < p_defer_400 else ["small_8b", "mid_70b"]
                elif tier == "hard":
                    p_defer_400 = min(0.98, 0.74 + 0.24 * defer_pressure)
                    if rng.random() < p_defer_400:
                        tiers_run = ["frontier_400b"] if use_hybrid_preroute else ["small_8b", "mid_70b", "frontier_400b"]
                    else:
                        tiers_run = ["small_8b", "mid_70b"]
                else:
                    p_defer_400 = min(0.98, 0.80 + 0.18 * defer_pressure)
                    if rng.random() < p_defer_400:
                        tiers_run = ["frontier_400b"] if use_hybrid_preroute else ["small_8b", "mid_70b", "frontier_400b"]
                    else:
                        tiers_run = ["small_8b", "mid_70b"]
                final_tier = tiers_run[-1]

            llm_turn_ms = 0.0
            llm_turn_cost = CASCADE_PARAMS["router_cost_per_1k"] / 1000.0 if config.cascade != "frontier_only" else 0.0
            if config.cascade != "frontier_only":
                llm_turn_ms += CASCADE_PARAMS["router_overhead_ms"]

            for idx_t, t_name in enumerate(tiers_run):
                tp = CASCADE_PARAMS[t_name]
                tok_mult = 1.0 if idx_t == len(tiers_run) - 1 else 0.35
                ttft_scale = (1.0 - 0.62 * effective_kv_hit) if idx_t == 0 else (1.0 - 0.40 * effective_kv_hit)
                ttft = tp["ttft_ms"] * ttft_scale * _lognormal_jitter(rng, 0.16)
                decode_ms = (eff_out_tokens * tok_mult) * (1000.0 / tp["tok_per_s"] + grammar_ms_per_tok)
                llm_turn_ms += ttft + decode_ms
                eff_in = prefix_tokens * (1.0 - 0.75 * effective_kv_hit)
                billable_tokens = eff_in + (eff_out_tokens * tok_mult)
                llm_turn_cost += (billable_tokens / 1e6) * tp["cost_per_1m"]

            task_lat_ms += q_wait_ms + compaction_penalty_ms + llm_turn_ms + dag_ms
            task_cost += llm_turn_cost
            prefix_tokens += int(eff_out_tokens + (160 if config.compaction == "tail_only" else 380))

        # --- Stage C: End-to-End Task Correctness & Silent-Failure Classification ---
        final_acc_base = CASCADE_PARAMS[final_tier][f"acc_{tier}"]

        if config.cascade == "riskbudget_casc":
            eps_c_alloc = stage_eps.get("cascade", 0.03)
            oracle_acc = CASCADE_PARAMS["frontier_400b"][f"acc_{tier}"]
            reasoning_ok = rng.random() < max(0.0, oracle_acc - eps_c_alloc)
        elif config.cascade == "uncal_3t" and tier == "ood":
            reasoning_ok = rng.random() < max(0.05, final_acc_base - CASCADE_PARAMS["uncal_ood_risk"])
        else:
            reasoning_ok = rng.random() < final_acc_base

        e2e_ok = (not task_failed_timeout) and task_ret_ocr_ok and task_cache_ok and reasoning_ok
        is_silent_fail = (not task_failed_timeout) and (not e2e_ok)

        latencies_ms.append(task_lat_ms)
        total_cost_dollars += task_cost
        if task_ret_ocr_ok:
            ret_ocr_hits += 1
        if e2e_ok:
            correct_tasks += 1
        if is_silent_fail:
            silent_failures += 1
        if (not task_failed_timeout) and (task_lat_ms <= workload.slo_p99_ms):
            slo_passes += 1

    latencies_ms.sort()
    n = workload.num_tasks
    sim_cost_1k = (total_cost_dollars / n) * 1000.0

    return SimulationResult(
        workload_slug=workload.slug,
        stack_slug=config.slug,
        stack_name=config.name,
        p50_latency_ms=_percentile(latencies_ms, 0.50),
        p99_latency_ms=_percentile(latencies_ms, 0.99),
        mean_latency_ms=sum(latencies_ms) / n,
        cost_per_1k_tasks=sim_cost_1k,
        retrieval_ocr_recall=ret_ocr_hits / n,
        final_task_accuracy=correct_tasks / n,
        silent_failure_rate=silent_failures / n,
        slo_attainment=slo_passes / n,
        total_eps_budget=sum(stage_eps.values()),
        stage_eps=stage_eps,
    )


def run_all_benchmarks(seed: int = 20261218) -> Dict[str, Dict[str, SimulationResult]]:
    """Runs all stack configurations across all 3 workloads."""
    stacks = build_stack_configs()
    results: Dict[str, Dict[str, SimulationResult]] = {}
    for w_slug, w_spec in WORKLOADS.items():
        results[w_slug] = {}
        for s_slug, s_cfg in stacks.items():
            results[w_slug][s_slug] = simulate_workload(w_spec, s_cfg, seed=seed)
    return results
