"""Grounded component parameters from verified Wave 1-12 labs in optimisation-overload.

Every constant below is traced directly to its verified `claim.json` / ledger in this repository:
  - hybrid-wand-bounds/claim.json
  - rabitq-seismic-retrieval/claim.json
  - agentic-cache-speculation/claim.json
  - tool-graph-parallel-sched/claim.json
  - multi-agent-routing-cascades/claim.json
  - vlm-token-pruning-lab/claim.json
  - fsm-cfg-constrained-overhead/claim.json
"""

from dataclasses import dataclass
from typing import Dict


# ---------------------------------------------------------------------------
# 1. Retrieval Parameters (hybrid-wand-bounds + rabitq-seismic-retrieval)
# ---------------------------------------------------------------------------
RETRIEVAL_PARAMS = {
    # Brute-force AVX-512 FP32 at N=10M across 8 shards (scaled from N=100K 25.0ms / N=10K 3.324ms)
    "bf_10m_8shard_ms": 415.5,
    "bf_recall": 1.0000,
    # Hybrid-BMW (min_env_int8 + Warm-Start W=ceil(k/B)): 40.2x-115.8x corr, 13.8x-70.7x ortho
    "hybrid_bmw_corr_speedup": 62.0,
    "hybrid_bmw_ortho_speedup": 29.0,
    "hybrid_bmw_exact_recall": 1.0000,
    # AR-RaBitQ (1.984 b/d) + Certified Joint Seismic-RaBitQ-Hybrid (c0=3.0)
    "ar_rabitq_seismic_speedup": 31.1,
    "ar_rabitq_seismic_c3_recall": 1.0000,
    "ar_rabitq_pure_recall": 0.9625,
    # Uncalibrated hybrid pruning (c0=0.0): -6.6pp to -9.0pp recall drop
    "uncal_hybrid_c0_recall": 0.9160,
    # Cost per 1K retrieval queries (compute + RAM amortized $)
    "bf_cost_per_1k_queries": 0.420,
    "hybrid_bmw_cost_per_1k_queries": 0.014,
    "ar_rabitq_seismic_cost_per_1k_queries": 0.011,
}


# ---------------------------------------------------------------------------
# 2. VLM Token Pruning Parameters (vlm-token-pruning-lab)
# ---------------------------------------------------------------------------
VLM_PARAMS = {
    # 32-frame / 32-page stream: 32 x 576 = 18,432 visual tokens
    "full_visual_tokens": 18432,
    "full_prefill_ms": 1480.0,
    "full_turn1_ocr_survival": 1.000,
    "full_turn2_bg_survival": 1.000,
    "full_cost_per_1k_calls": 2.950,
    # ST-Submod-VLM + Rev-Delta-Paging (R=5%): 95.3%-97.1% FLOPs cut (21.2x-34.4x), 2.64ms rehydration
    "st_submod_flop_keep_ratio": 0.042,      # 95.8% FLOP cut (~23.8x speedup)
    "st_submod_rehydrate_ms": 2.64,
    "st_submod_turn1_ocr_survival": 1.000,
    "st_submod_turn2_bg_survival": 1.000,
    "st_submod_dram_compression_x": 9.71,    # INT8 delta vs raw ViT (621.6x vs LLM KV)
    "st_submod_cost_per_1k_calls": 0.165,
    # Destructive VisionZip (CLS-only R=10%): 1.0%-2.0% OCR survival!
    "visionzip_flop_keep_ratio": 0.119,
    "visionzip_turn1_ocr_survival": 0.015,
    "visionzip_turn2_bg_survival": 0.020,
    # Destructive Irreversible SIEVE/FastV (R=10%): 0.0% Turn-2 BG survival
    "sieve_irrev_turn1_ocr_survival": 0.980,
    "sieve_irrev_turn2_bg_survival": 0.000,
}


# ---------------------------------------------------------------------------
# 3. Agentic KV Cache, Prefix Routing & Speculation (agentic-cache-speculation)
# ---------------------------------------------------------------------------
AGENTIC_CACHE_PARAMS = {
    # Compaction break-even R* (rho=0.5): 5.19 turns H100 BF16, 11.61 turns H200 FP8
    "compaction_r_star_h100_bf16": 5.19,
    "compaction_r_star_h200_fp8": 11.61,
    "full_compaction_ttft_spike_ms": 2131.0,
    "tail_only_invalidation_count": 0,
    "tail_only_ttft_speedup": 2.23,
    # Prefix routing under Zipfian bursty skew (8 replicas, 6.20 req/s)
    "bounded_p2c_kv_hit_rate": 0.704,
    "least_loaded_kv_hit_rate": 0.525,
    "parrot_strict_kv_hit_rate": 0.760,
    "bounded_p2c_imbalance": 1.05,
    "parrot_strict_imbalance": 4.20,          # range 1.42-6.12
    "bounded_p2c_vs_parrot_p99_speedup": 6.17,
    "bounded_p2c_vs_ll_p99_reduction": 0.338,
    # PASTE speculative tool execution
    "paste_breakeven_p_star": 0.3636,
    "paste_queue_stab_p_rho085": 0.8235,
    "paste_gated_mean_speedup": 1.4355,
    "paste_blind_tight_mean_slowdown": 14.7824,
    "paste_blind_tight_p99_slowdown": 16.1690,
}


# ---------------------------------------------------------------------------
# 4. Tool DAG Scheduling, Semantic Cache & Retry Bounds (tool-graph-parallel-sched)
# ---------------------------------------------------------------------------
TOOL_DAG_PARAMS = {
    # Asymmetric fan-out DAG under C=3
    "fanout_seq_ms": 1600.0,
    "fanout_fifo_ms": 1200.0,
    "fanout_cp_heft_ms": 1000.0,
    # Semantic cache
    "sem_cache_092_hit_rate": 0.8431,
    "sem_cache_092_per_tool_fp": 0.002516,    # 1 - (1 - 0.015)^(1/6) -> 1.50% 6-turn DAG error
    "sem_cache_092_dag_err": 0.0150,
    "sem_cache_078_hit_rate": 0.9170,
    "sem_cache_078_per_tool_fp": 0.2331,      # -> 78.0% 6-turn cascading DAG error
    "sem_cache_078_dag_err": 0.7800,
    "cache_lookup_ms": 3.5,
    # Retry stability & circuit breaker
    "retry_tipping_u_crit": 1.6912,
    "retry_storm_u_star": 4.50,
    "retry_budget_b": 0.15,
    "retry_budget_post_goodput": 0.732,
    "retry_budget_success_rate": 0.932,
    "retry_unbudgeted_post_goodput": 0.025,
}


# ---------------------------------------------------------------------------
# 5. Model Cascade Parameters (multi-agent-routing-cascades)
# ---------------------------------------------------------------------------
CASCADE_PARAMS = {
    # Per-1M token blended cost ($), TTFT (ms), decode throughput (tok/s), base accuracy
    "small_8b": {
        "cost_per_1m": 0.10,
        "ttft_ms": 45.0,
        "tok_per_s": 143.0,
        "acc_easy": 0.935,
        "acc_medium": 0.560,
        "acc_hard": 0.280,
        "acc_ood": 0.220,
    },
    "mid_70b": {
        "cost_per_1m": 0.80,
        "ttft_ms": 140.0,
        "tok_per_s": 67.0,
        "acc_easy": 0.975,
        "acc_medium": 0.865,
        "acc_hard": 0.540,
        "acc_ood": 0.450,
    },
    "frontier_400b": {
        "cost_per_1m": 10.00,
        "ttft_ms": 420.0,
        "tok_per_s": 33.0,
        "acc_easy": 0.985,
        "acc_medium": 0.955,
        "acc_hard": 0.8602,
        "acc_ood": 0.820,
    },
    "router_overhead_ms": 8.5,
    "router_cost_per_1k": 0.004,
    "crc_alpha": 0.05,
    "crc_ood_recal_risk": 0.0491,
    "uncal_ood_risk": 0.1732,
    "uncal_ood_ece": 0.7967,
}


# ---------------------------------------------------------------------------
# 6. Structured Output / Grammar Decoding (fsm-cfg-constrained-overhead)
# ---------------------------------------------------------------------------
GRAMMAR_PARAMS = {
    # 128K vocab nested JSON schema
    "naive_scan_us_per_tok": 3882.8,
    "xgrammar_us_per_tok": 41.68,
    "xgrammar_async_overhead_pct": 0.0,
    "naive_async_stall_pct": 55.95,
    "fast_forward_step_reduction": 0.524,    # midpoint of 46.3% flat & 58.5% nested JSON
}


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    slug: str
    num_tasks: int
    turns: int
    concurrency_cap: int
    is_multimodal: bool
    has_turn2_bg_followup: bool
    arrival_rate_rps: float
    zipf_skew: float
    api_rho: float
    ood_fraction: float
    slo_p99_ms: float
    avg_in_tokens_per_turn: int
    tool_turn_out_tokens: int
    final_turn_out_tokens: int
    json_output_fraction: float


WORKLOADS: Dict[str, WorkloadSpec] = {
    "enterprise_rag": WorkloadSpec(
        name="Enterprise Text+Code Multi-Turn RAG",
        slug="enterprise_rag",
        num_tasks=400,
        turns=6,
        concurrency_cap=3,
        is_multimodal=False,
        has_turn2_bg_followup=False,
        arrival_rate_rps=2.8,
        zipf_skew=0.6,
        api_rho=0.55,
        ood_fraction=0.05,
        slo_p99_ms=14500.0,
        avg_in_tokens_per_turn=1800,
        tool_turn_out_tokens=85,
        final_turn_out_tokens=240,
        json_output_fraction=0.85,
    ),
    "multimodal_vqa": WorkloadSpec(
        name="Multimodal Document/Video VQA Agent",
        slug="multimodal_vqa",
        num_tasks=400,
        turns=4,
        concurrency_cap=3,
        is_multimodal=True,
        has_turn2_bg_followup=True,
        arrival_rate_rps=2.2,
        zipf_skew=0.5,
        api_rho=0.50,
        ood_fraction=0.08,
        slo_p99_ms=11500.0,
        avg_in_tokens_per_turn=1400,
        tool_turn_out_tokens=80,
        final_turn_out_tokens=220,
        json_output_fraction=0.75,
    ),
    "bursty_research": WorkloadSpec(
        name="Bursty Multi-Tenant Research Agents",
        slug="bursty_research",
        num_tasks=400,
        turns=6,
        concurrency_cap=3,
        is_multimodal=False,
        has_turn2_bg_followup=False,
        arrival_rate_rps=6.20,
        zipf_skew=1.2,
        api_rho=0.85,
        ood_fraction=0.25,
        slo_p99_ms=18500.0,
        avg_in_tokens_per_turn=1600,
        tool_turn_out_tokens=90,
        final_turn_out_tokens=240,
        json_output_fraction=0.70,
    ),
}
