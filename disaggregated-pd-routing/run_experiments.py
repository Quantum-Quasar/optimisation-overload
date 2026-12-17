"""Comprehensive Experiment Runner for Disaggregated PD Routing vs. Chunked Prefill.

Runs deterministic benchmarks across:
  1. Three core traffic regimes on 16x H100-SXM (Llama-3.1-70B FP8, 8x TP=2 replicas):
       - Chat (short prompt / medium output, high-load SLO stress)
       - Long-Context RAG / Summarization (8K-64K prompt / short output, corpus prefix sharing)
       - Reasoning / Codegen (short prompt / long output, decode-heavy)
  2. 8x B200-SXM (TP=1, 8 replicas) Long-Context RAG comparison.
  3. Diurnal Workload Shift (RAG -> Chat -> Reasoning): exposes Static PD GPU stranding
     vs. Dynamic Elastic PD, Mooncake Pool, and Chunked Prefill.
  4. Stress Tests & Dead Ends:
       - Chunked-prefill chunk-size sweep C in {64, 128, 256, 512, 1024, 2048}
         (Tensor-Core starvation at C <= 128 vs. ITL inflation at C = 2048)
       - Blocking KV transfer over 100G Ethernet on Long-Context GQA vs. MLA & pipelining
       - Mooncake transfer-vs-recompute inversion (ungated vs. gated over 100G Eth vs 400G IB)
"""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Dict

from cluster_sim import (
    SimConfig,
    SimResult,
    WorkloadSpec,
    generate_diurnal_requests,
    run_simulation,
)

# ---------------------------------------------------------------------------
# Calibrated High-Load Serving Workloads (16x H100, 8x TP=2 Llama-3.1-70B FP8)
# ---------------------------------------------------------------------------

WORKLOADS: Dict[str, WorkloadSpec] = {
    "chat": WorkloadSpec(
        name="Chat (Short Prompt / Med Output)",
        arrival_rate_rps=62.0,
        duration_s=20.0,
        prompt_choices=(512, 768, 1024, 1536),
        output_range=(192, 384),
        prefix_fraction=0.35,
        prefix_pool_size=64,
        ttft_slo_s=0.35,
        tpot_slo_ms=25.0,
    ),
    "long_rag": WorkloadSpec(
        name="Long-Context RAG (8K-64K / Short Out)",
        arrival_rate_rps=2.8,
        duration_s=40.0,
        prompt_choices=(8192, 16384, 32768, 65536),
        output_range=(64, 192),
        prefix_fraction=0.65,
        prefix_pool_size=48,    # Exceeds local GPU LRU (12), fits in Mooncake global DRAM pool (256)
        ttft_slo_s=4.5,
        tpot_slo_ms=35.0,
    ),
    "reasoning": WorkloadSpec(
        name="Reasoning / Codegen (Short / Long Out)",
        arrival_rate_rps=11.0,
        duration_s=35.0,
        prompt_choices=(512, 1024, 1536, 2048),
        output_range=(1024, 2560),
        prefix_fraction=0.30,
        prefix_pool_size=64,
        ttft_slo_s=0.75,
        tpot_slo_ms=30.0,
    ),
}


def run_regime_comparison(wl_key: str, gpu_key: str = "H100", num_gpus: int = 16, tp: int = 2) -> Dict[str, SimResult]:
    wl = WORKLOADS[wl_key]
    configs = {
        "naive_fcfs": SimConfig(gpu_key=gpu_key, num_gpus=num_gpus, tp=tp, policy="naive_fcfs"),
        "cp_256": SimConfig(gpu_key=gpu_key, num_gpus=num_gpus, tp=tp, policy="chunked_prefill", chunk_size=256),
        "cp_512": SimConfig(gpu_key=gpu_key, num_gpus=num_gpus, tp=tp, policy="chunked_prefill", chunk_size=512),
        "cp_2048": SimConfig(gpu_key=gpu_key, num_gpus=num_gpus, tp=tp, policy="chunked_prefill", chunk_size=2048),
        "static_pd_4_4": SimConfig(
            gpu_key=gpu_key, num_gpus=num_gpus, tp=tp, policy="static_pd",
            num_prefill_replicas=4, interconnect_key="ib_400g", pipelined_kv=True,
        ),
        "dynamic_pd": SimConfig(
            gpu_key=gpu_key, num_gpus=num_gpus, tp=tp, policy="dynamic_pd",
            num_prefill_replicas=4, interconnect_key="ib_400g", pipelined_kv=True,
        ),
        "mooncake_pool": SimConfig(
            gpu_key=gpu_key, num_gpus=num_gpus, tp=tp, policy="mooncake_pool",
            num_prefill_replicas=4, interconnect_key="ib_400g", pipelined_kv=True,
        ),
    }
    return {k: run_simulation(cfg, wl) for k, cfg in configs.items()}


def run_chunk_size_sweep() -> Dict[int, SimResult]:
    """Stress test: tiny chunks C <= 128 starve Tensor Cores (below B_ridge=224.6);
    huge chunks C = 2048 inflate ITL/TPOT."""
    wl = WorkloadSpec(
        name="Mixed Prefill-Decode Chunk Sweep",
        arrival_rate_rps=4.0,
        duration_s=30.0,
        prompt_choices=(4096, 8192, 16384),
        output_range=(128, 384),
        prefix_fraction=0.0,
        prefix_pool_size=100,
        ttft_slo_s=2.0,
        tpot_slo_ms=30.0,
    )
    out: Dict[int, SimResult] = {}
    for c in [64, 128, 256, 512, 1024, 2048]:
        cfg = SimConfig(policy="chunked_prefill", chunk_size=c)
        out[c] = run_simulation(cfg, wl)
    return out


def run_interconnect_blocking_stress() -> Dict[str, SimResult]:
    """Stress test: Blocking vs. pipelined KV transfer over 100G Eth / 400G IB / 900G NVLink
    for GQA vs. MLA on long-context uncached prompts."""
    wl = WorkloadSpec(
        name="Long-Ctx Tight-TTFT Stress (16K-64K)",
        arrival_rate_rps=1.6,
        duration_s=35.0,
        prompt_choices=(16384, 32768, 65536),
        output_range=(64, 160),
        prefix_fraction=0.0,
        prefix_pool_size=100,
        ttft_slo_s=6.5,
        tpot_slo_ms=40.0,
    )
    results: Dict[str, SimResult] = {}
    for ic_key in ["eth_100g", "ib_400g", "nvlink_900g"]:
        for pipe in [False, True]:
            label = f"h100_gqa_{ic_key}_{'pipe' if pipe else 'block'}"
            cfg = SimConfig(
                gpu_key="H100", model_key="llama3_70b_gqa_fp8", num_gpus=16, tp=2,
                interconnect_key=ic_key, policy="static_pd",
                num_prefill_replicas=6, pipelined_kv=pipe,
            )
            results[label] = run_simulation(cfg, wl)

    for m_key in ["llama3_70b_gqa_bf16", "deepseek_v3_mla_bf16"]:
        for pipe in [False, True]:
            label = f"b200_{m_key}_eth100g_{'pipe' if pipe else 'block'}"
            cfg = SimConfig(
                gpu_key="B200", model_key=m_key, num_gpus=16, tp=4,
                interconnect_key="eth_100g", policy="static_pd",
                num_prefill_replicas=3, pipelined_kv=pipe,
            )
            results[label] = run_simulation(cfg, wl)
    return results


def run_diurnal_shift_experiment() -> Dict[str, SimResult]:
    """Diurnal workload shift: Phase 1 (Long-Ctx RAG) -> Phase 2 (Chat) -> Phase 3 (Reasoning)."""
    phases = [
        (WORKLOADS["long_rag"], 25.0),
        (WORKLOADS["chat"], 20.0),
        (WORKLOADS["reasoning"], 25.0),
    ]
    reqs, total_dur = generate_diurnal_requests(phases, seed=101)
    dummy_wl = WorkloadSpec(
        name="Diurnal Shift (RAG -> Chat -> Reasoning)",
        arrival_rate_rps=15.0,
        duration_s=total_dur,
        prompt_choices=(512,),
        output_range=(128, 256),
        prefix_fraction=0.3,
        prefix_pool_size=64,
        ttft_slo_s=0.75,
        tpot_slo_ms=30.0,
    )
    configs = {
        "cp_512": SimConfig(policy="chunked_prefill", chunk_size=512),
        "static_pd_6_2_rag_tuned": SimConfig(policy="static_pd", num_prefill_replicas=6, interconnect_key="ib_400g"),
        "static_pd_4_4_balanced": SimConfig(policy="static_pd", num_prefill_replicas=4, interconnect_key="ib_400g"),
        "static_pd_2_6_dec_tuned": SimConfig(policy="static_pd", num_prefill_replicas=2, interconnect_key="ib_400g"),
        "dynamic_pd": SimConfig(policy="dynamic_pd", num_prefill_replicas=4, interconnect_key="ib_400g", rebalance_interval_s=2.0),
        "mooncake_pool": SimConfig(policy="mooncake_pool", num_prefill_replicas=4, interconnect_key="ib_400g", rebalance_interval_s=2.0),
    }
    return {
        k: run_simulation(cfg, dummy_wl, custom_requests=reqs, custom_duration_s=total_dur)
        for k, cfg in configs.items()
    }


def run_mooncake_gating_ablation() -> Dict[str, SimResult]:
    """Tests transfer-vs-recompute inversion on 16x B200 (TP=4, 2P:2D, GQA BF16, 4K prompts):
    On 100G Eth, t_wire(4K)=0.122s > t_recompute(4K)=0.112s -> ungated Mooncake degrades TTFT,
    while gated Mooncake falls back to local recompute (+15% goodput); on 400G IB, remote fetch wins 5.1x."""
    wl = WorkloadSpec(
        name="Mooncake Gating Stress (B200 TP=4 GQA BF16, 4K Prefix)",
        arrival_rate_rps=7.0,
        duration_s=25.0,
        prompt_choices=(4096,),
        output_range=(64, 128),
        prefix_fraction=0.85,
        prefix_pool_size=64,
        ttft_slo_s=0.50,
        tpot_slo_ms=30.0,
    )
    out: Dict[str, SimResult] = {}
    for ic_key in ["eth_100g", "ib_400g"]:
        for gate in [False, True]:
            label = f"mooncake_{ic_key}_{'gated' if gate else 'ungated'}"
            cfg = SimConfig(
                gpu_key="B200", model_key="llama3_70b_gqa_bf16", num_gpus=16, tp=4,
                interconnect_key=ic_key, policy="mooncake_pool",
                num_prefill_replicas=2, pipelined_kv=True,
                local_prefix_cap=2, global_pool_cap=256,
                mooncake_gate=gate,
            )
            out[label] = run_simulation(cfg, wl)
    return out


def print_result_table(title: str, results: Dict[str, SimResult]) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Policy':<38} {'Goodput':>8} {'SLO%':>6} {'p50TTFT':>8} {'p95TTFT':>8} "
        f"{'p50TPOT':>8} {'p95TPOT':>8} {'p95MaxITL':>9} {'Hit%':>5} {'Sw':>3} {'P:D':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, r in results.items():
        pd_str = f"{r.final_np_nd[0]}:{r.final_np_nd[1]}"
        print(
            f"{name:<38} {r.goodput_rps:>7.2f}/s {r.slo_attainment_pct:>5.1f}% "
            f"{r.p50_ttft_s:>7.3f}s {r.p95_ttft_s:>7.3f}s "
            f"{r.p50_tpot_ms:>6.1f}ms {r.p95_tpot_ms:>6.1f}ms "
            f"{r.p95_max_itl_ms:>7.1f}ms {r.prefix_hit_rate_pct:>4.1f}% {r.role_switches:>3} {pd_str:>5}"
        )


def run_all(print_tables: bool = True) -> Dict[str, object]:
    t0 = time.perf_counter()
    chat_res = run_regime_comparison("chat")
    rag_res = run_regime_comparison("long_rag")
    reason_res = run_regime_comparison("reasoning")
    b200_rag = run_regime_comparison("long_rag", gpu_key="B200", num_gpus=8, tp=1)
    diurnal_res = run_diurnal_shift_experiment()
    chunk_res = run_chunk_size_sweep()
    ic_res = run_interconnect_blocking_stress()
    mc_gate_res = run_mooncake_gating_ablation()
    elapsed = time.perf_counter() - t0

    if print_tables:
        print_result_table("Regime 1: Chat (16x H100, 8x TP=2, 70B FP8)", chat_res)
        print_result_table("Regime 2: Long-Context RAG (16x H100, 8x TP=2, 70B FP8)", rag_res)
        print_result_table("Regime 3: Reasoning / Codegen (16x H100, 8x TP=2, 70B FP8)", reason_res)
        print_result_table("Regime 2 on 8x B200 (8x TP=1, 70B FP8)", b200_rag)
        print_result_table("Diurnal Shift (RAG -> Chat -> Reasoning, 16x H100)", diurnal_res)
        print_result_table("Stress Test A: Chunk Size Sweep (Mixed 4K-16K, 16x H100)", {f"C={k}": v for k, v in chunk_res.items()})
        print_result_table("Stress Test B: Interconnect & Blocking KV Transfer (Long-Ctx)", ic_res)
        print_result_table("Stress Test C: Mooncake Transfer-vs-Recompute Gating (B200 TP=4 BF16)", mc_gate_res)
        print(f"\nCompleted full experiment suite in {elapsed:.2f}s")

    return {
        "chat": {k: asdict(v) for k, v in chat_res.items()},
        "long_rag": {k: asdict(v) for k, v in rag_res.items()},
        "reasoning": {k: asdict(v) for k, v in reason_res.items()},
        "b200_long_rag": {k: asdict(v) for k, v in b200_rag.items()},
        "diurnal": {k: asdict(v) for k, v in diurnal_res.items()},
        "chunk_sweep": {str(k): asdict(v) for k, v in chunk_res.items()},
        "interconnect_stress": {k: asdict(v) for k, v in ic_res.items()},
        "mooncake_gating": {k: asdict(v) for k, v in mc_gate_res.items()},
        "elapsed_s": round(elapsed, 3),
    }


if __name__ == "__main__":
    run_all(print_tables=True)
