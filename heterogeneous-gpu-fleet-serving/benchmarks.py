"""End-to-end benchmark suite for `heterogeneous-gpu-fleet-serving/`.

Evaluates:
  1. Experiment 1 (Pipeline Parallelism): HeteroPP-DP vs. Uniform-PP (Dead End D1)
     across B200 + H100 + L40S and B200 + H100 + A100 chains.
  2. Experiment 2 (Fleet Economics & Specialization): HeteroPD-MILP-Flow vs.
     Homogeneous-Only B200 / H100 fleets on mixed production traffic (Short Chat +
     Reasoning 4K + 64K Long-Context RAG).
  3. Experiment 3 (Discrete-Event Simulation & Dead-End Falsification):
     - HeteroPD-MILP-Flow + KVFlow-Router (full novel stack)
     - Homogeneous H100-Only PD Baseline
     - Homogeneous B200-Only PD Baseline
     - Dead End D2: 64K Long-Context Prefill placed on L40S (vs. B200 control)
     - Dead End D3: Naive Round-Robin Routing across Heterogeneous Replicas
     - Dead End D4: Link-Oblivious Cross-Tier KV Transfer (blocking 100G Eth / PCIe)
"""

from __future__ import annotations

from typing import Dict, List

from algorithms import (
    FleetInventory,
    HeteroPDPlan,
    KVFlowRouter,
    LinkObliviousRouter,
    PipelinePartitionResult,
    RoundRobinRouter,
    hetero_pp_dp_partition,
    solve_hetero_pd_milp,
    uniform_pp_partition,
)
from hardware_tiers import ModelSpec, WorkloadClass
from simulator import SimulationSummary, run_hetero_pd_simulation


def mixed_production_workloads() -> List[WorkloadClass]:
    """Mixed enterprise workload: Short Chat + Long-Output Reasoning + 64K RAG.

    Representative of 2026 production serving where decode dominates token volume
    (reasoning & multi-turn agents) while 64K RAG enforces strict peak-FLOPS TTFT SLOs.
    """
    return [
        WorkloadClass(
            name="short_chat",
            prompt_len=1024,
            output_len=512,
            ttft_slo_ms=550.0,
            tpot_slo_ms=45.0,
            arrival_rps=6.0,
        ),
        WorkloadClass(
            name="reasoning_4k",
            prompt_len=4096,
            output_len=1536,
            ttft_slo_ms=1400.0,
            tpot_slo_ms=50.0,
            arrival_rps=4.0,
        ),
        WorkloadClass(
            name="long_rag_64k",
            prompt_len=65536,
            output_len=512,
            ttft_slo_ms=11000.0,
            tpot_slo_ms=55.0,
            arrival_rps=0.16,
        ),
    ]


def default_mixed_fleet() -> FleetInventory:
    """Realistic depreciated + frontier production fleet:
    4x B200 + 8x H100 + 32x A100 (depreciated) + 12x L40S (depreciated).
    """
    return FleetInventory(counts={"B200": 4, "H100": 8, "A100": 32, "L40S": 12})


def run_all_benchmarks(seed: int = 42, duration_s: float = 60.0) -> Dict[str, object]:
    """Execute all 3 benchmark suites and return structured metrics."""
    # --- Experiment 1: Non-Uniform vs Uniform Pipeline Parallelism ---
    pp_chain_l40s = ("B200", "H100", "L40S")
    unif_l40s = uniform_pp_partition(pp_chain_l40s, batch_size=16, avg_context_len=4096)
    opt_l40s = hetero_pp_dp_partition(pp_chain_l40s, batch_size=16, avg_context_len=4096)

    pp_chain_a100 = ("B200", "H100", "A100")
    unif_a100 = uniform_pp_partition(pp_chain_a100, batch_size=16, avg_context_len=4096)
    opt_a100 = hetero_pp_dp_partition(pp_chain_a100, batch_size=16, avg_context_len=4096)

    # --- Experiment 2: MILP Fleet Cost-per-Token Optimization ---
    workloads = mixed_production_workloads()
    mixed_fleet = default_mixed_fleet()

    plan_hetero = solve_hetero_pd_milp(
        mixed_fleet, workloads, pipelined_kv=True, plan_name="HeteroPD-MILP-Flow"
    )
    hom_h100_fleet = FleetInventory(counts={"H100": 48})
    plan_hom_h100 = solve_hetero_pd_milp(
        hom_h100_fleet, workloads, pipelined_kv=True, plan_name="Homogeneous-H100-Only"
    )
    hom_b200_fleet = FleetInventory(counts={"B200": 24})
    plan_hom_b200 = solve_hetero_pd_milp(
        hom_b200_fleet, workloads, pipelined_kv=True, plan_name="Homogeneous-B200-Only"
    )

    # --- Experiment 3: Discrete-Event Simulation + Dead-End Falsification ---
    sim_hetero = run_hetero_pd_simulation(
        label="HeteroPD-MILP-Flow + KVFlow-Router",
        prefill_counts=plan_hetero.prefill_replicas,
        decode_counts=plan_hetero.decode_replicas,
        router=KVFlowRouter(pipelined_kv=True),
        workloads=workloads,
        pipelined_kv=True,
        duration_s=duration_s,
        seed=seed,
    )

    sim_hom_h100 = run_hetero_pd_simulation(
        label="Homogeneous H100-Only PD",
        prefill_counts=plan_hom_h100.prefill_replicas,
        decode_counts=plan_hom_h100.decode_replicas,
        router=KVFlowRouter(pipelined_kv=True),
        workloads=workloads,
        pipelined_kv=True,
        duration_s=duration_s,
        seed=seed,
    )

    sim_hom_b200 = run_hetero_pd_simulation(
        label="Homogeneous B200-Only PD",
        prefill_counts=plan_hom_b200.prefill_replicas,
        decode_counts=plan_hom_b200.decode_replicas,
        router=KVFlowRouter(pipelined_kv=True),
        workloads=workloads,
        pipelined_kv=True,
        duration_s=duration_s,
        seed=seed,
    )

    # 3d. Dead End D2: Placing 64K Long-Context Prefill on low-FLOPS L40S
    d2_workloads = [
        WorkloadClass(
            name="long_rag_64k",
            prompt_len=65536,
            output_len=512,
            ttft_slo_ms=11000.0,
            tpot_slo_ms=55.0,
            arrival_rps=0.16,
        )
    ]
    sim_d2_l40s_64k = run_hetero_pd_simulation(
        label="D2: 64K Prefill on L40S -> A100 Decode",
        prefill_counts={"L40S": 6},
        decode_counts={"A100": 2},
        router=KVFlowRouter(pipelined_kv=True),
        workloads=d2_workloads,
        pipelined_kv=True,
        duration_s=duration_s,
        seed=seed,
    )
    sim_d2_b200_64k = run_hetero_pd_simulation(
        label="Control: 64K Prefill on B200 -> A100 Decode",
        prefill_counts={"B200": 3},
        decode_counts={"A100": 2},
        router=KVFlowRouter(pipelined_kv=True),
        workloads=d2_workloads,
        pipelined_kv=True,
        duration_s=duration_s,
        seed=seed,
    )

    # 3e. Dead End D3: Naive Round-Robin Routing across Heterogeneous Replicas
    rr_p_pool = {"B200": 2, "H100": 2, "L40S": 3}
    rr_d_pool = {"H100": 1, "A100": 4, "L40S": 2}
    sim_d3_rr = run_hetero_pd_simulation(
        label="D3: Naive Round-Robin (Hetero Pool)",
        prefill_counts=rr_p_pool,
        decode_counts=rr_d_pool,
        router=RoundRobinRouter(),
        workloads=workloads,
        pipelined_kv=True,
        duration_s=duration_s,
        seed=seed,
    )
    sim_d3_kvflow = run_hetero_pd_simulation(
        label="Control: KVFlow-Router (Same Hetero Pool)",
        prefill_counts=rr_p_pool,
        decode_counts=rr_d_pool,
        router=KVFlowRouter(pipelined_kv=True),
        workloads=workloads,
        pipelined_kv=True,
        duration_s=duration_s,
        seed=seed,
    )

    # 3f. Dead End D4: Link-Oblivious Cross-Tier KV Transfer (Blocking 100G Eth / BF16 KV)
    # 16K prompts in BF16 KV = 5.24 GB/req:
    # - Blocking 100G Eth (11.5 GB/s): ~460 ms raw transfer -> serializes under 2.5 rps!
    # - Pipelined 400G IB (45 GB/s) via KVFlow-Router: ~18 ms tail!
    bf16_kv_model = ModelSpec(name="Llama-3.1-70B-BF16KV", kv_bytes=2.0)
    d4_workloads = [
        WorkloadClass(
            name="rag_16k_bf16kv",
            prompt_len=16384,
            output_len=256,
            ttft_slo_ms=1450.0,
            tpot_slo_ms=48.0,
            arrival_rps=2.4,
        )
    ]
    d4_p_pool = {"B200": 4}
    d4_d_pool = {"H100": 2, "L40S": 2}
    sim_d4_oblivious = run_hetero_pd_simulation(
        label="D4: Link-Oblivious Blocking 100G Eth KV",
        prefill_counts=d4_p_pool,
        decode_counts=d4_d_pool,
        router=LinkObliviousRouter(),
        workloads=d4_workloads,
        model=bf16_kv_model,
        pipelined_kv=False,
        duration_s=duration_s,
        seed=seed,
    )
    sim_d4_kvflow = run_hetero_pd_simulation(
        label="Control: KVFlow-Router Pipelined KV",
        prefill_counts=d4_p_pool,
        decode_counts=d4_d_pool,
        router=KVFlowRouter(pipelined_kv=True),
        workloads=d4_workloads,
        model=bf16_kv_model,
        pipelined_kv=True,
        duration_s=duration_s,
        seed=seed,
    )

    return {
        "pp_l40s_uniform": unif_l40s,
        "pp_l40s_heteropp": opt_l40s,
        "pp_a100_uniform": unif_a100,
        "pp_a100_heteropp": opt_a100,
        "plan_hetero": plan_hetero,
        "plan_hom_h100": plan_hom_h100,
        "plan_hom_b200": plan_hom_b200,
        "sim_hetero": sim_hetero,
        "sim_hom_h100": sim_hom_h100,
        "sim_hom_b200": sim_hom_b200,
        "sim_d2_l40s_64k": sim_d2_l40s_64k,
        "sim_d2_b200_64k": sim_d2_b200_64k,
        "sim_d3_rr": sim_d3_rr,
        "sim_d3_kvflow": sim_d3_kvflow,
        "sim_d4_oblivious": sim_d4_oblivious,
        "sim_d4_kvflow": sim_d4_kvflow,
    }


def _print_pp(name: str, unif: PipelinePartitionResult, opt: PipelinePartitionResult) -> None:
    speedup = opt.pipeline_throughput_tok_s / unif.pipeline_throughput_tok_s
    print(f"[{name}]")
    print(f"  Uniform-PP : layers={unif.layers_per_stage} bottleneck={unif.bottleneck_ms:.3f}ms "
          f"tput={unif.pipeline_throughput_tok_s:.1f} tok/s fast_idle={unif.fast_gpu_idle_frac*100:.1f}%")
    print(f"  HeteroPP-DP: layers={opt.layers_per_stage} bottleneck={opt.bottleneck_ms:.3f}ms "
          f"tput={opt.pipeline_throughput_tok_s:.1f} tok/s fast_idle={opt.fast_gpu_idle_frac*100:.1f}% "
          f"-> {speedup:.2f}x speedup")


def _print_plan(p: HeteroPDPlan) -> None:
    print(f"  {p.name:24s} | P={p.prefill_replicas} D={p.decode_replicas} | "
          f"cost=${p.active_cost_per_hr:5.2f}/hr | gp={p.total_goodput_tok_s:7.1f} tok/s | "
          f"${p.cost_per_1m_tokens:.3f}/1M | {p.goodput_per_dollar_s:.1f} tok/s/$")


def _print_sim(s: SimulationSummary) -> None:
    print(f"  {s.label:42s} | SLO={s.slo_attainment_pct:5.1f}% | "
          f"TTFT p99={s.ttft_p99_ms:8.1f}ms | TPOT p99={s.tpot_p99_ms:6.1f}ms | "
          f"GP={s.goodput_tok_s:6.1f} tok/s | ${s.cost_per_1m_goodput_tokens:6.3f}/1M | "
          f"{s.goodput_per_dollar_s:5.1f} tok/s/$")


if __name__ == "__main__":
    res = run_all_benchmarks()
    print("=== Experiment 1: HeteroPP-DP vs Uniform-PP (D1) ===")
    _print_pp("B200+H100+L40S", res["pp_l40s_uniform"], res["pp_l40s_heteropp"])
    _print_pp("B200+H100+A100", res["pp_a100_uniform"], res["pp_a100_heteropp"])

    print("\n=== Experiment 2: HeteroPD-MILP-Flow vs Homogeneous-Only ===")
    _print_plan(res["plan_hetero"])
    _print_plan(res["plan_hom_h100"])
    _print_plan(res["plan_hom_b200"])

    print("\n=== Experiment 3: Discrete-Event Simulation & Dead Ends (D2-D4) ===")
    for k in (
        "sim_hetero",
        "sim_hom_h100",
        "sim_hom_b200",
        "sim_d2_l40s_64k",
        "sim_d2_b200_64k",
        "sim_d3_rr",
        "sim_d3_kvflow",
        "sim_d4_oblivious",
        "sim_d4_kvflow",
    ):
        _print_sim(res[k])
