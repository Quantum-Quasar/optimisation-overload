"""
Deterministic benchmark suite for `heterogeneous-gpu-pipeline-sched`.

Evaluates four methods across realistic mixed-generation (B200 + H100 + A100)
cluster regimes and falsification stress tests:
  1. Primary 8-stage mixed cluster (2xB200 + 3xH100 + 3xA100_80GB) on Llama-70B (L=80, TP=4, seq=4096).
  2. Long-context tight-HBM 6-stage cluster (2xB200 + 2xH100 + 2xA100_40GB) on Llama-32B (L=64, TP=2, seq=8192),
     demonstrating memory-unaware greedy OOM (`149.8%` HBM) while HetPipe-DP stays 100% feasible.
  3. High-activation early-stage placement on smallest-HBM tier (`A100_40GB` at stage 0 under uniform
     and fixed-layer schedules -> `281.7%` HBM OOM) vs HetPipe-DP joint tier-order + activation budgeting.
  4. Inter-generation IB bottleneck alignment (contiguous vs interleaved tier placement).
  5. Exact DP vs Brute-Force Exhaustive Parity suite across 8 heterogeneous instances (0.00e+00 gap).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from hardware import (
    InterconnectConfig,
    ModelConfig,
    WORKLOADS,
    make_cluster,
)
from scheduler import (
    bruteforce_optimal_partition,
    greedy_throughput_partition,
    hetpipe_dp_adaptive,
    hetpipe_dp_partition,
    homogeneous_fallback,
    order_tiers_ascending_hbm,
    order_tiers_descending_hbm,
    uniform_partition,
)
from simulator import PipelineEvalResult


@dataclass(frozen=True)
class ParityCaseResult:
    case_name: str
    dp_obj_ms: float
    bf_obj_ms: float
    abs_diff_ms: float
    layers_dp: Tuple[int, ...]
    layers_bf: Tuple[int, ...]
    exact_match: bool


def run_primary_mixed_cluster_benchmark() -> Dict[str, PipelineEvalResult]:
    """
    8-stage mixed-generation cluster: 2xB200 + 3xH100 + 3xA100_80GB
    Workload: Llama-70B (L=80, TP=4, seq=4096), global batch = 32 (M=16, b=2).
    """
    tiers = make_cluster(
        ["B200", "B200", "H100", "H100", "H100", "A100_80GB", "A100_80GB", "A100_80GB"]
    )
    model = WORKLOADS["llama_70b_tp4"]
    fabric = InterconnectConfig()
    M = 16
    b = 2

    res_uniform = uniform_partition(tiers, model, fabric, num_microbatches=M, microbatch_size=b)
    res_homo = homogeneous_fallback(tiers, model, fabric, num_microbatches=M, microbatch_size=b)
    res_greedy = greedy_throughput_partition(
        tiers, model, fabric, num_microbatches=M, microbatch_size=b
    )
    res_dp = hetpipe_dp_partition(
        tiers, model, fabric, num_microbatches=M, microbatch_size=b, tier_order_mode="auto"
    )
    res_dp_adapt = hetpipe_dp_adaptive(
        tiers,
        model,
        fabric,
        global_batch_size=M * b,
        candidate_microbatch_sizes=(1, 2, 4),
        tier_order_mode="auto",
    )
    assert res_dp is not None and res_dp_adapt is not None

    return {
        "uniform": res_uniform,
        "homogeneous_fallback": res_homo,
        "greedy_throughput": res_greedy,
        "hetpipe_dp": res_dp,
        "hetpipe_dp_adaptive": res_dp_adapt,
    }


def run_tight_hbm_oom_benchmark() -> Dict[str, PipelineEvalResult]:
    """
    Long-context tight-HBM 6-stage cluster: 2xB200 + 2xH100 + 2xA100_40GB
    Workload: Llama-32B (L=64, TP=2, seq=8192, M=16, b=2).
    Greedy throughput-proportional partitioning OOMs on stages [0, 1, 2, 3] (149.8% HBM),
    Uniform OOMs on stages [2, 3, 4, 5] (252.6% HBM), while HetPipe-DP stays 100% feasible
    and beats homogeneous_fallback cleanly.
    """
    tiers = make_cluster(
        ["B200", "B200", "H100", "H100", "A100_40GB", "A100_40GB"]
    )
    model = ModelConfig(
        name="llama_32b_tp2_8k",
        num_layers=64,
        hidden_dim=6144,
        ffn_dim=20480,
        num_heads=48,
        vocab_size=128256,
        seq_len=8192,
        microbatch_size=2,
        tp_degree=2,
    )
    fabric = InterconnectConfig()
    M = 16
    b = 2

    res_uniform = uniform_partition(tiers, model, fabric, num_microbatches=M, microbatch_size=b)
    res_homo = homogeneous_fallback(tiers, model, fabric, num_microbatches=M, microbatch_size=b)
    res_greedy = greedy_throughput_partition(
        tiers, model, fabric, num_microbatches=M, microbatch_size=b
    )
    res_dp = hetpipe_dp_partition(
        tiers, model, fabric, num_microbatches=M, microbatch_size=b, tier_order_mode="auto"
    )
    assert res_dp is not None
    return {
        "uniform": res_uniform,
        "homogeneous_fallback": res_homo,
        "greedy_throughput": res_greedy,
        "hetpipe_dp": res_dp,
    }


def run_early_stage_small_hbm_graveyard() -> Dict[str, PipelineEvalResult]:
    """
    Graveyard stress test: placing high-activation early stages on the smallest-HBM
    tier (`A100_40GB` at stage 0) under Llama-32B (L=64, TP=2, seq=4096, M=16, b=2).
    - `ascending_uniform`: A100_40GB at stages 0-1 holds 6x in-flight activations -> 281.7% HBM OOM!
    - `descending_uniform`: B200 at stages 0-1 holds 6x in-flight activations (fits), A100_40GB at
      stages 4-5 holds 1-2x (still OOMs at 155.4% under uniform, but 1.81x lower peak pressure!).
    - `ascending_greedy`: A100_40GB at stage 0 with greedy 4 layers -> 109.7% HBM OOM!
    - `descending_greedy`: A100_40GB at stage 5 with greedy 4 layers -> 98.2% HBM (fits!).
    - `hetpipe_dp_auto`: Joint tier-order + exact DP + selective checkpointing -> 100% feasible and fastest!
    """
    base_tiers = make_cluster(
        ["B200", "B200", "H100", "H100", "A100_40GB", "A100_40GB"]
    )
    model = WORKLOADS["llama_32b_tp2"]
    fabric = InterconnectConfig()
    M = 16
    b = 2

    desc_tiers = order_tiers_descending_hbm(base_tiers)
    asc_tiers = order_tiers_ascending_hbm(base_tiers)

    res_asc_unif = uniform_partition(
        asc_tiers, model, fabric, num_microbatches=M, microbatch_size=b, method_name="ascending_uniform"
    )
    res_desc_unif = uniform_partition(
        desc_tiers, model, fabric, num_microbatches=M, microbatch_size=b, method_name="descending_uniform"
    )
    res_asc_greedy = greedy_throughput_partition(
        asc_tiers, model, fabric, num_microbatches=M, microbatch_size=b
    )
    res_desc_greedy = greedy_throughput_partition(
        desc_tiers, model, fabric, num_microbatches=M, microbatch_size=b
    )
    res_dp = hetpipe_dp_partition(
        base_tiers, model, fabric, num_microbatches=M, microbatch_size=b, tier_order_mode="auto"
    )
    assert res_dp is not None
    return {
        "ascending_uniform": res_asc_unif,
        "descending_uniform": res_desc_unif,
        "ascending_greedy": res_asc_greedy,
        "descending_greedy": res_desc_greedy,
        "hetpipe_dp_auto": res_dp,
    }


def run_interconnect_alignment_benchmark() -> Dict[str, PipelineEvalResult]:
    """
    Compare contiguous tier placement (2 cross-gen IB cuts: B200-B200-H100-H100-A100-A100)
    vs interleaved placement (5 cross-gen IB cuts: B200-A100-H100-B200-A100-H100)
    under slower cross-generation RoCE/IB bridge fabric.
    """
    contiguous = make_cluster(["B200", "B200", "H100", "H100", "A100_80GB", "A100_80GB"])
    interleaved = make_cluster(["B200", "A100_80GB", "H100", "B200", "A100_80GB", "H100"])
    model = WORKLOADS["llama_70b_tp4"]
    fabric = InterconnectConfig(
        same_tier_ib_efficiency=0.85,
        cross_gen_bw_penalty=0.40,
        cross_gen_extra_latency_ms=0.35,
        overlap_efficiency=0.30,
        same_tier_nvlink_stages=True,
    )
    M = 16
    b = 2

    res_contig = hetpipe_dp_partition(
        contiguous, model, fabric, num_microbatches=M, microbatch_size=b, tier_order_mode="fixed", method_name="contiguous_dp"
    )
    res_inter = hetpipe_dp_partition(
        interleaved, model, fabric, num_microbatches=M, microbatch_size=b, tier_order_mode="fixed", method_name="interleaved_dp"
    )
    assert res_contig is not None and res_inter is not None
    return {
        "contiguous_dp": res_contig,
        "interleaved_dp": res_inter,
    }


def run_dp_bruteforce_parity_suite() -> List[ParityCaseResult]:
    """
    Exact optimality parity check: compare `hetpipe_dp_partition(..., tier_order_mode="fixed")`
    against exhaustive `bruteforce_optimal_partition` across 8 diverse heterogeneous test cases.
    """
    fabric_std = InterconnectConfig()
    fabric_nv = InterconnectConfig(same_tier_nvlink_stages=True, cross_gen_bw_penalty=0.45)

    cases = [
        ("3stage_B_H_A80_L12_M8", ["B200", "H100", "A100_80GB"], 12, 8, 2, fabric_std),
        ("3stage_B_H_A40_L14_M8", ["B200", "H100", "A100_40GB"], 14, 8, 2, fabric_std),
        ("3stage_A40_H_B_L12_M6", ["A100_40GB", "H100", "B200"], 12, 6, 2, fabric_std),
        ("4stage_B_H_H_A80_L16_M8", ["B200", "H100", "H100", "A100_80GB"], 16, 8, 2, fabric_std),
        ("4stage_B_B_H_A40_L16_M12", ["B200", "B200", "H100", "A100_40GB"], 16, 12, 2, fabric_nv),
        ("4stage_H_H_A80_A40_L14_M8", ["H100", "H100", "A100_80GB", "A100_40GB"], 14, 8, 2, fabric_std),
        ("4stage_interleaved_L12_M10", ["B200", "A100_80GB", "H100", "A100_40GB"], 12, 10, 2, fabric_nv),
        ("4stage_tight_hbm_L16_M16", ["B200", "H100", "A100_80GB", "A100_40GB"], 16, 16, 4, fabric_std),
    ]

    results: List[ParityCaseResult] = []
    for name, tier_names, L, M, b, fab in cases:
        tiers = make_cluster(tier_names)
        model = ModelConfig(
            name=f"parity_{name}",
            num_layers=L,
            hidden_dim=4096,
            ffn_dim=14336,
            num_heads=32,
            vocab_size=32000,
            seq_len=2048,
            microbatch_size=b,
            tp_degree=1,
        )
        dp_res = hetpipe_dp_partition(
            tiers, model, fab, num_microbatches=M, microbatch_size=b, tier_order_mode="fixed"
        )
        bf_res = bruteforce_optimal_partition(
            tiers, model, fab, num_microbatches=M, microbatch_size=b
        )
        assert dp_res is not None and bf_res is not None
        diff = abs(dp_res.analytical_makespan_ms - bf_res.analytical_makespan_ms)
        results.append(
            ParityCaseResult(
                case_name=name,
                dp_obj_ms=dp_res.analytical_makespan_ms,
                bf_obj_ms=bf_res.analytical_makespan_ms,
                abs_diff_ms=diff,
                layers_dp=dp_res.layers_per_stage,
                layers_bf=bf_res.layers_per_stage,
                exact_match=(diff < 1e-11),
            )
        )
    return results


def print_summary() -> None:
    print("=== 1. Primary 8-Stage Mixed Cluster (2xB200 + 3xH100 + 3xA100_80GB, Llama-70B, M=16, b=2) ===")
    prim = run_primary_mixed_cluster_benchmark()
    for k, r in prim.items():
        print(
            f"  {k:22s} | feas={str(r.feasible):5s} | oom={list(r.oom_stages)} | "
            f"tiers={list(r.tier_order)} | layers={list(r.layers_per_stage)} | "
            f"M={r.num_microbatches:2d} b={r.microbatch_size} | "
            f"sim_ms={r.sim_makespan_ms:8.2f} | max_mem={r.max_mem_utilization*100:5.1f}% | "
            f"tok/s={r.throughput_tokens_per_s:9.1f}"
        )

    print("\n=== 2. Long-Context Tight-HBM 6-Stage Cluster (2xB200 + 2xH100 + 2xA100_40GB, Llama-32B, seq=8192) ===")
    tight = run_tight_hbm_oom_benchmark()
    for k, r in tight.items():
        print(
            f"  {k:22s} | feas={str(r.feasible):5s} | oom={list(r.oom_stages)} | "
            f"layers={list(r.layers_per_stage)} | ckpts={list(r.checkpoints)} | "
            f"sim_ms={r.sim_makespan_ms:8.2f} | max_mem={r.max_mem_utilization*100:5.1f}% | "
            f"tok/s={r.throughput_tokens_per_s:9.1f}"
        )

    print("\n=== 3. Early-Stage Small-HBM Graveyard (A100_40GB at Stage 0 vs Stage 5, Llama-32B, seq=4096) ===")
    ord_res = run_early_stage_small_hbm_graveyard()
    for k, r in ord_res.items():
        print(
            f"  {k:20s} | feas={str(r.feasible):5s} | oom={list(r.oom_stages)} | "
            f"layers={list(r.layers_per_stage)} | sim_ms={r.sim_makespan_ms:8.2f} | "
            f"max_mem={r.max_mem_utilization*100:5.1f}% | tok/s={r.throughput_tokens_per_s:9.1f}"
        )

    print("\n=== 4. Inter-Generation IB Alignment (Contiguous vs Interleaved) ===")
    ib_res = run_interconnect_alignment_benchmark()
    for k, r in ib_res.items():
        print(
            f"  {k:20s} | feas={str(r.feasible):5s} | layers={list(r.layers_per_stage)} | "
            f"sim_ms={r.sim_makespan_ms:8.2f} | tok/s={r.throughput_tokens_per_s:9.1f}"
        )

    print("\n=== 5. Exact DP vs Brute-Force Parity ===")
    parity = run_dp_bruteforce_parity_suite()
    for p in parity:
        print(
            f"  {p.case_name:28s} | dp={p.dp_obj_ms:8.4f} | bf={p.bf_obj_ms:8.4f} | "
            f"diff={p.abs_diff_ms:.2e} | match={p.exact_match}"
        )


if __name__ == "__main__":
    print_summary()
