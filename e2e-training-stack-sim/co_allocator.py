"""
Novel Cross-Layer Co-Design Algorithms for End-to-End Distributed Training:
  1. `TrainStack-Opt`: Joint 4D HBM-MFU-ETTR Pareto Co-Allocator over
     (PP, DP/Sharding, Precision/Optimizer, ActCkpt, B_micro, CkptTier) with
     exact Lambert-W tau* and OptBucket-FSDP inner solvers.
  2. `FaultAware-Adaptive-Stack`: Exact cluster-scale hot-spare gating rule
     eliminating the small-cluster hot-spare inversion (N < N*_spare) while
     capturing massive ETTR gains at 16K-100K GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from simulator import (
    ClusterSpec,
    ModelSpec,
    SimulationResult,
    StackConfig,
    _ettr_for_tier,
    simulate_stack,
)


@dataclass
class CoAllocatorOutput:
    best_config: StackConfig
    best_result: SimulationResult
    decoupled_fixed_mb_result: SimulationResult
    pareto_frontier: List[Tuple[StackConfig, SimulationResult]]
    unlocked_microbatch_gain_x: float
    is_superlinear_unlock: bool
    candidates_evaluated: int
    feasible_candidates: int


def select_fault_aware_ckpt_tier(
    num_gpus: int,
    per_gpu_mtbf_hours: float,
    model_state_bytes: float,
    hot_spare_frac: float = 0.005,
) -> Tuple[str, float, float]:
    """
    Novel Algorithm 2 (`FaultAware-Adaptive-Stack`):
    Exact scale-gating rule between `inmem_p2p` (zero spare overhead) and
    `elastic_p2p_hotspare` (0.5% hot spares + in-situ NCCL rebind).

    Chooses `elastic_p2p_hotspare` iff:
        (1 - f_s) * ETTR_elastic_raw(N) > ETTR_inmem_p2p(N)
    Eliminates the 1K-GPU hot-spare inversion while dominating at N >= N*_spare.

    Returns (chosen_tier, chosen_ettr, tau_star_s).
    """
    ettr_p2p, tau_p2p = _ettr_for_tier(
        "inmem_p2p", num_gpus, per_gpu_mtbf_hours, model_state_bytes, hot_spare_frac=0.0
    )
    ettr_elastic, tau_elastic = _ettr_for_tier(
        "elastic_p2p_hotspare",
        num_gpus,
        per_gpu_mtbf_hours,
        model_state_bytes,
        hot_spare_frac=hot_spare_frac,
    )
    if ettr_elastic > ettr_p2p:
        return "elastic_p2p_hotspare", ettr_elastic, tau_elastic
    return "inmem_p2p", ettr_p2p, tau_p2p


def find_hot_spare_crossover_n(
    per_gpu_mtbf_hours: float = 50_000.0,
    model_state_bytes: float = 12e12,
    hot_spare_frac: float = 0.005,
) -> int:
    """Finds exact smallest cluster size N*_spare (multiple of 64) where hot spares beat bare P2P."""
    for n in range(64, 65536, 64):
        tier, _, _ = select_fault_aware_ckpt_tier(
            n, per_gpu_mtbf_hours, model_state_bytes, hot_spare_frac
        )
        if tier == "elastic_p2p_hotspare":
            return n
    return 65536


def trainstack_opt(
    cluster: ClusterSpec,
    model: ModelSpec,
    baseline_throughput_tflops_per_gpu: float,
    fixed_b_micro_for_decoupled: int = 1,
    allow_fp4: bool = True,
) -> CoAllocatorOutput:
    """
    Novel Algorithm 1 (`TrainStack-Opt`):
    Jointly solves the constrained 4D allocation problem:
        max_{PP, DP, Opt, Prec, ActCkpt, B_micro, CkptTier}
            Phi_eff = S_opt * MFU * ETTR(tau*)
        s.t.  M_peak(B_micro) <= M_cap   and   0 destructive collisions.

    Also computes the exact HBM-vs-Throughput Pareto frontier and compares against
    a decoupled allocator that holds B_micro fixed (isolating the super-linear
    micro-batch unlock effect).
    """
    # Candidate search grid (conflict-free primitives only; collision candidates are excluded by constraint)
    optimizers = ["muon_pe3_int8", "adafreq_soap_b1024", "adamw"]
    precisions = ["nvfp4_2d_had", "mxfp8", "bf16"] if allow_fp4 else ["mxfp8", "bf16"]
    pipelines = ["dualpipev", "zbv"] if model.is_moe else ["zbv", "1f1b"]
    shardings = ["topo_hsdp_q", "hsdp_zero1", "flat_zero3"]
    act_ckpts = ["hybrid_dp", "selective_dp", "full"]
    pp_options = [1, 2, 4, 8] if model.params_b >= 70.0 else [1, 2, 4]
    tp_degree = 1 if model.params_b <= 70.0 else (4 if not model.is_moe else 1)
    ep_degree = 64 if model.is_moe else 1
    moe_comm = "asym_q_a2a_dmsinkhorn" if model.is_moe else "none"
    wan_comm = "dc_stream_hadamard_diloco" if cluster.num_islands > 1 else "none"
    b_micro_options = [1, 2, 4, 8]

    # Use FaultAware-Adaptive-Stack to select optimal checkpoint tier for this cluster scale
    # (exact inner solver: avoids brute-forcing dominated Sync PFS / Async-2Stage)
    approx_state_bytes = model.params_b * 1e9 * 10.0
    best_ckpt_tier, _, _ = select_fault_aware_ckpt_tier(
        cluster.num_gpus, cluster.hw.per_gpu_mtbf_hours, approx_state_bytes
    )

    feasible_pairs: List[Tuple[StackConfig, SimulationResult]] = []
    decoupled_best_res: SimulationResult | None = None
    candidates_evaluated = 0

    for opt in optimizers:
        for prec in precisions:
            for pipe in pipelines:
                for shard in shardings:
                    for act in act_ckpts:
                        for pp in pp_options:
                            gpus_per_island = cluster.num_gpus // max(1, cluster.num_islands)
                            if gpus_per_island % (pp * tp_degree) != 0:
                                continue
                            for b_micro in b_micro_options:
                                candidates_evaluated += 1
                                cfg = StackConfig(
                                    name=f"TrainStackOpt({opt},{prec},{pipe},{shard},{act},PP={pp},Bm={b_micro},{best_ckpt_tier})",
                                    optimizer=opt,
                                    precision=prec,
                                    pipeline=pipe,
                                    sharding=shard,
                                    act_ckpt=act,
                                    ckpt_tier=best_ckpt_tier,
                                    moe_comm=moe_comm,
                                    wan_comm=wan_comm,
                                    pp_degree=pp,
                                    tp_degree=tp_degree,
                                    ep_degree=ep_degree,
                                    b_micro=b_micro,
                                    opt_bucket=True,
                                    hr_ef_allreduce=(shard == "topo_hsdp_q"),
                                )
                                res = simulate_stack(
                                    cfg, cluster, model, baseline_throughput_tflops_per_gpu
                                )
                                if not res.feasible:
                                    continue
                                feasible_pairs.append((cfg, res))
                                if b_micro == fixed_b_micro_for_decoupled:
                                    if (
                                        decoupled_best_res is None
                                        or res.effective_throughput_tflops_per_gpu
                                        > decoupled_best_res.effective_throughput_tflops_per_gpu
                                    ):
                                        decoupled_best_res = res

    if not feasible_pairs:
        raise RuntimeError(f"No feasible configuration found for {cluster.name} / {model.name}")

    # Pick global maximum effective throughput
    best_cfg, best_res = max(
        feasible_pairs, key=lambda pair: pair[1].effective_throughput_tflops_per_gpu
    )

    if decoupled_best_res is None:
        decoupled_best_res = best_res

    # Extract exact 2D Pareto frontier: minimize peak_hbm_gib, maximize effective_throughput_tflops_per_gpu
    sorted_by_hbm = sorted(feasible_pairs, key=lambda pair: (pair[1].peak_hbm_gib, -pair[1].effective_throughput_tflops_per_gpu))
    pareto: List[Tuple[StackConfig, SimulationResult]] = []
    max_tp_so_far = -1.0
    for cfg, res in sorted_by_hbm:
        if res.effective_throughput_tflops_per_gpu > max_tp_so_far + 1e-9:
            pareto.append((cfg, res))
            max_tp_so_far = res.effective_throughput_tflops_per_gpu

    unlock_gain = (
        best_res.effective_throughput_tflops_per_gpu
        / max(decoupled_best_res.effective_throughput_tflops_per_gpu, 1e-12)
    )
    is_superlinear = (best_cfg.b_micro > fixed_b_micro_for_decoupled) and (unlock_gain > 1.005)

    return CoAllocatorOutput(
        best_config=best_cfg,
        best_result=best_res,
        decoupled_fixed_mb_result=decoupled_best_res,
        pareto_frontier=pareto,
        unlocked_microbatch_gain_x=unlock_gain,
        is_superlinear_unlock=is_superlinear,
        candidates_evaluated=candidates_evaluated,
        feasible_candidates=len(feasible_pairs),
    )
