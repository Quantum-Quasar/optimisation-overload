"""
Exact 1F1B pipeline simulator, analytical makespan evaluator, and HBM-constrained
activation budget checker for heterogeneous multi-generation GPU clusters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from hardware import (
    GPUTier,
    InterconnectConfig,
    ModelConfig,
    cluster_stage_compute_ms,
    stage_p2p_comm_ms,
)


@dataclass(frozen=True)
class StageProfile:
    """Per-stage resource and timing breakdown."""

    stage_idx: int
    tier_name: str
    num_layers: int
    checkpoint: str
    fwd_ms: float
    bwd_ms: float
    comm_exposed_ms: float
    total_stage_ms: float
    in_flight_microbatches: int
    param_mem_gb: float
    act_mem_gb: float
    comm_buf_gb: float
    peak_mem_gb: float
    usable_hbm_gb: float
    oom: bool


@dataclass(frozen=True)
class PipelineEvalResult:
    """Full evaluation of a heterogeneous pipeline schedule."""

    method: str
    tier_order: Tuple[str, ...]
    layers_per_stage: Tuple[int, ...]
    checkpoints: Tuple[str, ...]
    num_microbatches: int
    microbatch_size: int
    feasible: bool
    oom_stages: Tuple[int, ...]
    max_mem_utilization: float
    bottleneck_stage_ms: float
    sum_stage_ms: float
    analytical_makespan_ms: float
    sim_makespan_ms: float
    bubble_fraction: float
    throughput_tokens_per_s: float
    stage_profiles: Tuple[StageProfile, ...]


def evaluate_stage_memory(
    tier: GPUTier,
    model: ModelConfig,
    num_layers: int,
    stage_idx: int,
    num_stages: int,
    num_microbatches: int,
    microbatch_size: int | None = None,
    checkpoint: str = "none",
) -> Tuple[int, float, float, float, float, bool]:
    """
    Compute exact peak HBM footprint (GiB) for stage `stage_idx` under 1F1B.

    In 1F1B, stage `s` holds at most `min(M, P - s)` in-flight microbatches'
    activations simultaneously before backward passes free them.
    """
    in_flight = min(num_microbatches, num_stages - stage_idx)
    param_mem = num_layers * model.layer_param_memory_gb()
    if stage_idx == 0 or stage_idx == num_stages - 1:
        param_mem += model.embedding_memory_gb()
    act_per_mb = num_layers * model.layer_activation_memory_gb(microbatch_size, checkpoint)
    act_mem = in_flight * act_per_mb
    # Double-buffered P2P comm buffers + small runtime scratch (1.5 GiB)
    comm_buf_gb = (4.0 * model.boundary_activation_bytes(microbatch_size)) / (1024.0 ** 3) + 1.5
    peak_mem = param_mem + act_mem + comm_buf_gb
    oom = peak_mem > tier.usable_hbm_gb
    return in_flight, param_mem, act_mem, comm_buf_gb, peak_mem, oom


def evaluate_stage_latency(
    tiers: Sequence[GPUTier],
    model: ModelConfig,
    fabric: InterconnectConfig,
    num_layers: int,
    stage_idx: int,
    microbatch_size: int | None = None,
    checkpoint: str = "none",
) -> Tuple[float, float, float, float]:
    """
    Compute (fwd_ms, bwd_ms, comm_exposed_ms, total_stage_ms) for stage `stage_idx`.

    Each interior stage sends forward activations to s+1 and backward gradients to s-1;
    the unhidden fraction `(1 - overlap_efficiency)` adds directly to stage latency.
    """
    num_stages = len(tiers)
    tier = tiers[stage_idx]
    fwd_ms, bwd_ms = cluster_stage_compute_ms(
        tier=tier,
        model=model,
        num_layers=num_layers,
        stage_idx=stage_idx,
        num_stages=num_stages,
        microbatch_size=microbatch_size,
        checkpoint=checkpoint,
    )
    comm_raw = 0.0
    if stage_idx < num_stages - 1:
        comm_raw += stage_p2p_comm_ms(tier, tiers[stage_idx + 1], model, fabric, microbatch_size)
    if stage_idx > 0:
        comm_raw += stage_p2p_comm_ms(tier, tiers[stage_idx - 1], model, fabric, microbatch_size)
    comm_exposed = comm_raw * (1.0 - fabric.overlap_efficiency)
    total_ms = fwd_ms + bwd_ms + comm_exposed
    return fwd_ms, bwd_ms, comm_exposed, total_ms


def simulate_1f1b_makespan(
    fwd_times: Sequence[float],
    bwd_times: Sequence[float],
    p2p_times: Sequence[float],
    num_microbatches: int,
) -> float:
    """
    Deterministic discrete-event 1F1B pipeline simulator.

    Models exact warmup, steady-state 1F1B alternation, and cooldown across P stages
    with inter-stage P2P forward/backward dependency latencies `p2p_times[s]` (length P-1).
    Returns exact total makespan (ms) until stage 0 finishes backward of microbatch M-1.
    """
    P = len(fwd_times)
    M = num_microbatches
    if P == 0 or M == 0:
        return 0.0
    if P == 1:
        return M * (fwd_times[0] + bwd_times[0])

    # Track completion times of F(s, m) and B(s, m)
    fwd_done: List[List[float]] = [[0.0] * M for _ in range(P)]
    bwd_done: List[List[float]] = [[0.0] * M for _ in range(P)]
    stage_free: List[float] = [0.0] * P

    # Build canonical 1F1B execution order per stage:
    # Warmup: min(M, P - 1 - s) forward passes
    # Steady: alternate (F, B)
    # Cooldown: remaining backward passes
    stage_ops: List[List[Tuple[str, int]]] = []
    for s in range(P):
        ops: List[Tuple[str, int]] = []
        warmup = min(M, P - 1 - s)
        f_idx = 0
        b_idx = 0
        for _ in range(warmup):
            ops.append(("F", f_idx))
            f_idx += 1
        while f_idx < M:
            ops.append(("F", f_idx))
            f_idx += 1
            ops.append(("B", b_idx))
            b_idx += 1
        while b_idx < M:
            ops.append(("B", b_idx))
            b_idx += 1
        stage_ops.append(ops)

    # Event-driven topological execution of all 2*P*M operations
    ptr = [0] * P
    total_ops = 2 * P * M
    done_ops = 0
    f_ready = [[False] * M for _ in range(P)]
    b_ready = [[False] * M for _ in range(P)]

    while done_ops < total_ops:
        progressed = False
        for s in range(P):
            if ptr[s] >= len(stage_ops[s]):
                continue
            op, m = stage_ops[s][ptr[s]]
            if op == "F":
                if s > 0 and not f_ready[s - 1][m]:
                    continue
                dep_t = 0.0 if s == 0 else (fwd_done[s - 1][m] + p2p_times[s - 1])
                start = max(stage_free[s], dep_t)
                end = start + fwd_times[s]
                fwd_done[s][m] = end
                stage_free[s] = end
                f_ready[s][m] = True
                ptr[s] += 1
                done_ops += 1
                progressed = True
            else:
                if not f_ready[s][m]:
                    continue
                if s < P - 1 and not b_ready[s + 1][m]:
                    continue
                dep_f = fwd_done[s][m]
                dep_b = 0.0 if s == P - 1 else (bwd_done[s + 1][m] + p2p_times[s])
                start = max(stage_free[s], dep_f, dep_b)
                end = start + bwd_times[s]
                bwd_done[s][m] = end
                stage_free[s] = end
                b_ready[s][m] = True
                ptr[s] += 1
                done_ops += 1
                progressed = True
        if not progressed:
            raise RuntimeError("Deadlock detected in 1F1B schedule simulation")

    return max(stage_free)


def evaluate_pipeline(
    method: str,
    tiers: Sequence[GPUTier],
    layers_per_stage: Sequence[int],
    checkpoints: Sequence[str],
    model: ModelConfig,
    fabric: InterconnectConfig,
    num_microbatches: int,
    microbatch_size: int | None = None,
) -> PipelineEvalResult:
    """Evaluate a complete pipeline configuration (analytical + exact 1F1B sim + HBM check)."""
    P = len(tiers)
    if len(layers_per_stage) != P or len(checkpoints) != P:
        raise ValueError("layers_per_stage and checkpoints must match len(tiers)")
    if sum(layers_per_stage) != model.num_layers:
        raise ValueError(
            f"Layer conservation violated: sum={sum(layers_per_stage)} != {model.num_layers}"
        )

    b = model.microbatch_size if microbatch_size is None else microbatch_size
    profiles: List[StageProfile] = []
    fwd_list: List[float] = []
    bwd_list: List[float] = []
    stage_totals: List[float] = []
    oom_stages: List[int] = []

    for s in range(P):
        fwd_ms, bwd_ms, comm_exp, tot_ms = evaluate_stage_latency(
            tiers, model, fabric, layers_per_stage[s], s, b, checkpoints[s]
        )
        in_flight, p_mem, a_mem, c_mem, peak_mem, oom = evaluate_stage_memory(
            tiers[s], model, layers_per_stage[s], s, P, num_microbatches, b, checkpoints[s]
        )
        if oom:
            oom_stages.append(s)
        fwd_list.append(fwd_ms)
        bwd_list.append(bwd_ms)
        stage_totals.append(tot_ms)
        profiles.append(
            StageProfile(
                stage_idx=s,
                tier_name=tiers[s].name,
                num_layers=layers_per_stage[s],
                checkpoint=checkpoints[s],
                fwd_ms=fwd_ms,
                bwd_ms=bwd_ms,
                comm_exposed_ms=comm_exp,
                total_stage_ms=tot_ms,
                in_flight_microbatches=in_flight,
                param_mem_gb=p_mem,
                act_mem_gb=a_mem,
                comm_buf_gb=c_mem,
                peak_mem_gb=peak_mem,
                usable_hbm_gb=tiers[s].usable_hbm_gb,
                oom=oom,
            )
        )

    p2p_unhidden = [
        stage_p2p_comm_ms(tiers[s], tiers[s + 1], model, fabric, b) * (1.0 - fabric.overlap_efficiency)
        for s in range(P - 1)
    ]
    sim_makespan = simulate_1f1b_makespan(fwd_list, bwd_list, p2p_unhidden, num_microbatches)

    bottleneck = max(stage_totals) if stage_totals else 0.0
    sum_stages = sum(stage_totals)
    analytical_makespan = sum_stages + (num_microbatches - 1) * bottleneck

    # Effective bubble fraction: 1 - (total useful compute+comm work) / (P * sim_makespan)
    useful_work = num_microbatches * sum_stages
    total_gpu_time = P * sim_makespan if sim_makespan > 0 else 1.0
    bubble_frac = max(0.0, 1.0 - useful_work / total_gpu_time)

    total_tokens = float(num_microbatches * b * model.seq_len)
    throughput = (total_tokens / (sim_makespan / 1e3)) if (sim_makespan > 0 and not oom_stages) else 0.0
    max_mem_util = max((p.peak_mem_gb / p.usable_hbm_gb) for p in profiles) if profiles else 0.0

    return PipelineEvalResult(
        method=method,
        tier_order=tuple(t.name for t in tiers),
        layers_per_stage=tuple(layers_per_stage),
        checkpoints=tuple(checkpoints),
        num_microbatches=num_microbatches,
        microbatch_size=b,
        feasible=(len(oom_stages) == 0),
        oom_stages=tuple(oom_stages),
        max_mem_utilization=max_mem_util,
        bottleneck_stage_ms=bottleneck,
        sum_stage_ms=sum_stages,
        analytical_makespan_ms=analytical_makespan,
        sim_makespan_ms=sim_makespan,
        bubble_fraction=bubble_frac,
        throughput_tokens_per_s=throughput,
        stage_profiles=tuple(profiles),
    )
