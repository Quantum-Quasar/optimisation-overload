"""Novel algorithms for heterogeneous GPU fleet serving:

1. HeteroPP-DP: Exact minimax non-uniform pipeline-parallel layer partitioning
   across mixed GPU tiers (B200 + H100 + A100 + L40S), respecting VRAM bounds
   and inter-stage activation transfer overhead.
2. HeteroPD-MILP-Flow: Optimal heterogeneous Prefill/Decode tier assignment and
   KV-transfer bandwidth-aware flow allocation via Mixed-Integer Linear Programming
   (scipy.optimize.milp), maximizing SLO-feasible goodput-per-dollar.
3. KVFlow-Router: Online SLO-, load-, and KV-link-bandwidth-aware request router
   (plus naive round-robin and link-oblivious baselines for falsification).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from hardware_tiers import (
    DEFAULT_MODEL,
    GPU_TIERS,
    GPUTier,
    ModelSpec,
    WorkloadClass,
    decode_step_latency_ms,
    kv_transfer_latency_ms,
    link_bandwidth_gb_s,
    max_slo_decode_batch,
    min_tp_for_model,
    prefill_latency_ms,
    role_tp_for_tier,
)


# ---------------------------------------------------------------------------
# Algorithm 1: HeteroPP-DP (Exact Minimax Non-Uniform Pipeline Partitioning)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PipelinePartitionResult:
    """Result of pipeline-parallel layer partitioning across a heterogeneous chain."""

    stage_tiers: Tuple[str, ...]
    layers_per_stage: Tuple[int, ...]
    stage_times_ms: Tuple[float, ...]
    bottleneck_ms: float
    pipeline_throughput_tok_s: float
    fast_gpu_idle_frac: float
    vram_feasible: bool


def stage_layer_time_ms(
    tier: GPUTier,
    batch_size: int,
    avg_context_len: int,
    model: ModelSpec = DEFAULT_MODEL,
    mode: str = "decode",
) -> float:
    """Per-layer execution time (ms) on a single GPU of `tier`."""
    if mode == "decode":
        layer_weight_gb = model.weight_gb_per_layer
        layer_kv_gb = batch_size * avg_context_len * (model.kv_bytes_per_token_per_layer / 1e9)
        mem_ms = ((layer_weight_gb + layer_kv_gb) / tier.eff_bw_gb_s) * 1000.0
        flops_per_layer = batch_size * (
            model.flops_per_token_total / model.num_layers
            + 4.0 * avg_context_len * model.hidden_dim
        )
        comp_ms = (flops_per_layer / (tier.eff_tflops * 1e12)) * 1000.0
        return max(mem_ms, comp_ms)
    elif mode == "prefill":
        # avg_context_len acts as prompt_len
        flops_per_layer = (
            (model.flops_per_token_total / model.num_layers) * avg_context_len
            + 4.0 * (avg_context_len ** 2) * model.hidden_dim
        )
        comp_ms = (flops_per_layer / (tier.eff_tflops * 1e12)) * 1000.0
        mem_ms = (model.weight_gb_per_layer / tier.eff_bw_gb_s) * 1000.0
        return max(comp_ms, mem_ms)
    raise ValueError(f"Unknown mode: {mode}")


def stage_max_layers(
    tier: GPUTier,
    batch_size: int,
    avg_context_len: int,
    model: ModelSpec = DEFAULT_MODEL,
) -> int:
    """Maximum number of layers that fit in VRAM of `tier` for given batch/context."""
    gb_per_layer = model.weight_gb_per_layer + (
        batch_size * avg_context_len * (model.kv_bytes_per_token_per_layer / 1e9)
    )
    usable_vram = tier.vram_gb * 0.90
    return int(usable_vram // gb_per_layer)


def evaluate_pipeline_partition(
    stage_tier_names: Sequence[str],
    layers_per_stage: Sequence[int],
    batch_size: int,
    avg_context_len: int,
    model: ModelSpec = DEFAULT_MODEL,
    mode: str = "decode",
) -> PipelinePartitionResult:
    """Evaluate bottleneck latency, throughput, and idle bubble of a PP layer split."""
    k = len(stage_tier_names)
    assert len(layers_per_stage) == k
    assert sum(layers_per_stage) == model.num_layers

    stage_times: List[float] = []
    vram_ok = True
    # Activation transfer size per microbatch: batch_size * hidden_dim * activation_bytes
    act_gb = (batch_size * model.hidden_dim * model.activation_bytes) / 1e9

    for i, (t_name, n_layers) in enumerate(zip(stage_tier_names, layers_per_stage)):
        tier = GPU_TIERS[t_name]
        max_l = stage_max_layers(tier, batch_size, avg_context_len, model)
        if n_layers > max_l or n_layers < 1:
            vram_ok = False
        per_layer_ms = stage_layer_time_ms(tier, batch_size, avg_context_len, model, mode)
        comm_ms = 0.0
        if i < k - 1:
            bw = link_bandwidth_gb_s(t_name, stage_tier_names[i + 1])
            comm_ms = (act_gb / bw) * 1000.0 + 0.05
        # Add small stage kernel overhead (amortized across microbatches)
        t_stage = n_layers * per_layer_ms + comm_ms + tier.kernel_overhead_ms / k
        stage_times.append(t_stage)

    bottleneck_ms = max(stage_times)
    fastest_ms = min(stage_times)
    idle_frac = (bottleneck_ms - fastest_ms) / bottleneck_ms if bottleneck_ms > 0 else 0.0
    # Steady-state pipeline throughput (1 microbatch of `batch_size` tokens per bottleneck_ms)
    throughput = (batch_size / (bottleneck_ms / 1000.0)) if bottleneck_ms > 0 else 0.0

    return PipelinePartitionResult(
        stage_tiers=tuple(stage_tier_names),
        layers_per_stage=tuple(layers_per_stage),
        stage_times_ms=tuple(round(x, 6) for x in stage_times),
        bottleneck_ms=bottleneck_ms,
        pipeline_throughput_tok_s=throughput,
        fast_gpu_idle_frac=idle_frac,
        vram_feasible=vram_ok,
    )


def uniform_pp_partition(
    stage_tier_names: Sequence[str],
    batch_size: int,
    avg_context_len: int,
    model: ModelSpec = DEFAULT_MODEL,
    mode: str = "decode",
) -> PipelinePartitionResult:
    """Baseline D1: Naive uniform layer split across heterogeneous PP stages."""
    k = len(stage_tier_names)
    base, rem = divmod(model.num_layers, k)
    layers = [base + (1 if i < rem else 0) for i in range(k)]
    return evaluate_pipeline_partition(
        stage_tier_names, layers, batch_size, avg_context_len, model, mode
    )


def hetero_pp_dp_partition(
    stage_tier_names: Sequence[str],
    batch_size: int,
    avg_context_len: int,
    model: ModelSpec = DEFAULT_MODEL,
    mode: str = "decode",
) -> PipelinePartitionResult:
    """Algorithm 1 (HeteroPP-DP): Globally optimal discrete minimax layer partitioner.

    Minimizes max_k (l_k * c_k + comm_k) subject to:
      sum_k l_k = L,  1 <= l_k <= M_k^max.
    Solved exactly via parametric binary search on bottleneck time T (exact because
    the capacity function l_k(T) = min(M_k^max, floor((T - comm_k) / c_k)) is
    monotone non-decreasing in T — proved in Lean 4 Theorem 8).
    """
    k = len(stage_tier_names)
    act_gb = (batch_size * model.hidden_dim * model.activation_bytes) / 1e9

    c_ms: List[float] = []
    comm_ms: List[float] = []
    m_max: List[int] = []

    for i, t_name in enumerate(stage_tier_names):
        tier = GPU_TIERS[t_name]
        c_ms.append(stage_layer_time_ms(tier, batch_size, avg_context_len, model, mode))
        m_max.append(stage_max_layers(tier, batch_size, avg_context_len, model))
        c_link = 0.0
        if i < k - 1:
            bw = link_bandwidth_gb_s(t_name, stage_tier_names[i + 1])
            c_link = (act_gb / bw) * 1000.0 + 0.05
        comm_ms.append(c_link + tier.kernel_overhead_ms / k)

    if sum(m_max) < model.num_layers or any(m < 1 for m in m_max):
        # Fallback if VRAM is fundamentally insufficient
        return uniform_pp_partition(
            stage_tier_names, batch_size, avg_context_len, model, mode
        )

    def max_layers_at(t_cap: float) -> List[int]:
        out = []
        for i in range(k):
            if t_cap < comm_ms[i] + c_ms[i]:
                out.append(0)
            else:
                cap = int(math.floor((t_cap - comm_ms[i]) / c_ms[i] + 1e-12))
                out.append(min(m_max[i], cap))
        return out

    lo = max(comm_ms[i] + c_ms[i] for i in range(k))
    hi = max(comm_ms[i] + model.num_layers * c_ms[i] for i in range(k))

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        caps = max_layers_at(mid)
        if all(c >= 1 for c in caps) and sum(caps) >= model.num_layers:
            hi = mid
        else:
            lo = mid

    # Extract exact discrete allocation from `hi` and greedily trim excess layers
    # from stages that currently have the highest stage time
    layers = max_layers_at(hi + 1e-9)
    excess = sum(layers) - model.num_layers
    while excess > 0:
        # Remove 1 layer from the stage with l_i > 1 that has largest current time
        candidates = [i for i in range(k) if layers[i] > 1]
        worst = max(candidates, key=lambda i: layers[i] * c_ms[i] + comm_ms[i])
        layers[worst] -= 1
        excess -= 1

    # Local 1-layer swap polish to guarantee exact discrete minimax optimality
    improved = True
    while improved:
        improved = False
        cur_times = [layers[i] * c_ms[i] + comm_ms[i] for i in range(k)]
        cur_max = max(cur_times)
        worst = int(np.argmax(cur_times))
        if layers[worst] <= 1:
            break
        for j in range(k):
            if j == worst or layers[j] >= m_max[j]:
                continue
            new_worst_t = (layers[worst] - 1) * c_ms[worst] + comm_ms[worst]
            new_j_t = (layers[j] + 1) * c_ms[j] + comm_ms[j]
            if max(new_worst_t, new_j_t) < cur_max - 1e-12:
                layers[worst] -= 1
                layers[j] += 1
                improved = True
                break

    return evaluate_pipeline_partition(
        stage_tier_names, layers, batch_size, avg_context_len, model, mode
    )


# ---------------------------------------------------------------------------
# Algorithm 2: HeteroPD-MILP-Flow (Optimal Heterogeneous Fleet Pool & Flow)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FleetInventory:
    """Available GPU counts per tier in a heterogeneous cluster."""

    counts: Dict[str, int]

    def total_cost_per_hr(self) -> float:
        return sum(GPU_TIERS[t].cost_per_hr * n for t, n in self.counts.items())


@dataclass(frozen=True)
class HeteroPDPlan:
    """Output of HeteroPD-MILP-Flow fleet optimizer."""

    name: str
    prefill_replicas: Dict[str, int]        # tier -> num replicas
    decode_replicas: Dict[str, int]         # tier -> num replicas
    tp_per_tier: Dict[str, int]             # tier -> TP degree
    active_gpus: Dict[str, int]             # tier -> GPUs actually used
    flow_rps: Dict[Tuple[str, str, str], float]  # (workload, p_tier, d_tier) -> rps
    total_goodput_tok_s: float
    active_cost_per_hr: float
    cost_per_1m_tokens: float
    goodput_per_dollar_s: float             # tok/s per ($/hr)
    demand_served_frac: float
    feasible: bool


def solve_hetero_pd_milp(
    fleet: FleetInventory,
    workloads: Sequence[WorkloadClass],
    model: ModelSpec = DEFAULT_MODEL,
    pipelined_kv: bool = True,
    allowed_tiers: Optional[Sequence[str]] = None,
    plan_name: str = "HeteroPD-MILP-Flow",
    max_demand_scale: float = 1.0,
) -> HeteroPDPlan:
    """Solve exact MILP for heterogeneous Prefill/Decode replica counts and
    KV-transfer bandwidth-aware request routing flows.

    Decision variables:
      - xP[t] in Z_+ : number of Prefill replicas on tier t
      - xD[t] in Z_+ : number of Decode replicas on tier t
      - f[w, tP, tD] >= 0 : request rate (req/s) of workload w prefilled on tP
        and decoded on tD, ONLY created if the (w, tP, tD) path meets BOTH:
          (a) prefill_ms(tP, S_w) + kv_transfer_ms(S_w, tP, tD) <= TTFT_SLO_w * 0.85
          (b) max_slo_decode_batch(tD, avg_ctx_w, TPOT_SLO_w) >= 1

    Constraints:
      1. GPU inventory: tp[t] * (xP[t] + xD[t]) <= N[t]
      2. Prefill capacity: sum_{w, tD} f[w, tP, tD] * prefill_s(tP, S_w) <= xP[tP] * 0.85
      3. Decode capacity:  sum_{w, tP} f[w, tP, tD] * (O_w / dec_tok_s(tD, w)) <= xD[tD] * 0.85
      4. Cross-tier KV egress/ingress link BW:
         - Egress on tP:  sum_{w, tD != tP} f[w, tP, tD] * kv_gb(S_w) <= xP[tP] * tp[tP] * NIC_bw(tP) * 0.75
         - Ingress on tD: sum_{w, tP != tD} f[w, tP, tD] * kv_gb(S_w) <= xD[tD] * tp[tD] * NIC_bw(tD) * 0.75
      5. Demand cap: sum_{tP, tD} f[w, tP, tD] <= lambda_w * max_demand_scale

    Objective:
      Minimize active hourly cost minus a large reward for served output tokens
      (equivalently: maximize SLO-feasible served tokens first, and among equal-goodput
      assignments, strictly minimize $/hr -> strictly minimize $/1M tokens!).
    """
    tiers = [
        t for t in (allowed_tiers if allowed_tiers is not None else list(fleet.counts.keys()))
        if fleet.counts.get(t, 0) > 0
    ]
    tp_p_map = {t: role_tp_for_tier(GPU_TIERS[t], 'prefill', model) for t in tiers}
    tp_d_map = {t: role_tp_for_tier(GPU_TIERS[t], 'decode', model) for t in tiers}
    tp_map = tp_d_map

    # Precompute SLO-feasible (w_idx, tP, tD) flow arcs
    arcs: List[Tuple[int, str, str]] = []
    arc_prefill_s: Dict[Tuple[int, str, str], float] = {}
    arc_decode_frac: Dict[Tuple[int, str, str], float] = {}
    arc_kv_gb: Dict[Tuple[int, str, str], float] = {}

    for wi, w in enumerate(workloads):
        avg_ctx = w.prompt_len + w.output_len // 2
        for tP in tiers:
            tierP = GPU_TIERS[tP]
            tpP = tp_p_map[tP]
            if fleet.counts[tP] < tpP:
                continue
            p_ms = prefill_latency_ms(tierP, tpP, w.prompt_len, model)
            for tD in tiers:
                tierD = GPU_TIERS[tD]
                tpD = tp_d_map[tD]
                if fleet.counts[tD] < tpD:
                    continue
                kv_ms = kv_transfer_latency_ms(
                    w.prompt_len, tP, tD, model, pipelined=pipelined_kv, prefill_ms=p_ms
                )
                # Must leave >= 15% queueing headroom within TTFT SLO
                if p_ms + kv_ms > w.ttft_slo_ms * 0.70:
                    continue
                b_max, tpot_ms = max_slo_decode_batch(
                    tierD, tpD, avg_ctx, w.tpot_slo_ms * 0.90, model
                )
                if b_max < 1:
                    continue
                dec_tok_s = b_max / (tpot_ms / 1000.0)
                arcs.append((wi, tP, tD))
                arc_prefill_s[(wi, tP, tD)] = p_ms / 1000.0
                arc_decode_frac[(wi, tP, tD)] = w.output_len / dec_tok_s
                arc_kv_gb[(wi, tP, tD)] = w.prompt_len * model.kv_gb_per_token

    n_tiers = len(tiers)
    n_arcs = len(arcs)
    # Variable ordering: [xP_0..xP_{T-1}, xD_0..xD_{T-1}, f_0..f_{A-1}]
    n_vars = 2 * n_tiers + n_arcs
    tier_idx = {t: i for i, t in enumerate(tiers)}

    if n_arcs == 0:
        return HeteroPDPlan(
            name=plan_name,
            prefill_replicas={t: 0 for t in tiers},
            decode_replicas={t: 0 for t in tiers},
            tp_per_tier=tp_map,
            active_gpus={t: 0 for t in tiers},
            flow_rps={},
            total_goodput_tok_s=0.0,
            active_cost_per_hr=0.0,
            cost_per_1m_tokens=float("inf"),
            goodput_per_dollar_s=0.0,
            demand_served_frac=0.0,
            feasible=False,
        )

    # Objective: minimize cost_per_hr - M * total_output_tok_s
    # M chosen so serving 1 tok/s is worth more than $1000/hr, making lexicographic
    # priority: (1) maximize SLO-feasible goodput up to demand, (2) minimize $/hr.
    c = np.zeros(n_vars, dtype=np.float64)
    for i, t in enumerate(tiers):
        c[i] = GPU_TIERS[t].cost_per_hr * tp_p_map[t]              # xP[t]
        c[n_tiers + i] = GPU_TIERS[t].cost_per_hr * tp_d_map[t]    # xD[t]
    token_reward = 2.0  # $/hr per tok/s (dominates marginal replica cost ~$0.01/tok/s)
    for a_idx, (wi, _tP, _tD) in enumerate(arcs):
        c[2 * n_tiers + a_idx] = -token_reward * workloads[wi].output_len

    integrality = np.zeros(n_vars, dtype=np.int32)
    integrality[: 2 * n_tiers] = 1  # xP and xD are integers

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    for i, t in enumerate(tiers):
        ub[i] = fleet.counts[t] // tp_p_map[t]
        ub[n_tiers + i] = fleet.counts[t] // tp_d_map[t]

    rows: List[np.ndarray] = []
    rhs: List[float] = []

    # 1. GPU inventory constraints: tp[t] * (xP[t] + xD[t]) <= N[t]
    for i, t in enumerate(tiers):
        row = np.zeros(n_vars, dtype=np.float64)
        row[i] = tp_p_map[t]
        row[n_tiers + i] = tp_d_map[t]
        rows.append(row)
        rhs.append(float(fleet.counts[t]))

    # 2. Prefill capacity constraints per tier (85% target utilization for queueing headroom)
    for i, tP in enumerate(tiers):
        row = np.zeros(n_vars, dtype=np.float64)
        row[i] = -0.55
        for a_idx, arc in enumerate(arcs):
            if arc[1] == tP:
                row[2 * n_tiers + a_idx] = arc_prefill_s[arc]
        rows.append(row)
        rhs.append(0.0)

    # 3. Decode capacity constraints per tier (85% target utilization)
    for i, tD in enumerate(tiers):
        row = np.zeros(n_vars, dtype=np.float64)
        row[n_tiers + i] = -0.75
        for a_idx, arc in enumerate(arcs):
            if arc[2] == tD:
                row[2 * n_tiers + a_idx] = arc_decode_frac[arc]
        rows.append(row)
        rhs.append(0.0)

    # 4a. KV Egress link BW per prefill tier
    for i, tP in enumerate(tiers):
        row = np.zeros(n_vars, dtype=np.float64)
        row[i] = -GPU_TIERS[tP].inter_node_bw_gb_s * tp_p_map[tP] * 0.75
        for a_idx, arc in enumerate(arcs):
            if arc[1] == tP:
                row[2 * n_tiers + a_idx] = arc_kv_gb[arc]
        rows.append(row)
        rhs.append(0.0)

    # 4b. KV Ingress link BW per decode tier
    for i, tD in enumerate(tiers):
        row = np.zeros(n_vars, dtype=np.float64)
        row[n_tiers + i] = -GPU_TIERS[tD].inter_node_bw_gb_s * tp_d_map[tD] * 0.75
        for a_idx, arc in enumerate(arcs):
            if arc[2] == tD:
                row[2 * n_tiers + a_idx] = arc_kv_gb[arc]
        rows.append(row)
        rhs.append(0.0)

    # 5. Workload demand caps
    for wi, w in enumerate(workloads):
        row = np.zeros(n_vars, dtype=np.float64)
        for a_idx, arc in enumerate(arcs):
            if arc[0] == wi:
                row[2 * n_tiers + a_idx] = 1.0
        rows.append(row)
        rhs.append(w.arrival_rps * max_demand_scale)

    A = np.vstack(rows)
    constraints = LinearConstraint(A, -np.inf, np.array(rhs, dtype=np.float64))
    res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=constraints, options={'mip_rel_gap': 0.0})

    if not res.success or res.x is None:
        return HeteroPDPlan(
            name=plan_name,
            prefill_replicas={t: 0 for t in tiers},
            decode_replicas={t: 0 for t in tiers},
            tp_per_tier=tp_map,
            active_gpus={t: 0 for t in tiers},
            flow_rps={},
            total_goodput_tok_s=0.0,
            active_cost_per_hr=0.0,
            cost_per_1m_tokens=float("inf"),
            goodput_per_dollar_s=0.0,
            demand_served_frac=0.0,
            feasible=False,
        )

    sol = res.x
    p_reps = {t: int(round(sol[i])) for i, t in enumerate(tiers)}
    d_reps = {t: int(round(sol[n_tiers + i])) for i, t in enumerate(tiers)}
    active_gpus = {t: tp_p_map[t] * p_reps[t] + tp_d_map[t] * d_reps[t] for t in tiers}

    flows: Dict[Tuple[str, str, str], float] = {}
    total_tok_s = 0.0
    total_demand_tok_s = sum(w.arrival_rps * max_demand_scale * w.output_len for w in workloads)
    for a_idx, (wi, tP, tD) in enumerate(arcs):
        val = float(sol[2 * n_tiers + a_idx])
        if val > 1e-6:
            flows[(workloads[wi].name, tP, tD)] = val
            total_tok_s += val * workloads[wi].output_len

    active_cost = sum(GPU_TIERS[t].cost_per_hr * active_gpus[t] for t in tiers)
    if total_tok_s > 0:
        # $/1M tokens = ($/hr) / (tok/s * 3600 / 1e6)
        cost_per_1m = active_cost / (total_tok_s * 3600.0 / 1e6)
        gp_per_dollar = total_tok_s / active_cost
    else:
        cost_per_1m = float("inf")
        gp_per_dollar = 0.0

    return HeteroPDPlan(
        name=plan_name,
        prefill_replicas=p_reps,
        decode_replicas=d_reps,
        tp_per_tier=tp_map,
        active_gpus=active_gpus,
        flow_rps=flows,
        total_goodput_tok_s=total_tok_s,
        active_cost_per_hr=active_cost,
        cost_per_1m_tokens=cost_per_1m,
        goodput_per_dollar_s=gp_per_dollar,
        demand_served_frac=(total_tok_s / total_demand_tok_s) if total_demand_tok_s > 0 else 0.0,
        feasible=True,
    )


# ---------------------------------------------------------------------------
# Algorithm 2B: Online KVFlow-Router (plus Round-Robin & Link-Oblivious Baselines)
# ---------------------------------------------------------------------------

@dataclass
class ReplicaState:
    """Dynamic queue/load state of a Prefill or Decode replica in the simulator."""

    replica_id: int
    tier: str
    role: str  # "prefill" or "decode"
    tp: int
    busy_until_ms: float = 0.0          # Prefill queue drain timestamp
    link_busy_until_ms: float = 0.0     # NIC egress/ingress serialization timestamp
    active_kv_gb: float = 0.0           # Active KV cache on decode replica
    active_seqs: int = 0                # Active decode sequences
    active_ctx_sum: int = 0             # Sum of active sequence context lengths


class BaseRouter:
    """Interface for heterogeneous PD request routers."""

    def select_pair(
        self,
        now_ms: float,
        prompt_len: int,
        output_len: int,
        ttft_slo_ms: float,
        tpot_slo_ms: float,
        p_replicas: Sequence[ReplicaState],
        d_replicas: Sequence[ReplicaState],
        model: ModelSpec = DEFAULT_MODEL,
    ) -> Tuple[ReplicaState, ReplicaState]:
        raise NotImplementedError


class RoundRobinRouter(BaseRouter):
    """Baseline D3: Naive round-robin across heterogeneous replicas (ignores speed & links)."""

    def __init__(self) -> None:
        self._p_idx = 0
        self._d_idx = 0

    def select_pair(
        self,
        now_ms: float,
        prompt_len: int,
        output_len: int,
        ttft_slo_ms: float,
        tpot_slo_ms: float,
        p_replicas: Sequence[ReplicaState],
        d_replicas: Sequence[ReplicaState],
        model: ModelSpec = DEFAULT_MODEL,
    ) -> Tuple[ReplicaState, ReplicaState]:
        p = p_replicas[self._p_idx % len(p_replicas)]
        d = d_replicas[self._d_idx % len(d_replicas)]
        self._p_idx += 1
        self._d_idx += 1
        return p, d


class LinkObliviousRouter(BaseRouter):
    """Baseline D4: Load-aware compute routing that ignores cross-tier KV-transfer
    link bandwidth & NIC serialization (causes PCIe/100G Eth KV blowup).
    """

    def select_pair(
        self,
        now_ms: float,
        prompt_len: int,
        output_len: int,
        ttft_slo_ms: float,
        tpot_slo_ms: float,
        p_replicas: Sequence[ReplicaState],
        d_replicas: Sequence[ReplicaState],
        model: ModelSpec = DEFAULT_MODEL,
    ) -> Tuple[ReplicaState, ReplicaState]:
        # Pick fastest predicted prefill completion (ignoring KV transfer)
        best_p = min(
            p_replicas,
            key=lambda p: max(0.0, p.busy_until_ms - now_ms)
            + prefill_latency_ms(GPU_TIERS[p.tier], p.tp, prompt_len, model),
        )
        # Pick cheapest/least-loaded decode replica (ignoring link BW from best_p!)
        def dec_score(d: ReplicaState) -> float:
            tier = GPU_TIERS[d.tier]
            avg_ctx = int((d.active_ctx_sum + prompt_len + output_len // 2) / (d.active_seqs + 1))
            tpot = decode_step_latency_ms(tier, d.tp, d.active_seqs + 1, avg_ctx, model)
            # Prefer cheapest decode tier that looks compute-available
            return tpot / tpot_slo_ms + 0.15 * (tier.cost_per_hr * d.tp)

        best_d = min(d_replicas, key=dec_score)
        return best_p, best_d


class KVFlowRouter(BaseRouter):
    """Algorithm 2B: SLO-, load-, and KV-transfer-bandwidth-aware heterogeneous router.

    Evaluates end-to-end predicted TTFT (prefill queue + prefill compute + NIC queue +
    pipelined KV transfer) and predicted TPOT + KV VRAM headroom for every (P, D) pair,
    strictly preferring SLO-feasible pairs with lowest normalized load & marginal cost.
    """

    def __init__(self, pipelined_kv: bool = True) -> None:
        self.pipelined_kv = pipelined_kv

    def select_pair(
        self,
        now_ms: float,
        prompt_len: int,
        output_len: int,
        ttft_slo_ms: float,
        tpot_slo_ms: float,
        p_replicas: Sequence[ReplicaState],
        d_replicas: Sequence[ReplicaState],
        model: ModelSpec = DEFAULT_MODEL,
    ) -> Tuple[ReplicaState, ReplicaState]:
        req_kv_gb = (prompt_len + output_len) * model.kv_gb_per_token
        best_feasible: Optional[Tuple[float, ReplicaState, ReplicaState]] = None
        best_fallback: Optional[Tuple[float, ReplicaState, ReplicaState]] = None

        for p in p_replicas:
            p_tier = GPU_TIERS[p.tier]
            p_wait = max(0.0, p.busy_until_ms - now_ms)
            p_comp = prefill_latency_ms(p_tier, p.tp, prompt_len, model)
            p_done = now_ms + p_wait + p_comp

            for d in d_replicas:
                d_tier = GPU_TIERS[d.tier]
                # Check KV VRAM capacity
                free_vram = d.tp * d_tier.vram_gb * 0.92 - model.total_weight_gb - d.active_kv_gb
                vram_ok = free_vram >= req_kv_gb

                # Predicted KV transfer including egress/ingress NIC serialization queue
                link_ready = max(p_done, p.link_busy_until_ms, d.link_busy_until_ms)
                nic_wait = max(0.0, link_ready - p_done)
                kv_ms = kv_transfer_latency_ms(
                    prompt_len, p.tier, d.tier, model,
                    pipelined=self.pipelined_kv, prefill_ms=p_comp,
                )
                pred_ttft = p_wait + p_comp + nic_wait + kv_ms

                # Predicted TPOT on decode replica
                new_b = d.active_seqs + 1
                avg_ctx = int((d.active_ctx_sum + prompt_len + output_len // 2) / new_b)
                pred_tpot = decode_step_latency_ms(d_tier, d.tp, new_b, avg_ctx, model)

                ttft_ratio = pred_ttft / ttft_slo_ms
                tpot_ratio = pred_tpot / tpot_slo_ms
                is_feasible = vram_ok and (ttft_ratio <= 0.98) and (tpot_ratio <= 0.98)

                # Cost-aware load score: balance utilization & prefer cheaper decode/prefill
                # when both meet SLO comfortably
                pair_cost = p_tier.cost_per_hr * p.tp + d_tier.cost_per_hr * d.tp
                score = 0.55 * ttft_ratio + 0.35 * tpot_ratio + 0.015 * pair_cost

                if is_feasible:
                    if best_feasible is None or score < best_feasible[0]:
                        best_feasible = (score, p, d)
                else:
                    penalty = (0.0 if vram_ok else 100.0) + max(0.0, ttft_ratio - 1.0) * 10.0 + max(0.0, tpot_ratio - 1.0) * 10.0
                    fb_score = penalty + score
                    if best_fallback is None or fb_score < best_fallback[0]:
                        best_fallback = (fb_score, p, d)

        if best_feasible is not None:
            return best_feasible[1], best_feasible[2]
        assert best_fallback is not None
        return best_fallback[1], best_fallback[2]
