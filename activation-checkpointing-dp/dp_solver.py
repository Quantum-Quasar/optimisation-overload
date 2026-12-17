"""Exact Operator-Level Selective Activation Checkpointing DP and baselines.

Implements:
1. Baselines:
   - No Checkpointing
   - Full Layer-Level Checkpointing (Megatron Full: keep layer boundaries x_l, recompute whole layer)
   - Uniform sqrt(N) Checkpointing (Chen et al. 2-level segment boundaries + active segment)
2. Exact Intra-Layer Treewidth-1 Chain DP over operator DAG + brute-force 2^K oracle
3. Exact Multi-Layer Selective Checkpointing DP (NumPy-vectorized Pareto-pruned exact DP across N
   layers, with automatic multi-layer super-segment fallback when M_cap < N * m(x_l) + M_layer)
   + brute-force oracle for small N-layer graphs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from hardware import HardwareSpec
from model_graph import OpNode, TransformerGraph


Objective = Literal["flops", "time"]


@dataclass(frozen=True)
class IntraLayerPolicy:
    """Single-layer operator retention policy (assuming layer input x_l is kept)."""

    kept_mask: int             # Bitmask over layer ops (bit i == 1 => keep op i's activation)
    keep_bytes: int            # Persistent bytes stored for this layer (includes x_l boundary)
    active_peak_bytes: int     # Peak HBM required during backward of this layer (includes x_l)
    recompute_flops: float     # Extra forward FLOPs recomputed during backward of this layer
    recompute_time_s: float    # Extra roofline wall-clock time (s) for recomputation
    kept_op_names: tuple[str, ...]
    recomputed_op_names: tuple[str, ...]


@dataclass(frozen=True)
class ScheduleResult:
    """Result of an activation checkpointing strategy across all N layers."""

    strategy: str
    feasible: bool
    peak_hbm_bytes: int
    hbm_cap_bytes: int | None
    recompute_flops: float
    base_flops: float
    recompute_time_s: float
    base_time_s: float
    layer_policies: tuple[IntraLayerPolicy, ...] | None = None
    notes: str = ""

    @property
    def flop_overhead_pct(self) -> float:
        return 100.0 * self.recompute_flops / self.base_flops if self.base_flops > 0 else 0.0

    @property
    def time_overhead_pct(self) -> float:
        return 100.0 * self.recompute_time_s / self.base_time_s if self.base_time_s > 0 else 0.0

    @property
    def total_step_time_s(self) -> float:
        return self.base_time_s + self.recompute_time_s


def compute_base_step_time_s(graph: TransformerGraph, hw: HardwareSpec) -> float:
    """Total forward + backward wall-clock time (s) with zero recomputation."""
    layer_fwd = sum(hw.op_time_s(op.fwd_flops, op.fwd_hbm_io_bytes) for op in graph.ops)
    layer_bwd = sum(hw.op_time_s(op.bwd_flops, op.bwd_hbm_io_bytes) for op in graph.ops)
    return graph.num_layers * (layer_fwd + layer_bwd)


def compute_layer_fwd_time_s(graph: TransformerGraph, hw: HardwareSpec) -> float:
    return sum(hw.op_time_s(op.fwd_flops, op.fwd_hbm_io_bytes) for op in graph.ops)


def compute_layer_bwd_time_s(graph: TransformerGraph, hw: HardwareSpec) -> float:
    return sum(hw.op_time_s(op.bwd_flops, op.bwd_hbm_io_bytes) for op in graph.ops)


def evaluate_intra_layer_mask(
    ops: tuple[OpNode, ...],
    layer_input_bytes: int,
    mask: int,
    hw: HardwareSpec,
) -> IntraLayerPolicy:
    """Exact analytical evaluation of an intra-layer retention bitmask."""
    keep_bytes = layer_input_bytes
    gap_bytes = 0
    active_peak = layer_input_bytes
    recomp_flops = 0.0
    recomp_time = 0.0
    kept_names: list[str] = []
    recomp_names: list[str] = []

    for i, op in enumerate(ops):
        if (mask >> i) & 1:
            gap_peak = keep_bytes + gap_bytes + op.activation_bytes
            if gap_peak > active_peak:
                active_peak = gap_peak
            keep_bytes += op.activation_bytes
            gap_bytes = 0
            kept_names.append(op.name)
        else:
            gap_bytes += op.activation_bytes
            recomp_flops += op.fwd_flops
            recomp_time += hw.op_time_s(op.fwd_flops, op.fwd_hbm_io_bytes)
            recomp_names.append(op.name)

    trailing_peak = keep_bytes + gap_bytes
    if trailing_peak > active_peak:
        active_peak = trailing_peak

    return IntraLayerPolicy(
        kept_mask=mask,
        keep_bytes=keep_bytes,
        active_peak_bytes=active_peak,
        recompute_flops=recomp_flops,
        recompute_time_s=recomp_time,
        kept_op_names=tuple(kept_names),
        recomputed_op_names=tuple(recomp_names),
    )


def _pareto_prune_policies(
    policies: list[IntraLayerPolicy],
    objective: Objective,
) -> list[IntraLayerPolicy]:
    """Prune strictly dominated intra-layer policies."""
    cost_fn = (lambda p: p.recompute_flops) if objective == "flops" else (lambda p: p.recompute_time_s)
    ordered = sorted(policies, key=lambda p: (p.keep_bytes, p.active_peak_bytes, cost_fn(p), p.kept_mask))
    pareto: list[IntraLayerPolicy] = []
    for cand in ordered:
        c_cost = cost_fn(cand)
        dominated = False
        for existing in pareto:
            if existing.active_peak_bytes <= cand.active_peak_bytes and cost_fn(existing) <= c_cost + 1e-15:
                dominated = True
                break
        if not dominated:
            pareto.append(cand)
    return pareto


def solve_intra_layer_dp(
    graph: TransformerGraph,
    hw: HardwareSpec,
    objective: Objective = "flops",
) -> list[IntraLayerPolicy]:
    """Exact Treewidth-1 Chain DP over a single Transformer layer's operators."""
    ops = graph.ops
    x_bytes = graph.layer_input_bytes
    op_costs = [
        op.fwd_flops if objective == "flops" else hw.op_time_s(op.fwd_flops, op.fwd_hbm_io_bytes)
        for op in ops
    ]

    states: dict[tuple[int, int, int], tuple[float, int]] = {
        (x_bytes, 0, x_bytes): (0.0, 0)
    }

    for i, op in enumerate(ops):
        m_i = op.activation_bytes
        c_i = op_costs[i]
        bit = 1 << i
        next_states: dict[tuple[int, int, int], tuple[float, int]] = {}

        for (keep_b, gap_b, peak_b), (cost, mask) in states.items():
            # Branch 1: KEEP op i
            k1 = keep_b + m_i
            p1 = max(peak_b, keep_b + gap_b + m_i)
            key1 = (k1, 0, p1)
            prev1 = next_states.get(key1)
            if prev1 is None or cost < prev1[0]:
                next_states[key1] = (cost, mask | bit)

            # Branch 2: DISCARD op i (recompute in backward)
            g2 = gap_b + m_i
            key2 = (keep_b, g2, peak_b)
            c2 = cost + c_i
            prev2 = next_states.get(key2)
            if prev2 is None or c2 < prev2[0]:
                next_states[key2] = (c2, mask)

        by_gap: dict[int, list[tuple[int, int, float, int]]] = {}
        for (k_b, g_b, p_b), (c, m) in next_states.items():
            by_gap.setdefault(g_b, []).append((k_b, p_b, c, m))

        pruned: dict[tuple[int, int, int], tuple[float, int]] = {}
        for g_b, items in by_gap.items():
            items.sort(key=lambda t: (t[0], t[1], t[2]))
            kept_in_bucket: list[tuple[int, int, float, int]] = []
            for k_b, p_b, c, m in items:
                dom = False
                for ek, ep, ec, _ in kept_in_bucket:
                    if ep <= p_b and ec <= c + 1e-15:
                        dom = True
                        break
                if not dom:
                    kept_in_bucket.append((k_b, p_b, c, m))
                    pruned[(k_b, g_b, p_b)] = (c, m)
        states = pruned

    final_by_key: dict[tuple[int, int], tuple[float, int]] = {}
    for (k_b, g_b, p_b), (cost, mask) in states.items():
        final_peak = max(p_b, k_b + g_b)
        key = (k_b, final_peak)
        prev = final_by_key.get(key)
        if prev is None or cost < prev[0]:
            final_by_key[key] = (cost, mask)

    policies = [
        evaluate_intra_layer_mask(ops, x_bytes, mask, hw)
        for (_, _), (_, mask) in final_by_key.items()
    ]
    return _pareto_prune_policies(policies, objective)


def solve_intra_layer_bruteforce(
    graph: TransformerGraph,
    hw: HardwareSpec,
    objective: Objective = "flops",
) -> list[IntraLayerPolicy]:
    """Exact 2^K brute-force enumeration oracle for intra-layer selective checkpointing."""
    ops = graph.ops
    K = len(ops)
    if K > 16:
        raise ValueError(f"Brute force limited to K <= 16 ops (got K={K})")
    all_policies = [
        evaluate_intra_layer_mask(ops, graph.layer_input_bytes, mask, hw)
        for mask in range(1 << K)
    ]
    return _pareto_prune_policies(all_policies, objective)


def solve_no_checkpoint(graph: TransformerGraph, hw: HardwareSpec) -> ScheduleResult:
    """Baseline (a): Keep all activations in HBM; zero recomputation."""
    base_time = compute_base_step_time_s(graph, hw)
    full_mask = (1 << len(graph.ops)) - 1
    pol = evaluate_intra_layer_mask(graph.ops, graph.layer_input_bytes, full_mask, hw)
    peak = graph.total_activation_bytes
    return ScheduleResult(
        strategy="no_checkpoint",
        feasible=True,
        peak_hbm_bytes=peak,
        hbm_cap_bytes=None,
        recompute_flops=0.0,
        base_flops=graph.total_base_flops,
        recompute_time_s=0.0,
        base_time_s=base_time,
        layer_policies=tuple([pol] * graph.num_layers),
        notes="Stores all operator activations across all N layers.",
    )


def solve_full_layer_checkpoint(
    graph: TransformerGraph,
    hw: HardwareSpec,
    hbm_cap_bytes: int | None = None,
) -> ScheduleResult:
    """Baseline (b): Megatron / Chen full layer-level checkpointing."""
    base_time = compute_base_step_time_s(graph, hw)
    recomp_flops = graph.num_layers * graph.per_layer_fwd_flops
    recomp_time = graph.num_layers * compute_layer_fwd_time_s(graph, hw)
    peak = graph.num_layers * graph.layer_input_bytes + graph.per_layer_activation_bytes
    feasible = True if hbm_cap_bytes is None else (peak <= hbm_cap_bytes)
    pol = evaluate_intra_layer_mask(graph.ops, graph.layer_input_bytes, 0, hw)
    return ScheduleResult(
        strategy="full_layer_checkpoint",
        feasible=feasible,
        peak_hbm_bytes=peak,
        hbm_cap_bytes=hbm_cap_bytes,
        recompute_flops=recomp_flops,
        base_flops=graph.total_base_flops,
        recompute_time_s=recomp_time,
        base_time_s=base_time,
        layer_policies=tuple([pol] * graph.num_layers),
        notes="Keeps N layer boundaries; recomputes 100% of every layer in backward.",
    )


def solve_sqrt_n_checkpoint(
    graph: TransformerGraph,
    hw: HardwareSpec,
    hbm_cap_bytes: int | None = None,
) -> ScheduleResult:
    """Baseline (c): Uniform sqrt(N) two-level checkpointing (Chen et al.)."""
    N = graph.num_layers
    k = max(1, math.isqrt(N))
    if k * k < N:
        k += 1
    num_segments = math.ceil(N / k)
    base_time = compute_base_step_time_s(graph, hw)

    peak = (num_segments + k) * graph.layer_input_bytes + graph.per_layer_activation_bytes
    recomp_layers = 2 * N - num_segments
    recomp_flops = recomp_layers * graph.per_layer_fwd_flops
    recomp_time = recomp_layers * compute_layer_fwd_time_s(graph, hw)
    feasible = True if hbm_cap_bytes is None else (peak <= hbm_cap_bytes)
    return ScheduleResult(
        strategy="sqrt_n_checkpoint",
        feasible=feasible,
        peak_hbm_bytes=peak,
        hbm_cap_bytes=hbm_cap_bytes,
        recompute_flops=recomp_flops,
        base_flops=graph.total_base_flops,
        recompute_time_s=recomp_time,
        base_time_s=base_time,
        layer_policies=None,
        notes=f"2-level uniform sqrt(N) checkpointing (k={k}, segments={num_segments}).",
    )


def pareto_step_numpy(
    prev_res: np.ndarray,
    prev_cost: np.ndarray,
    pol_keep: np.ndarray,
    pol_req: np.ndarray,
    pol_cost: np.ndarray,
    cap_bytes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy-vectorized Pareto-pruned DP transition for one layer.

    Computes all feasible (s_idx, p_idx) pairs where prev_res[s] + pol_req[p] <= cap_bytes,
    sorts by (new_res asc, new_cost asc), and retains the exact strictly-decreasing-cost
    Pareto frontier using vectorized `np.minimum.accumulate`.
    """
    # Broadcast (S, P)
    feas = (prev_res[:, None] + pol_req[None, :]) <= cap_bytes
    s_idx, p_idx = np.nonzero(feas)
    if s_idx.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_i, empty_i

    new_res = prev_res[s_idx] + pol_keep[p_idx]
    new_cost = prev_cost[s_idx] + pol_cost[p_idx]

    # Sort lexicographically by (new_res, new_cost)
    order = np.lexsort((new_cost, new_res))
    new_res = new_res[order]
    new_cost = new_cost[order]
    s_idx = s_idx[order]
    p_idx = p_idx[order]

    # Exact Pareto filter: keep indices where new_cost is strictly smaller than all prior costs
    running_min = np.minimum.accumulate(new_cost)
    keep_mask = np.empty(new_cost.size, dtype=bool)
    keep_mask[0] = True
    if new_cost.size > 1:
        keep_mask[1:] = new_cost[1:] < (running_min[:-1] - 1e-15)

    return new_res[keep_mask], new_cost[keep_mask], s_idx[keep_mask], p_idx[keep_mask]


def solve_multi_layer_dp(
    graph: TransformerGraph,
    hw: HardwareSpec,
    hbm_cap_bytes: int,
    objective: Objective = "flops",
    allow_supersegments: bool = True,
) -> ScheduleResult:
    """Exact Multi-Layer Operator-Level Selective Activation Checkpointing DP.

    100% exact (zero discretization error), accelerated via NumPy vectorized Pareto pruning.
    """
    N = graph.num_layers
    base_time = compute_base_step_time_s(graph, hw)
    pareto_policies = solve_intra_layer_dp(graph, hw, objective=objective)
    cost_fn = (lambda p: p.recompute_flops) if objective == "flops" else (lambda p: p.recompute_time_s)

    pol_keep = np.array([p.keep_bytes for p in pareto_policies], dtype=np.int64)
    pol_req = np.array([p.active_peak_bytes for p in pareto_policies], dtype=np.int64)
    pol_cost = np.array([cost_fn(p) for p in pareto_policies], dtype=np.float64)

    cur_res = np.array([0], dtype=np.int64)
    cur_cost = np.array([0.0], dtype=np.float64)
    backpointers: list[tuple[np.ndarray, np.ndarray]] = []

    for _ in range(N):
        nxt_res, nxt_cost, parent_idx, pol_idx = pareto_step_numpy(
            cur_res, cur_cost, pol_keep, pol_req, pol_cost, hbm_cap_bytes
        )
        if nxt_res.size == 0:
            if allow_supersegments:
                return _solve_supersegment_fallback(graph, hw, hbm_cap_bytes, objective)
            return ScheduleResult(
                strategy="selective_dp",
                feasible=False,
                peak_hbm_bytes=N * graph.layer_input_bytes + graph.per_layer_activation_bytes,
                hbm_cap_bytes=hbm_cap_bytes,
                recompute_flops=float("inf"),
                base_flops=graph.total_base_flops,
                recompute_time_s=float("inf"),
                base_time_s=base_time,
                notes="Infeasible under hbm_cap_bytes without multi-layer super-segments.",
            )
        cur_res, cur_cost = nxt_res, nxt_cost
        backpointers.append((parent_idx, pol_idx))

    # Minimum cost state is the last entry of the strictly-decreasing-cost Pareto frontier
    cur_idx = int(cur_cost.size - 1)
    chosen_indices: list[int] = []
    for layer_idx in range(N - 1, -1, -1):
        parent_arr, pol_arr = backpointers[layer_idx]
        chosen_indices.append(int(pol_arr[cur_idx]))
        cur_idx = int(parent_arr[cur_idx])
    chosen_indices.reverse()

    chosen_policies = tuple(pareto_policies[i] for i in chosen_indices)
    res = 0
    peak = 0
    total_recomp_flops = 0.0
    total_recomp_time = 0.0
    for pol in chosen_policies:
        if res + pol.active_peak_bytes > peak:
            peak = res + pol.active_peak_bytes
        res += pol.keep_bytes
        if res > peak:
            peak = res
        total_recomp_flops += pol.recompute_flops
        total_recomp_time += pol.recompute_time_s

    return ScheduleResult(
        strategy="selective_dp",
        feasible=True,
        peak_hbm_bytes=peak,
        hbm_cap_bytes=hbm_cap_bytes,
        recompute_flops=total_recomp_flops,
        base_flops=graph.total_base_flops,
        recompute_time_s=total_recomp_time,
        base_time_s=base_time,
        layer_policies=chosen_policies,
        notes=f"Exact Pareto-pruned multi-layer selective DP ({len(pareto_policies)} intra-layer Pareto policies).",
    )


def _solve_supersegment_fallback(
    graph: TransformerGraph,
    hw: HardwareSpec,
    hbm_cap_bytes: int,
    objective: Objective,
) -> ScheduleResult:
    """Optimal 2-level super-segment checkpointing when M_cap < N * x_bytes + full_layer_act."""
    N = graph.num_layers
    base_time = compute_base_step_time_s(graph, hw)
    best_res: ScheduleResult | None = None

    for k in range(2, N + 1):
        num_seg = math.ceil(N / k)
        peak = (num_seg + k) * graph.layer_input_bytes + graph.per_layer_activation_bytes
        if peak <= hbm_cap_bytes:
            recomp_layers = 2 * N - num_seg
            recomp_flops = recomp_layers * graph.per_layer_fwd_flops
            recomp_time = recomp_layers * compute_layer_fwd_time_s(graph, hw)
            cand = ScheduleResult(
                strategy="selective_dp_supersegment",
                feasible=True,
                peak_hbm_bytes=peak,
                hbm_cap_bytes=hbm_cap_bytes,
                recompute_flops=recomp_flops,
                base_flops=graph.total_base_flops,
                recompute_time_s=recomp_time,
                base_time_s=base_time,
                notes=f"Optimal 2-level super-segment fallback (k={k}, segments={num_seg}).",
            )
            if best_res is None:
                best_res = cand
            else:
                c_new = cand.recompute_flops if objective == "flops" else cand.recompute_time_s
                c_old = best_res.recompute_flops if objective == "flops" else best_res.recompute_time_s
                if c_new < c_old:
                    best_res = cand

    if best_res is not None:
        return best_res

    min_possible_k = max(1, math.isqrt(N))
    min_peak = (math.ceil(N / min_possible_k) + min_possible_k) * graph.layer_input_bytes + graph.per_layer_activation_bytes
    return ScheduleResult(
        strategy="selective_dp",
        feasible=False,
        peak_hbm_bytes=min_peak,
        hbm_cap_bytes=hbm_cap_bytes,
        recompute_flops=float("inf"),
        base_flops=graph.total_base_flops,
        recompute_time_s=float("inf"),
        base_time_s=base_time,
        notes="Infeasible even under optimal 2-level super-segment checkpointing (need CPU offload or TP/CP).",
    )


def solve_multi_layer_bruteforce(
    graph: TransformerGraph,
    hw: HardwareSpec,
    hbm_cap_bytes: int,
    objective: Objective = "flops",
) -> ScheduleResult:
    """Exact brute-force enumeration oracle over all (2^K)^N schedules for small N-layer graphs."""
    N = graph.num_layers
    K = len(graph.ops)
    total_states = (1 << K) ** N
    if total_states > 200_000:
        raise ValueError(f"Brute-force state space too large: (2^{K})^{N} = {total_states}")

    base_time = compute_base_step_time_s(graph, hw)
    all_single = [
        evaluate_intra_layer_mask(graph.ops, graph.layer_input_bytes, m, hw)
        for m in range(1 << K)
    ]
    cost_fn = (lambda p: p.recompute_flops) if objective == "flops" else (lambda p: p.recompute_time_s)

    best_cost = float("inf")
    best_tuple: tuple[IntraLayerPolicy, ...] | None = None
    best_peak = 0

    def _dfs(layer_idx: int, res_b: int, peak_b: int, acc_cost: float, chosen: list[IntraLayerPolicy]) -> None:
        nonlocal best_cost, best_tuple, best_peak
        if acc_cost >= best_cost:
            return
        if layer_idx == N:
            best_cost = acc_cost
            best_tuple = tuple(chosen)
            best_peak = peak_b
            return
        for pol in all_single:
            p_now = max(peak_b, res_b + pol.active_peak_bytes, res_b + pol.keep_bytes)
            if p_now <= hbm_cap_bytes:
                chosen.append(pol)
                _dfs(layer_idx + 1, res_b + pol.keep_bytes, p_now, acc_cost + cost_fn(pol), chosen)
                chosen.pop()

    _dfs(0, 0, 0, 0.0, [])
    if best_tuple is None:
        return ScheduleResult(
            strategy="bruteforce_oracle",
            feasible=False,
            peak_hbm_bytes=0,
            hbm_cap_bytes=hbm_cap_bytes,
            recompute_flops=float("inf"),
            base_flops=graph.total_base_flops,
            recompute_time_s=float("inf"),
            base_time_s=base_time,
        )

    return ScheduleResult(
        strategy="bruteforce_oracle",
        feasible=True,
        peak_hbm_bytes=best_peak,
        hbm_cap_bytes=hbm_cap_bytes,
        recompute_flops=sum(p.recompute_flops for p in best_tuple),
        base_flops=graph.total_base_flops,
        recompute_time_s=sum(p.recompute_time_s for p in best_tuple),
        base_time_s=base_time,
        layer_policies=best_tuple,
    )
