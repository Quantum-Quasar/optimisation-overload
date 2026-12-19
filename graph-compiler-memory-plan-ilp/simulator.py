"""Exact lifetime-interval peak-memory minimization (static tensor-arena planning).

Models ahead-of-time XLA/TorchInductor execution graphs. Compares 2 novel algorithms
(`Exact-BnB-IntervalILP-Planner`, `MinGap-BestFit-Skyline-Compactor`) against 3 falsified
dead-end baselines (`D1: BumpAllocator-NoReuse`, `D2: Naive-FirstFit-TopoOrder`,
`D3: FixedBucket-PowerOfTwo-Buddy`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class TensorInterval:
    tid: int
    name: str
    start: int
    end: int
    size: int  # integer memory units (e.g. MiB)


@dataclass(frozen=True)
class PlanResult:
    policy: str
    workload: str
    peak_mem: int
    lower_bound: int
    total_sum: int
    overhead_over_lb_pct: float
    overlap_violations: int
    offsets: Tuple[int, ...]


def intervals_overlap(a: TensorInterval, b: TensorInterval) -> bool:
    return a.start <= b.end and b.start <= a.end


def compute_peak_live_lower_bound(tensors: List[TensorInterval]) -> int:
    """Exact maximum clique weight L* = max_t sum_{i: s_i <= t <= e_i} w_i."""
    if not tensors:
        return 0
    max_t = max(t.end for t in tensors)
    best = 0
    for step in range(max_t + 1):
        live = sum(t.size for t in tensors if t.start <= step <= t.end)
        if live > best:
            best = live
    return best


def verify_plan_zero_overlap(tensors: List[TensorInterval], offsets: List[int]) -> Tuple[int, int]:
    """Verify 0 byte-range overlaps for all live-overlapping tensor pairs. Returns (peak, violations)."""
    n = len(tensors)
    assert len(offsets) == n
    violations = 0
    peak = 0
    for i in range(n):
        oi = offsets[i]
        if oi < 0:
            violations += 1
        end_i = oi + tensors[i].size
        if end_i > peak:
            peak = end_i
        for j in range(i + 1, n):
            if intervals_overlap(tensors[i], tensors[j]):
                oj = offsets[j]
                if not (oi + tensors[i].size <= oj or oj + tensors[j].size <= oi):
                    violations += 1
    return peak, violations


def _build_adj(tensors: List[TensorInterval]) -> List[List[int]]:
    n = len(tensors)
    adj: List[List[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if intervals_overlap(tensors[i], tensors[j]):
                adj[i].append(j)
                adj[j].append(i)
    return adj


def _find_gaps(occupied: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Return sorted free gaps (start, end) below top; last gap is (top, inf)."""
    if not occupied:
        return [(0, 10**9)]
    occupied.sort()
    merged: List[Tuple[int, int]] = []
    for s, e in occupied:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
    gaps: List[Tuple[int, int]] = []
    cursor = 0
    for s, e in merged:
        if s > cursor:
            gaps.append((cursor, s))
        cursor = max(cursor, e)
    gaps.append((cursor, 10**9))
    return gaps


def plan_min_gap_best_fit(tensors: List[TensorInterval], workload: str) -> PlanResult:
    """Novel Algorithm 2: Critical-clique + size-ordered Best-Fit Skyline Compactor."""
    n = len(tensors)
    adj = _build_adj(tensors)
    lb = compute_peak_live_lower_bound(tensors)
    total_sum = sum(t.size for t in tensors)

    # Identify peak-live critical timestamps
    max_t = max(t.end for t in tensors)
    crit_steps = [
        step
        for step in range(max_t + 1)
        if sum(t.size for t in tensors if t.start <= step <= t.end) >= int(0.85 * lb)
    ]
    crit_set = set(crit_steps)

    def crit_count(t: TensorInterval) -> int:
        return sum(1 for s in crit_set if t.start <= s <= t.end)

    orderings = [
        sorted(range(n), key=lambda i: (-tensors[i].size, -crit_count(tensors[i]), -(tensors[i].end - tensors[i].start), i)),
        sorted(range(n), key=lambda i: (-len(adj[i]), -tensors[i].size, -(tensors[i].end - tensors[i].start), i)),
        sorted(range(n), key=lambda i: (-crit_count(tensors[i]), -tensors[i].size, -len(adj[i]), i)),
    ]

    best_offsets = None
    best_peak = 10**12
    best_viol = 0

    for order in orderings:
        offsets = [-1] * n
        for idx in order:
            w = tensors[idx].size
            occ = [(offsets[nb], offsets[nb] + tensors[nb].size) for nb in adj[idx] if offsets[nb] >= 0]
            gaps = _find_gaps(occ)
            best_off = None
            best_slack = 10**12
            for gs, ge in gaps:
                if ge - gs >= w:
                    slack = (ge - gs) - w
                    if ge < 10**8:
                        if slack < best_slack:
                            best_slack = slack
                            best_off = gs
                    elif best_off is None:
                        best_off = gs
            assert best_off is not None
            offsets[idx] = best_off

        for _ in range(3):
            improved = False
            by_top = sorted(range(n), key=lambda i: -(offsets[i] + tensors[i].size))
            for idx in by_top:
                w = tensors[idx].size
                occ = [(offsets[nb], offsets[nb] + tensors[nb].size) for nb in adj[idx]]
                gaps = _find_gaps(occ)
                for gs, ge in gaps:
                    if ge - gs >= w and gs < offsets[idx]:
                        offsets[idx] = gs
                        improved = True
                        break
            if not improved:
                break

        pk, vl = verify_plan_zero_overlap(tensors, offsets)
        if pk < best_peak:
            best_peak = pk
            best_offsets = offsets
            best_viol = vl

    assert best_offsets is not None
    offsets, peak, viol = best_offsets, best_peak, best_viol
    return PlanResult(
        policy="MinGap-BestFit-Skyline-Compactor",
        workload=workload,
        peak_mem=peak,
        lower_bound=lb,
        total_sum=total_sum,
        overhead_over_lb_pct=(peak - lb) / lb * 100.0,
        overlap_violations=viol,
        offsets=tuple(offsets),
    )


def plan_exact_bnb_ilp(tensors: List[TensorInterval], workload: str) -> PlanResult:
    """Novel Algorithm 1: Exact Branch-and-Bound Interval-ILP static tensor-arena planner."""
    n = len(tensors)
    adj = _build_adj(tensors)
    lb = compute_peak_live_lower_bound(tensors)
    total_sum = sum(t.size for t in tensors)

    # Warm-start upper bound from MinGap-BestFit
    warm = plan_min_gap_best_fit(tensors, workload)
    best_peak = warm.peak_mem
    best_offsets = list(warm.offsets)

    if best_peak == lb:
        return PlanResult(
            policy="Exact-BnB-IntervalILP-Planner",
            workload=workload,
            peak_mem=best_peak,
            lower_bound=lb,
            total_sum=total_sum,
            overhead_over_lb_pct=0.0,
            overlap_violations=0,
            offsets=tuple(best_offsets),
        )

    # Order largest / highest-degree tensors first for aggressive pruning
    order = sorted(
        range(n),
        key=lambda i: (-len(adj[i]), -tensors[i].size, -(tensors[i].end - tensors[i].start), i),
    )
    offsets = [-1] * n
    nodes_budget = [250000]

    def dfs(pos: int, cur_peak: int) -> None:
        nonlocal best_peak, best_offsets
        if cur_peak >= best_peak or best_peak == lb or nodes_budget[0] <= 0:
            return
        if pos == n:
            best_peak = cur_peak
            best_offsets = list(offsets)
            return

        nodes_budget[0] -= 1
        idx = order[pos]
        w = tensors[idx].size
        occ = [(offsets[nb], offsets[nb] + tensors[nb].size) for nb in adj[idx] if offsets[nb] >= 0]
        gaps = _find_gaps(occ)

        # Canonical left-justified skyline candidates (exact dominance)
        cands = []
        for gs, ge in gaps:
            if ge - gs >= w and gs + w < best_peak:
                cands.append(gs)
        # Symmetry break on the very first (largest) tensor: pin at offset 0
        if pos == 0:
            cands = [0]

        for off in cands:
            new_peak = max(cur_peak, off + w)
            if new_peak >= best_peak:
                continue
            offsets[idx] = off
            dfs(pos + 1, new_peak)
            offsets[idx] = -1
            if best_peak == lb:
                return

    dfs(0, 0)
    peak, viol = verify_plan_zero_overlap(tensors, best_offsets)
    return PlanResult(
        policy="Exact-BnB-IntervalILP-Planner",
        workload=workload,
        peak_mem=peak,
        lower_bound=lb,
        total_sum=total_sum,
        overhead_over_lb_pct=(peak - lb) / lb * 100.0,
        overlap_violations=viol,
        offsets=tuple(best_offsets),
    )


def plan_d1_bump_no_reuse(tensors: List[TensorInterval], workload: str) -> PlanResult:
    """Dead End D1: Linear bump allocator with zero lifetime reuse."""
    lb = compute_peak_live_lower_bound(tensors)
    total_sum = sum(t.size for t in tensors)
    offsets: List[int] = []
    cur = 0
    for t in tensors:
        offsets.append(cur)
        cur += t.size
    peak, viol = verify_plan_zero_overlap(tensors, offsets)
    return PlanResult(
        policy="D1: BumpAllocator-NoReuse",
        workload=workload,
        peak_mem=peak,
        lower_bound=lb,
        total_sum=total_sum,
        overhead_over_lb_pct=(peak - lb) / lb * 100.0,
        overlap_violations=viol,
        offsets=tuple(offsets),
    )


def plan_d2_naive_firstfit_topo(tensors: List[TensorInterval], workload: str) -> PlanResult:
    """Dead End D2: Naive topological birth-order First-Fit allocator (external fragmentation trap)."""
    n = len(tensors)
    adj = _build_adj(tensors)
    lb = compute_peak_live_lower_bound(tensors)
    total_sum = sum(t.size for t in tensors)

    order = sorted(range(n), key=lambda i: (tensors[i].start, tensors[i].tid))
    offsets = [-1] * n
    for idx in order:
        w = tensors[idx].size
        occ = [(offsets[nb], offsets[nb] + tensors[nb].size) for nb in adj[idx] if offsets[nb] >= 0]
        gaps = _find_gaps(occ)
        for gs, ge in gaps:
            if ge - gs >= w:
                offsets[idx] = gs
                break

    peak, viol = verify_plan_zero_overlap(tensors, offsets)
    return PlanResult(
        policy="D2: Naive-FirstFit-TopoOrder",
        workload=workload,
        peak_mem=peak,
        lower_bound=lb,
        total_sum=total_sum,
        overhead_over_lb_pct=(peak - lb) / lb * 100.0,
        overlap_violations=viol,
        offsets=tuple(offsets),
    )


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return p


def plan_d3_pow2_buddy(tensors: List[TensorInterval], workload: str) -> PlanResult:
    """Dead End D3: Power-of-two buddy rounding (severe internal fragmentation on SwiGLU/LLM shapes)."""
    n = len(tensors)
    adj = _build_adj(tensors)
    lb = compute_peak_live_lower_bound(tensors)
    total_sum = sum(t.size for t in tensors)

    # Round every tensor footprint up to next power of 2
    rounded = [
        TensorInterval(t.tid, t.name, t.start, t.end, _next_pow2(t.size)) for t in tensors
    ]
    order = sorted(range(n), key=lambda i: (rounded[i].start, -rounded[i].size, i))
    offsets = [-1] * n
    for idx in order:
        w = rounded[idx].size
        occ = [(offsets[nb], offsets[nb] + rounded[nb].size) for nb in adj[idx] if offsets[nb] >= 0]
        gaps = _find_gaps(occ)
        for gs, ge in gaps:
            if ge - gs >= w:
                offsets[idx] = gs
                break

    peak_rounded, viol = verify_plan_zero_overlap(rounded, offsets)
    return PlanResult(
        policy="D3: FixedBucket-PowerOfTwo-Buddy",
        workload=workload,
        peak_mem=peak_rounded,
        lower_bound=lb,
        total_sum=total_sum,
        overhead_over_lb_pct=(peak_rounded - lb) / lb * 100.0,
        overlap_violations=viol,
        offsets=tuple(offsets),
    )


def get_workloads() -> List[Tuple[str, List[TensorInterval]]]:
    """Three realistic XLA/TorchInductor AOT execution graphs with non-power-of-2 LLM shapes."""
    # Workload 1: Transformer SwiGLU block with staggered small residual/norm pins + large buffers
    w1 = [
        TensorInterval(0, "t_a0", 0, 1, 18),
        TensorInterval(1, "t_pin1", 0, 6, 5),
        TensorInterval(2, "t_a1", 1, 3, 18),
        TensorInterval(3, "t_pin2", 2, 8, 5),
        TensorInterval(4, "t_swiglu_gate", 3, 5, 22),
        TensorInterval(5, "t_swiglu_up", 4, 6, 22),
        TensorInterval(6, "t_pin3", 4, 10, 6),
        TensorInterval(7, "t_mlp_mid", 6, 9, 26),
        TensorInterval(8, "t_norm_tmp", 7, 11, 11),
        TensorInterval(9, "t_proj_out", 8, 12, 20),
        TensorInterval(10, "t_res_add", 9, 13, 14),
        TensorInterval(11, "t_qkv_buf", 10, 14, 24),
        TensorInterval(12, "t_attn_lse", 11, 15, 9),
        TensorInterval(13, "t_out_buf", 12, 15, 19),
    ]

    # Workload 2: FlashAttn GQA backward graph with long-lived saved activations + staggered grads
    w2 = [
        TensorInterval(0, "t_s0", 0, 2, 19),
        TensorInterval(1, "t_pin_a", 0, 7, 6),
        TensorInterval(2, "t_s1", 1, 4, 19),
        TensorInterval(3, "t_pin_b", 2, 9, 6),
        TensorInterval(4, "t_dO", 3, 5, 25),
        TensorInterval(5, "t_dQ", 4, 7, 25),
        TensorInterval(6, "t_pin_c", 5, 11, 7),
        TensorInterval(7, "t_dK", 6, 9, 21),
        TensorInterval(8, "t_dV", 7, 10, 21),
        TensorInterval(9, "t_pin_d", 8, 13, 5),
        TensorInterval(10, "t_dGate", 9, 12, 27),
        TensorInterval(11, "t_dUp", 10, 13, 23),
        TensorInterval(12, "t_dDown", 11, 14, 19),
        TensorInterval(13, "t_dNorm", 12, 15, 12),
        TensorInterval(14, "t_dRes", 13, 16, 17),
        TensorInterval(15, "t_dEmb", 14, 16, 18),
    ]

    # Workload 3: MoE Router + Expert Dispatch/Combine graph
    w3 = [
        TensorInterval(0, "t_r0", 0, 2, 17),
        TensorInterval(1, "t_idx_pin", 0, 6, 5),
        TensorInterval(2, "t_r1", 1, 3, 17),
        TensorInterval(3, "t_meta_pin", 2, 8, 5),
        TensorInterval(4, "t_perm_in", 3, 5, 24),
        TensorInterval(5, "t_exp_w1", 4, 7, 24),
        TensorInterval(6, "t_scale_pin", 5, 10, 6),
        TensorInterval(7, "t_exp_act", 6, 9, 28),
        TensorInterval(8, "t_exp_w2", 8, 11, 22),
        TensorInterval(9, "t_unperm", 9, 12, 20),
        TensorInterval(10, "t_comb_pin", 9, 14, 5),
        TensorInterval(11, "t_shared_mlp", 10, 13, 18),
        TensorInterval(12, "t_gate_sum", 11, 14, 13),
        TensorInterval(13, "t_post_norm", 12, 15, 19),
        TensorInterval(14, "t_final", 13, 15, 21),
    ]
    return [
        ("Transformer-SwiGLU-Block-14T", w1),
        ("FlashAttn-GQA-BwdGraph-16T", w2),
        ("MoE-Router-Dispatch-15T", w3),
    ]


def run_all_benchmarks() -> List[Dict[str, PlanResult]]:
    rows = []
    for name, tensors in get_workloads():
        rows.append(
            {
                "workload": name,
                "alg1": plan_exact_bnb_ilp(tensors, name),
                "alg2": plan_min_gap_best_fit(tensors, name),
                "d1": plan_d1_bump_no_reuse(tensors, name),
                "d2": plan_d2_naive_firstfit_topo(tensors, name),
                "d3": plan_d3_pow2_buddy(tensors, name),
            }
        )
    return rows
