"""Pathway C: Automated Constrained F/B/W Pipeline Schedulers.

Implements two complementary constrained optimizers subject to an explicit per-rank
peak activation HBM cap M_cap:

1. `milp_auto_schedule`: Exact Mixed-Integer Linear Program (scipy.optimize.milp / HiGHS)
   using the exact FIFO activation-cap linearization:
       start(F(m, r)) >= end(W(m - K, r))  for all m >= K = floor(M_cap)
   and tightened Big-M derived from a feasible heuristic upper bound C_ub.
   Benchmarks provable optimality at small scales (P=4, M=6..8) and exposes the
   LP-relaxation scaling wall at M >= 12.

2. `beam_auto_schedule`: Scalable critical-path & multi-policy evolutionary/beam
   auto-scheduler for arbitrary P, M, heterogeneous stage times, and both V=1 (linear)
   and V=2 (V-shape) placements under strict per-rank peak activation cap M_cap.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from simulator import (
    ScheduledOp,
    SimulationResult,
    WorkloadConfig,
    simulate_rank_queues,
)


@dataclass
class MILPResult:
    """Output of the exact MILP constrained F/B/W scheduler."""
    sim_result: Optional[SimulationResult]
    solver_status: int
    solver_message: str
    is_optimal: bool
    mip_gap: float
    solve_time_sec: float
    num_binaries: int


def _compute_critical_path_remaining(config: WorkloadConfig) -> Dict[Tuple[str, int], float]:
    """Compute remaining critical-path time from each (kind, stage) to end of step."""
    num_stages = config.num_stages
    rem: Dict[Tuple[str, int], float] = {}

    def p2p(s1: int, s2: int) -> float:
        return (
            config.p2p_latency
            if config.stage_profiles[s1].rank != config.stage_profiles[s2].rank
            else 0.0
        )

    for s in range(num_stages):
        rem[("W", s)] = config.solo_duration("W", s)

    for s in range(num_stages):
        tb = config.solo_duration("B", s)
        downstream = rem[("W", s)]
        if s > 0:
            downstream = max(downstream, rem[("B", s - 1)] + p2p(s, s - 1))
        rem[("B", s)] = tb + downstream

    for s in range(num_stages - 1, -1, -1):
        tf = config.solo_duration("F", s)
        downstream = rem[("B", s)]
        if s < num_stages - 1:
            downstream = max(downstream, rem[("F", s + 1)] + p2p(s, s + 1))
        rem[("F", s)] = tf + downstream

    return rem


def _rollout_priority_policy(
    config: WorkloadConfig,
    mem_cap_units: float,
    kind_priorities: Dict[Tuple[str, int], float],
    w_wait: float,
    w_crit: float,
    w_mem: float,
    w_flush_thresh: float,
    reserve_high_chunk: int,
    allow_b_at_cap: bool,
    name: str,
) -> Optional[SimulationResult]:
    """Fast deterministic rollout of a parameterized constrained F/B/W dispatch policy."""
    pp = config.pp
    v = config.num_chunks
    m_total = config.num_microbatches
    num_stages = config.num_stages
    cap_chunks = int(math.floor(mem_cap_units * v + 1e-9))
    if cap_chunks < 1:
        return None

    rem_cp = _compute_critical_path_remaining(config)
    max_cp = max(rem_cp.values()) if rem_cp else 1.0

    rank_stages: List[List[int]] = [[] for _ in range(pp)]
    for s in range(num_stages):
        rank_stages[config.stage_profiles[s].rank].append(s)

    f_next = [0] * num_stages
    b_next = [0] * num_stages
    w_queue: List[Deque[int]] = [deque() for _ in range(num_stages)]
    in_flight = [0] * pp
    rank_free = [0.0] * pp
    done_time: Dict[Tuple[str, int, int], float] = {}
    rank_queues: List[List[ScheduledOp]] = [[] for _ in range(pp)]

    def p2p_cost(s1: int, s2: int) -> float:
        return (
            config.p2p_latency
            if config.stage_profiles[s1].rank != config.stage_profiles[s2].rank
            else 0.0
        )

    def ready_f(s: int) -> Optional[float]:
        m = f_next[s]
        if m >= m_total:
            return None
        if s == 0:
            return 0.0
        prev = ("F", m, s - 1)
        if prev not in done_time:
            return None
        return done_time[prev] + p2p_cost(s - 1, s)

    def ready_b(s: int) -> Optional[float]:
        m = b_next[s]
        if m >= m_total:
            return None
        fk = ("F", m, s)
        if fk not in done_time:
            return None
        t = done_time[fk]
        if s < num_stages - 1:
            nb = ("B", m, s + 1)
            if nb not in done_time:
                return None
            t = max(t, done_time[nb] + p2p_cost(s + 1, s))
        return t

    def ready_w(s: int) -> Optional[float]:
        if not w_queue[s]:
            return None
        return done_time[("B", w_queue[s][0], s)]

    def remaining_rank(r: int) -> int:
        return sum(
            (m_total - f_next[s]) + (m_total - b_next[s]) + len(w_queue[s])
            for s in rank_stages[r]
        )

    total_ops = 3 * m_total * num_stages
    done_ops = 0

    while done_ops < total_ops:
        best_global: Optional[Tuple[float, int, ScheduledOp]] = None

        for r in range(pp):
            if remaining_rank(r) == 0:
                continue
            rf = rank_free[r]
            stages_r = rank_stages[r]
            high_chunk_active = len(stages_r) > 1 and f_next[stages_r[-1]] < m_total

            cands: List[Tuple[float, float, ScheduledOp]] = []
            at_cap = in_flight[r] >= cap_chunks

            for idx_c, s in enumerate(stages_r):
                # B candidate
                tb = ready_b(s)
                if tb is not None and (not at_cap or allow_b_at_cap):
                    st = max(rf, tb)
                    wait = st - rf
                    cp_norm = rem_cp[("B", s)] / max_cp
                    base_p = kind_priorities.get(("B", idx_c), 0.0)
                    score = w_wait * wait + base_p - w_crit * cp_norm
                    cands.append((score, st, ScheduledOp("B", b_next[s], s)))

                # F candidate
                tf = ready_f(s)
                if tf is not None:
                    lim = cap_chunks
                    if idx_c == 0 and high_chunk_active and cap_chunks > 1:
                        lim = max(1, cap_chunks - reserve_high_chunk)
                    if in_flight[r] < lim:
                        st = max(rf, tf)
                        wait = st - rf
                        cp_norm = rem_cp[("F", s)] / max_cp
                        base_p = kind_priorities.get(("F", idx_c), 1.0)
                        mem_pen = w_mem * (in_flight[r] / max(1, cap_chunks))
                        score = w_wait * wait + base_p - w_crit * cp_norm + mem_pen
                        cands.append((score, st, ScheduledOp("F", f_next[s], s)))

                # W candidate
                tw = ready_w(s)
                if tw is not None:
                    st = max(rf, tw)
                    wait = st - rf
                    mem_ratio = in_flight[r] / max(1, cap_chunks)
                    base_p = kind_priorities.get(("W", idx_c), 2.0)
                    if at_cap:
                        base_p -= 2.0 if not allow_b_at_cap else 0.5
                    elif mem_ratio >= w_flush_thresh:
                        base_p -= 1.2
                    score = w_wait * wait + base_p
                    cands.append((score, st, ScheduledOp("W", w_queue[s][0], s)))

            # Deadlock safety: if at_cap and no W was ready (and allow_b_at_cap=False), allow B
            if not cands and at_cap:
                for idx_c, s in enumerate(stages_r):
                    tb = ready_b(s)
                    if tb is not None:
                        st = max(rf, tb)
                        cands.append((st - rf, st, ScheduledOp("B", b_next[s], s)))

            if not cands:
                continue

            cands.sort(key=lambda x: (x[0], x[1]))
            _, st, op = cands[0]
            if best_global is None or (st, r) < (best_global[0], best_global[1]):
                best_global = (st, r, op)

        if best_global is None:
            return None

        st, r, op = best_global
        rank_queues[r].append(op)
        et = st + config.solo_duration(op.kind, op.stage)
        rank_free[r] = et
        done_ops += 1

        if op.kind == "F":
            f_next[op.stage] += 1
            in_flight[r] += 1
            done_time[("F", op.mb, op.stage)] = et
        elif op.kind == "B":
            b_next[op.stage] += 1
            w_queue[op.stage].append(op.mb)
            done_time[("B", op.mb, op.stage)] = et
        elif op.kind == "W":
            w_queue[op.stage].popleft()
            in_flight[r] -= 1
            done_time[("W", op.mb, op.stage)] = et

    res = simulate_rank_queues(name, config, rank_queues)
    if not res.verified or res.peak_activation_mem > mem_cap_units + 1e-6:
        return None
    return res


def beam_auto_schedule(
    config: WorkloadConfig,
    mem_cap_units: float,
    name: Optional[str] = None,
    seed: int = 42,
) -> SimulationResult:
    """Automated constrained F/B/W scheduler combining structured priority search +
    randomized local refinement under strict per-rank peak activation cap M_cap.
    """
    sched_name = name or f"AutoSearch(V={config.num_chunks},cap={mem_cap_units:g})"
    best: Optional[SimulationResult] = None
    best_params = None

    # Base priority templates (lower score = higher priority)
    templates: List[Dict[Tuple[str, int], float]] = [
        # Template 0: ZB-V / ZB-H1 style (B1 > B0 > F1 > F0 > W1 > W0)
        {("B", 1): 0.0, ("B", 0): 0.1, ("F", 1): 0.2, ("F", 0): 0.3, ("W", 1): 0.4, ("W", 0): 0.5},
        # Template 1: F1-first (accelerates turnaround at rank 0)
        {("F", 1): 0.0, ("B", 1): 0.1, ("B", 0): 0.2, ("F", 0): 0.3, ("W", 1): 0.4, ("W", 0): 0.5},
        # Template 2: Early-W flush (tight HBM budgets)
        {("B", 1): 0.0, ("B", 0): 0.1, ("W", 1): 0.15, ("W", 0): 0.2, ("F", 1): 0.3, ("F", 0): 0.4},
        # Template 3: Critical-path pure (ties broken by remaining critical path)
        {("B", 1): 0.0, ("B", 0): 0.0, ("F", 1): 0.0, ("F", 0): 0.0, ("W", 1): 0.5, ("W", 0): 0.5},
    ]

    reserve_opts = (1, 2) if config.num_chunks >= 2 else (0,)
    # Stage 1: Coarse structured beam grid
    grid = [
        (50.0, 0.0, 0.0, 1.01, True),   # Pure non-idling priority template
        (50.0, 0.5, 0.0, 1.01, True),   # Non-idling + critical-path
        (50.0, 1.5, 0.0, 1.01, True),   # Strong critical-path
        (50.0, 0.5, 0.4, 0.85, True),   # Memory-pressure aware
        (50.0, 0.5, 0.4, 0.85, False),  # Flush W at cap before B
        (10.0, 2.0, 0.2, 0.90, True),   # Slight lookahead wait for critical path
        (50.0, 0.2, 0.8, 0.70, False),  # Aggressive memory thrift
    ]

    for tpl in templates:
        for res_hi in reserve_opts:
            for w_wait, w_crit, w_mem, w_th, allow_b in grid:
                cand = _rollout_priority_policy(
                    config=config,
                    mem_cap_units=mem_cap_units,
                    kind_priorities=tpl,
                    w_wait=w_wait,
                    w_crit=w_crit,
                    w_mem=w_mem,
                    w_flush_thresh=w_th,
                    reserve_high_chunk=res_hi,
                    allow_b_at_cap=allow_b,
                    name=sched_name,
                )
                if cand is not None:
                    if best is None or (cand.makespan, cand.peak_activation_mem) < (
                        best.makespan,
                        best.peak_activation_mem,
                    ):
                        best = cand
                        best_params = (dict(tpl), w_wait, w_crit, w_mem, w_th, res_hi, allow_b)

    # Stage 2: Local perturbation refinement around best policy (20 deterministic trials)
    if best_params is not None:
        rng = np.random.default_rng(seed)
        base_tpl, bw_wait, bw_crit, bw_mem, bw_th, b_res, b_ab = best_params
        for _ in range(20):
            pert_tpl = {k: v + float(rng.normal(0.0, 0.15)) for k, v in base_tpl.items()}
            p_crit = max(0.0, bw_crit + float(rng.normal(0.0, 0.3)))
            p_mem = max(0.0, bw_mem + float(rng.normal(0.0, 0.15)))
            p_th = float(np.clip(bw_th + rng.normal(0.0, 0.08), 0.5, 1.05))
            cand = _rollout_priority_policy(
                config=config,
                mem_cap_units=mem_cap_units,
                kind_priorities=pert_tpl,
                w_wait=bw_wait,
                w_crit=p_crit,
                w_mem=p_mem,
                w_flush_thresh=p_th,
                reserve_high_chunk=b_res,
                allow_b_at_cap=b_ab,
                name=sched_name,
            )
            if cand is not None and (cand.makespan, cand.peak_activation_mem) < (
                best.makespan,
                best.peak_activation_mem,
            ):
                best = cand

    if best is None:
        raise RuntimeError(
            f"AutoSearch could not find a feasible schedule for PP={config.pp}, "
            f"M={config.num_microbatches}, V={config.num_chunks}, cap={mem_cap_units}"
        )
    return best


def milp_auto_schedule(
    config: WorkloadConfig,
    mem_cap_units: float,
    time_limit_sec: float = 8.0,
) -> MILPResult:
    """Exact MILP formulation for V=1 constrained F/B/W pipeline scheduling (HiGHS).

    Uses tightened Big-M from `beam_auto_schedule` upper bound and exact FIFO
    activation-cap linearization: start(F(m, r)) >= end(W(m - K, r)).
    """
    t0 = time.perf_counter()
    assert config.num_chunks == 1, "Exact MILP targets V=1 linear stages"
    pp = config.pp
    m_total = config.num_microbatches
    k_cap = int(math.floor(mem_cap_units + 1e-9))
    assert k_cap >= 1, f"mem_cap_units must be >= 1, got {mem_cap_units}"

    # Tight upper bound from fast heuristic
    ub_res = beam_auto_schedule(config, mem_cap_units=mem_cap_units)
    c_ub = ub_res.makespan + 1.0
    big_m = c_ub + max(config.solo_duration(k, r) for r in range(pp) for k in ("F", "B", "W"))

    kinds = ("F", "B", "W")
    task_id: Dict[Tuple[int, int, str], int] = {}
    durs: List[float] = []
    for r in range(pp):
        for m in range(m_total):
            for k in kinds:
                idx = len(durs)
                task_id[(m, r, k)] = idx
                durs.append(config.solo_duration(k, r))

    n_tasks = len(durs)
    cmax_idx = n_tasks

    prec_edges: List[Tuple[int, int, float]] = []
    rank_prec: List[Dict[int, set]] = [
        {task_id[(m, r, k)]: set() for m in range(m_total) for k in kinds}
        for r in range(pp)
    ]

    for r in range(pp):
        for m in range(m_total):
            u_f = task_id[(m, r, "F")]
            u_b = task_id[(m, r, "B")]
            u_w = task_id[(m, r, "W")]
            prec_edges.append((u_f, u_b, durs[u_f]))
            prec_edges.append((u_b, u_w, durs[u_b]))
            rank_prec[r][u_f].add(u_b)
            rank_prec[r][u_b].add(u_w)

            if r > 0:
                prev_f = task_id[(m, r - 1, "F")]
                prec_edges.append((prev_f, u_f, durs[prev_f] + config.p2p_latency))
            if r < pp - 1:
                next_b = task_id[(m, r + 1, "B")]
                prec_edges.append((next_b, u_b, durs[next_b] + config.p2p_latency))

            if m > 0:
                for k in kinds:
                    pu = task_id[(m - 1, r, k)]
                    cu = task_id[(m, r, k)]
                    prec_edges.append((pu, cu, durs[pu]))
                    rank_prec[r][pu].add(cu)

            if m >= k_cap:
                w_old = task_id[(m - k_cap, r, "W")]
                prec_edges.append((w_old, u_f, durs[w_old]))
                rank_prec[r][w_old].add(u_f)

    # Transitive closure per rank to prune redundant disjunctive binaries
    for r in range(pp):
        nodes = list(rank_prec[r].keys())
        reach = {u: set() for u in nodes}
        for u in nodes:
            stack = list(rank_prec[r][u])
            while stack:
                v = stack.pop()
                if v not in reach[u]:
                    reach[u].add(v)
                    stack.extend(rank_prec[r][v])
        rank_prec[r] = reach

    disj_pairs: List[Tuple[int, int]] = []
    for r in range(pp):
        nodes = sorted(rank_prec[r].keys())
        for i in range(len(nodes)):
            u = nodes[i]
            for j in range(i + 1, len(nodes)):
                v = nodes[j]
                if v in rank_prec[r][u] or u in rank_prec[r][v]:
                    continue
                disj_pairs.append((u, v))

    n_bin = len(disj_pairs)
    n_vars = n_tasks + 1 + n_bin

    c = np.zeros(n_vars, dtype=np.float64)
    c[cmax_idx] = 1.0

    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[n_tasks + 1 :] = 1

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, c_ub, dtype=np.float64)
    ub[n_tasks + 1 :] = 1.0

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    con_lb: List[float] = []
    con_ub: List[float] = []
    row_id = 0

    def add_row(entries: List[Tuple[int, float]], lo: float, hi: float) -> None:
        nonlocal row_id
        for col, val in entries:
            rows.append(row_id)
            cols.append(col)
            vals.append(val)
        con_lb.append(lo)
        con_ub.append(hi)
        row_id += 1

    for u, v, w in prec_edges:
        add_row([(v, 1.0), (u, -1.0)], w, np.inf)

    for r in range(pp):
        u_last_w = task_id[(m_total - 1, r, "W")]
        add_row([(cmax_idx, 1.0), (u_last_w, -1.0)], durs[u_last_w], np.inf)

    for idx_b, (u, v) in enumerate(disj_pairs):
        y_col = n_tasks + 1 + idx_b
        add_row([(v, 1.0), (u, -1.0), (y_col, -big_m)], durs[u] - big_m, np.inf)
        add_row([(u, 1.0), (v, -1.0), (y_col, big_m)], durs[v], np.inf)

    A = csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars))
    constraints = LinearConstraint(A, np.array(con_lb), np.array(con_ub))

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=constraints,
        options={"time_limit": time_limit_sec, "mip_rel_gap": 1e-4},
    )
    elapsed = time.perf_counter() - t0

    if res.x is None:
        return MILPResult(
            sim_result=None,
            solver_status=int(res.status),
            solver_message=str(res.message),
            is_optimal=False,
            mip_gap=float("nan"),
            solve_time_sec=elapsed,
            num_binaries=n_bin,
        )

    t_sol = res.x[:n_tasks]
    rank_queues: List[List[ScheduledOp]] = [[] for _ in range(pp)]
    for r in range(pp):
        items = []
        for m in range(m_total):
            for k in kinds:
                u = task_id[(m, r, k)]
                items.append((t_sol[u], 0 if k == "F" else (1 if k == "B" else 2), m, k))
        items.sort()
        for _, _, m, k in items:
            rank_queues[r].append(ScheduledOp(k, m, r))

    sim_res = simulate_rank_queues(f"AutoMILP(cap={mem_cap_units:g})", config, rank_queues)
    assert sim_res.verified, f"MILP schedule failed verification: {sim_res.verification_errors}"
    assert sim_res.peak_activation_mem <= mem_cap_units + 1e-6

    mip_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)
    return MILPResult(
        sim_result=sim_res,
        solver_status=int(res.status),
        solver_message=str(res.message),
        is_optimal=(res.status == 0),
        mip_gap=mip_gap,
        solve_time_sec=elapsed,
        num_binaries=n_bin,
    )
