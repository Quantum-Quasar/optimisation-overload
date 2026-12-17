"""Implementations of 6 pipeline parallelism schedules:
1. 1F1B (Megatron-LM standard, V=1)
2. Interleaved 1F1B (Megatron-LM interleaved, V=2)
3. ZB-H1 (Zero-Bubble H1, V=1, same peak activation memory as 1F1B)
4. ZB-V (Zero-Bubble V-shape, V=2, 1x weights, near-zero bubble)
5. DualPipe (DeepSeek-V3 bidirectional, 2x weights, F&B MoE overlap)
6. DualPipeV (Sea AI Lab V-shape DualPipe, 1x weights, F&B MoE overlap)

All schedules return a verified SimulationResult via simulate_rank_queues().
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from simulator import (
    ScheduledOp,
    SimulationResult,
    WorkloadConfig,
    make_uniform_workload,
    simulate_rank_queues,
)


def schedule_1f1b(config: WorkloadConfig) -> SimulationResult:
    """Standard Megatron-LM 1F1B schedule (V=1, fused BW)."""
    pp = config.pp
    m_total = config.num_microbatches
    rank_queues: List[List[ScheduledOp]] = [[] for _ in range(pp)]

    for r in range(pp):
        num_warmup = min(pp - r, m_total)
        f_idx = 0
        b_idx = 0
        for _ in range(num_warmup):
            rank_queues[r].append(ScheduledOp("F", f_idx, r))
            f_idx += 1
        while f_idx < m_total:
            rank_queues[r].append(ScheduledOp("BW", b_idx, r))
            b_idx += 1
            rank_queues[r].append(ScheduledOp("F", f_idx, r))
            f_idx += 1
        while b_idx < m_total:
            rank_queues[r].append(ScheduledOp("BW", b_idx, r))
            b_idx += 1

    return simulate_rank_queues("1F1B", config, rank_queues)


def schedule_interleaved_1f1b(config: WorkloadConfig) -> SimulationResult:
    """Megatron-LM Interleaved 1F1B schedule (V >= 2, fused BW)."""
    pp = config.pp
    v = config.num_chunks
    m_total = config.num_microbatches
    group_size = min(pp, m_total)

    rank_queues: List[List[ScheduledOp]] = [[] for _ in range(pp)]
    for r in range(pp):
        fwd_seq: List[Tuple[int, int]] = []
        bwd_seq: List[Tuple[int, int]] = []
        for g_start in range(0, m_total, group_size):
            g_end = min(g_start + group_size, m_total)
            for c in range(v):
                s = c * pp + r
                for m in range(g_start, g_end):
                    fwd_seq.append((m, s))
            for c in range(v - 1, -1, -1):
                s = c * pp + r
                for m in range(g_start, g_end):
                    bwd_seq.append((m, s))

        total_ops = len(fwd_seq)
        num_warmup = (pp - r - 1) * 2 + (v - 1) * group_size + 1
        num_warmup = min(num_warmup, total_ops)

        f_i = 0
        b_i = 0
        for _ in range(num_warmup):
            m, s = fwd_seq[f_i]
            rank_queues[r].append(ScheduledOp("F", m, s))
            f_i += 1
        while f_i < total_ops:
            bm, bs = bwd_seq[b_i]
            rank_queues[r].append(ScheduledOp("BW", bm, bs))
            b_i += 1
            fm, fs = fwd_seq[f_i]
            rank_queues[r].append(ScheduledOp("F", fm, fs))
            f_i += 1
        while b_i < total_ops:
            bm, bs = bwd_seq[b_i]
            rank_queues[r].append(ScheduledOp("BW", bm, bs))
            b_i += 1

    return simulate_rank_queues(f"Interleaved-1F1B(V={v})", config, rank_queues)


def schedule_zb_h1(config: WorkloadConfig, mem_cap_units: Optional[float] = None) -> SimulationResult:
    """Zero-Bubble H1 (Qi et al., 2024): split B/W, peak activation memory <= P (same as 1F1B).

    Uses dynamic bubble-filling: B is prioritized to unblock upstream ranks, F runs up
    to the activation cap P, and deferred W ops fill any idle gaps during steady state
    and cooldown—cutting the pipeline bubble to 1/3 of 1F1B at equal peak memory.
    """
    pp = config.pp
    m_total = config.num_microbatches
    cap = int(round(mem_cap_units)) if mem_cap_units is not None else pp

    f_idx = [0] * pp
    b_idx = [0] * pp
    w_queue: List[Deque[int]] = [deque() for _ in range(pp)]
    in_flight = [0] * pp
    rank_free = [0.0] * pp
    done_time: Dict[Tuple[str, int, int], float] = {}
    rank_queues: List[List[ScheduledOp]] = [[] for _ in range(pp)]

    def ready_f(r: int) -> Optional[float]:
        m = f_idx[r]
        if m >= m_total:
            return None
        if r == 0:
            return 0.0
        prev = ("F", m, r - 1)
        if prev not in done_time:
            return None
        return done_time[prev] + config.p2p_latency

    def ready_b(r: int) -> Optional[float]:
        m = b_idx[r]
        if m >= m_total:
            return None
        fk = ("F", m, r)
        if fk not in done_time:
            return None
        t = done_time[fk]
        if r < pp - 1:
            nb = ("B", m, r + 1)
            if nb not in done_time:
                return None
            t = max(t, done_time[nb] + config.p2p_latency)
        return t

    def ready_w(r: int) -> Optional[float]:
        if not w_queue[r]:
            return None
        return done_time[("B", w_queue[r][0], r)]

    def remaining(r: int) -> int:
        return (m_total - f_idx[r]) + (m_total - b_idx[r]) + len(w_queue[r])

    def choose_op(r: int) -> Optional[Tuple[float, ScheduledOp]]:
        rf = rank_free[r]
        tf = ready_f(r)
        tb = ready_b(r)
        tw = ready_w(r)

        def avail_now(t: Optional[float]) -> bool:
            return t is not None and t <= rf + 1e-9

        # If at memory cap, prioritize immediately-ready B (doesn't increase mem), else flush W
        if in_flight[r] >= cap:
            if avail_now(tb):
                return rf, ScheduledOp("B", b_idx[r], r)
            if tw is not None:
                return max(rf, tw), ScheduledOp("W", w_queue[r][0], r)
            if tb is not None:
                return max(rf, tb), ScheduledOp("B", b_idx[r], r)
            return None

        # Immediately ready ops without stalling: B > F > W (so W fills idle bubbles!)
        if avail_now(tb):
            return rf, ScheduledOp("B", b_idx[r], r)
        if avail_now(tf):
            return rf, ScheduledOp("F", f_idx[r], r)
        if avail_now(tw):
            return rf, ScheduledOp("W", w_queue[r][0], r)

        # Otherwise pick earliest-starting ready op
        cands: List[Tuple[float, int, ScheduledOp]] = []
        if tb is not None:
            cands.append((max(rf, tb), 0, ScheduledOp("B", b_idx[r], r)))
        if tf is not None:
            cands.append((max(rf, tf), 1, ScheduledOp("F", f_idx[r], r)))
        if tw is not None:
            cands.append((max(rf, tw), 2, ScheduledOp("W", w_queue[r][0], r)))
        if not cands:
            return None
        cands.sort(key=lambda x: (x[0], x[1]))
        return cands[0][0], cands[0][2]

    while any(remaining(r) > 0 for r in range(pp)):
        best: Optional[Tuple[float, int, ScheduledOp]] = None
        for r in range(pp):
            if remaining(r) == 0:
                continue
            cand = choose_op(r)
            if cand is not None:
                st, op = cand
                if best is None or (st, r) < (best[0], best[1]):
                    best = (st, r, op)

        assert best is not None, "ZB-H1: Deadlock during schedule construction"
        st, r, op = best
        rank_queues[r].append(op)
        et = st + config.solo_duration(op.kind, op.stage)
        rank_free[r] = et

        if op.kind == "F":
            f_idx[r] += 1
            in_flight[r] += 1
            done_time[("F", op.mb, r)] = et
        elif op.kind == "B":
            b_idx[r] += 1
            w_queue[r].append(op.mb)
            done_time[("B", op.mb, r)] = et
        elif op.kind == "W":
            w_queue[r].popleft()
            in_flight[r] -= 1
            done_time[("W", op.mb, r)] = et

    return simulate_rank_queues("ZB-H1", config, rank_queues)


def _dynamic_v_shape_schedule(
    schedule_name: str,
    config: WorkloadConfig,
    enable_fb_overlap: bool,
    mem_cap_units: Optional[float] = None,
) -> SimulationResult:
    """Event-driven exact DAG scheduler for V-shape placement (ZB-V and DualPipeV).

    Each rank r holds:
      - chunk 0: stage s0 = r          (F goes 0 -> P-1, B goes P-1 -> 0)
      - chunk 1: stage s1 = 2P - 1 - r (F goes P-1 -> 0, B goes 0 -> P-1)

    In DualPipeV (enable_fb_overlap=True), F of one chunk and B of the opposite chunk
    are paired into an overlapped FB op (never fusing W into FB so F/B P2P sends are
    not delayed by W), while W executes separately to respect memory cap and fill bubbles.
    """
    pp = config.pp
    m_total = config.num_microbatches
    num_stages = config.num_stages  # 2 * pp
    assert num_stages == 2 * pp, "V-shape requires V=2 chunks"

    if mem_cap_units is None:
        mem_cap_units = float(pp) if not enable_fb_overlap else float(pp + 1)
    cap_chunks = int(round(mem_cap_units * 2))

    f_next = [[0, 0] for _ in range(pp)]
    b_next = [[0, 0] for _ in range(pp)]
    w_queue: List[List[Deque[int]]] = [[deque(), deque()] for _ in range(pp)]

    rank_free = [0.0] * pp
    in_flight = [0] * pp
    done_time: Dict[Tuple[str, int, int], float] = {}
    rank_queues: List[List[ScheduledOp]] = [[] for _ in range(pp)]

    def stage_of(r: int, c: int) -> int:
        return r if c == 0 else (2 * pp - 1 - r)

    def p2p_cost(s_from: int, s_to: int) -> float:
        return (
            config.p2p_latency
            if config.stage_profiles[s_from].rank != config.stage_profiles[s_to].rank
            else 0.0
        )

    def ready_time_f(r: int, c: int) -> Optional[float]:
        m = f_next[r][c]
        if m >= m_total:
            return None
        s = stage_of(r, c)
        if s == 0:
            return 0.0
        prev = ("F", m, s - 1)
        if prev not in done_time:
            return None
        return done_time[prev] + p2p_cost(s - 1, s)

    def ready_time_b(r: int, c: int) -> Optional[float]:
        m = b_next[r][c]
        if m >= m_total:
            return None
        s = stage_of(r, c)
        f_key = ("F", m, s)
        if f_key not in done_time:
            return None
        t = done_time[f_key]
        if s < num_stages - 1:
            next_b = ("B", m, s + 1)
            if next_b not in done_time:
                return None
            t = max(t, done_time[next_b] + p2p_cost(s + 1, s))
        return t

    def ready_time_w(r: int, c: int) -> Optional[float]:
        if not w_queue[r][c]:
            return None
        m = w_queue[r][c][0]
        s = stage_of(r, c)
        return done_time[("B", m, s)]

    def remaining_ops_on_rank(r: int) -> int:
        rem = (m_total - f_next[r][0]) + (m_total - f_next[r][1])
        rem += (m_total - b_next[r][0]) + (m_total - b_next[r][1])
        rem += len(w_queue[r][0]) + len(w_queue[r][1])
        return rem

    def choose_op_for_rank(r: int) -> Optional[Tuple[float, ScheduledOp]]:
        rf = rank_free[r]
        tf0 = ready_time_f(r, 0)
        tf1 = ready_time_f(r, 1)
        tb0 = ready_time_b(r, 0)
        tb1 = ready_time_b(r, 1)
        tw0 = ready_time_w(r, 0)
        tw1 = ready_time_w(r, 1)

        def avail_now(t: Optional[float]) -> bool:
            return t is not None and t <= rf + 1e-9

        # Reserve 1 slot for F1 so F0 never deadlocks F1
        f0_limit = cap_chunks if f_next[r][1] >= m_total else (cap_chunks - 1)

        # 1. DualPipeV: pair any ready F(m1, fc) with B(m2, bc) where (m1, fc) != (m2, bc),
        # preferring opposite chunks (fc != bc) first.
        if enable_fb_overlap:
            pairs: List[Tuple[int, int, float, int]] = []
            for fc, bc, tf, tb, pref in (
                (1, 0, tf1, tb0, 0),
                (0, 1, tf0, tb1, 1),
                (1, 1, tf1, tb1, 2),
                (0, 0, tf0, tb0, 3),
            ):
                if tf is None or tb is None:
                    continue
                lim = cap_chunks if fc == 1 else f0_limit
                if in_flight[r] >= lim:
                    continue
                if fc == bc and f_next[r][fc] == b_next[r][bc]:
                    continue
                pairs.append((fc, bc, max(rf, tf, tb), pref))
            if pairs:
                pairs.sort(key=lambda x: (max(0.0, x[2] - rf), x[3]))
                fc, bc, st, _ = pairs[0]
                fs, bs = stage_of(r, fc), stage_of(r, bc)
                solo_sum = config.solo_duration("F", fs) + config.solo_duration("B", bs)
                fb_dur = config.overlapped_fb_duration(fs, bs, include_w=False)
                comm_saving = max(0.0, solo_sum - fb_dur)
                if st <= rf + 1e-9:
                    return st, ScheduledOp("FB", f_next[r][fc], fs, b_next[r][bc], bs)
                if comm_saving > 1e-9 and (avail_now(tw1) or avail_now(tw0)):
                    w_op = ScheduledOp("W", w_queue[r][1][0], stage_of(r, 1)) if avail_now(tw1) else ScheduledOp("W", w_queue[r][0][0], stage_of(r, 0))
                    return rf, w_op
                if (st - rf) < comm_saving * 0.5 or (
                    not avail_now(tb0) and not avail_now(tb1) and not avail_now(tf1) and not avail_now(tf0)
                ):
                    return st, ScheduledOp("FB", f_next[r][fc], fs, b_next[r][bc], bs)

        # 2. If at memory cap: for DualPipeV, flush W first if an F is waiting to pair with B
        # (preserves W -> FB -> W -> FB steady-state phase alignment); for ZB-V, run B before W.
        if in_flight[r] >= cap_chunks:
            if not enable_fb_overlap or (tf0 is None and tf1 is None):
                if avail_now(tb1):
                    return rf, ScheduledOp("B", b_next[r][1], stage_of(r, 1))
                if avail_now(tb0):
                    return rf, ScheduledOp("B", b_next[r][0], stage_of(r, 0))
            w_cands = []
            if tw1 is not None:
                w_cands.append((max(rf, tw1), 0, ScheduledOp("W", w_queue[r][1][0], stage_of(r, 1))))
            if tw0 is not None:
                w_cands.append((max(rf, tw0), 1, ScheduledOp("W", w_queue[r][0][0], stage_of(r, 0))))
            if w_cands:
                w_cands.sort(key=lambda x: (x[0], x[1]))
                return w_cands[0][0], w_cands[0][2]

        # 2b. DualPipeV steady-state phase-lock when MoE comm > 0:
        # Avoid breaking FB phase with solo F/B when opposite partner is still in-flight.
        has_moe_comm = any(sp.t_f_comm + sp.t_b_comm > 0 for sp in config.stage_profiles)
        if enable_fb_overlap and has_moe_comm and in_flight[r] >= 2:
            # If we have a ready W, run W before solo F/B so the partner arrives for FB!
            if avail_now(tw1):
                return rf, ScheduledOp("W", w_queue[r][1][0], stage_of(r, 1))
            if avail_now(tw0):
                return rf, ScheduledOp("W", w_queue[r][0][0], stage_of(r, 0))
            # Non-stalling: we already ran W above if ready; never stall blindly

        # 3. Immediately ready ops (no idle wait): B1 > B0 > F1 > F0 > W1 > W0
        immediate: List[Tuple[int, float, ScheduledOp]] = []
        if avail_now(tb1):
            immediate.append((0, rf, ScheduledOp("B", b_next[r][1], stage_of(r, 1))))
        if avail_now(tb0):
            immediate.append((1, rf, ScheduledOp("B", b_next[r][0], stage_of(r, 0))))
        if avail_now(tf1) and in_flight[r] < cap_chunks:
            immediate.append((2, rf, ScheduledOp("F", f_next[r][1], stage_of(r, 1))))
        if avail_now(tf0) and in_flight[r] < f0_limit:
            immediate.append((3, rf, ScheduledOp("F", f_next[r][0], stage_of(r, 0))))
        if avail_now(tw1):
            immediate.append((4, rf, ScheduledOp("W", w_queue[r][1][0], stage_of(r, 1))))
        if avail_now(tw0):
            immediate.append((5, rf, ScheduledOp("W", w_queue[r][0][0], stage_of(r, 0))))

        if immediate:
            immediate.sort(key=lambda x: x[0])
            return immediate[0][1], immediate[0][2]

        # 4. Earliest future ready op
        future: List[Tuple[float, int, ScheduledOp]] = []
        if tb1 is not None:
            future.append((max(rf, tb1), 0, ScheduledOp("B", b_next[r][1], stage_of(r, 1))))
        if tb0 is not None:
            future.append((max(rf, tb0), 1, ScheduledOp("B", b_next[r][0], stage_of(r, 0))))
        if tf1 is not None and in_flight[r] < cap_chunks:
            future.append((max(rf, tf1), 2, ScheduledOp("F", f_next[r][1], stage_of(r, 1))))
        if tf0 is not None and in_flight[r] < f0_limit:
            future.append((max(rf, tf0), 3, ScheduledOp("F", f_next[r][0], stage_of(r, 0))))
        if tw1 is not None:
            future.append((max(rf, tw1), 4, ScheduledOp("W", w_queue[r][1][0], stage_of(r, 1))))
        if tw0 is not None:
            future.append((max(rf, tw0), 5, ScheduledOp("W", w_queue[r][0][0], stage_of(r, 0))))

        if not future:
            return None
        future.sort(key=lambda x: (x[0], x[1]))
        return future[0][0], future[0][2]

    while any(remaining_ops_on_rank(r) > 0 for r in range(pp)):
        best: Optional[Tuple[float, int, ScheduledOp]] = None
        for r in range(pp):
            if remaining_ops_on_rank(r) == 0:
                continue
            cand = choose_op_for_rank(r)
            if cand is not None:
                st, op = cand
                if best is None or (st, r) < (best[0], best[1]):
                    best = (st, r, op)

        if best is None:
            # Release phase-lock if all ranks are waiting on partners
            for r in range(pp):
                if remaining_ops_on_rank(r) == 0:
                    continue
                rf = rank_free[r]
                for c in (1, 0):
                    tb = ready_time_b(r, c)
                    if tb is not None:
                        cand = (max(rf, tb), r, ScheduledOp("B", b_next[r][c], stage_of(r, c)))
                        if best is None or cand[:2] < best[:2]:
                            best = cand
                    tf = ready_time_f(r, c)
                    lim = cap_chunks if (c == 1 or f_next[r][1] >= m_total) else (cap_chunks - 1)
                    if tf is not None and in_flight[r] < lim:
                        cand = (max(rf, tf), r, ScheduledOp("F", f_next[r][c], stage_of(r, c)))
                        if best is None or cand[:2] < best[:2]:
                            best = cand
                    tw = ready_time_w(r, c)
                    if tw is not None:
                        cand = (max(rf, tw), r, ScheduledOp("W", w_queue[r][c][0], stage_of(r, c)))
                        if best is None or cand[:2] < best[:2]:
                            best = cand
        assert best is not None, f"{schedule_name}: Deadlock during V-shape construction"
        st, r, op = best
        rank_queues[r].append(op)

        if op.kind in ("F", "B", "W"):
            dur = config.solo_duration(op.kind, op.stage)
        elif op.kind == "FB":
            dur = config.overlapped_fb_duration(op.stage, op.b_stage, include_w=False)
        else:
            raise ValueError(op.kind)

        et = st + dur
        rank_free[r] = et

        if op.kind == "F":
            c = 0 if op.stage == r else 1
            f_next[r][c] += 1
            in_flight[r] += 1
            done_time[("F", op.mb, op.stage)] = et
        elif op.kind == "B":
            c = 0 if op.stage == r else 1
            b_next[r][c] += 1
            w_queue[r][c].append(op.mb)
            done_time[("B", op.mb, op.stage)] = et
        elif op.kind == "W":
            c = 0 if op.stage == r else 1
            w_queue[r][c].popleft()
            in_flight[r] -= 1
            done_time[("W", op.mb, op.stage)] = et
        elif op.kind == "FB":
            fc = 0 if op.stage == r else 1
            bc = 0 if op.b_stage == r else 1
            f_next[r][fc] += 1
            in_flight[r] += 1
            b_next[r][bc] += 1
            w_queue[r][bc].append(op.b_mb)
            done_time[("F", op.mb, op.stage)] = et
            done_time[("B", op.b_mb, op.b_stage)] = et

    return simulate_rank_queues(schedule_name, config, rank_queues)


def schedule_zb_v(config: WorkloadConfig, mem_cap_units: Optional[float] = None) -> SimulationResult:
    """Zero-Bubble V-shape (Qi et al., 2024): V=2 V-placement, 1x weights, peak act <= P."""
    return _dynamic_v_shape_schedule("ZB-V", config, enable_fb_overlap=False, mem_cap_units=mem_cap_units)


def schedule_dualpipe_v(config: WorkloadConfig, mem_cap_units: Optional[float] = None) -> SimulationResult:
    """DualPipeV (Sea AI Lab, 2025): V-shape 1x weights + DualPipe F&B MoE overlap."""
    return _dynamic_v_shape_schedule("DualPipeV", config, enable_fb_overlap=True, mem_cap_units=mem_cap_units)


def schedule_dualpipe(config: WorkloadConfig, mem_cap_units: Optional[float] = None) -> SimulationResult:
    """DeepSeek-V3 DualPipe: bidirectional streams (M/2 + M/2), 2x weights, F&B overlap."""
    pp = config.pp
    m_total = config.num_microbatches
    assert config.mb_directions is not None, "DualPipe requires placement='dualpipe'"
    assert pp % 2 == 0, "DualPipe requires even PP"

    m0 = m_total // 2
    cap = int(round(mem_cap_units)) if mem_cap_units is not None else (pp + 1)
    dir_mbs = [list(range(0, m0)), list(range(m0, m_total))]

    def stage_of_dir(r: int, d: int) -> int:
        return r if d == 0 else (pp - 1 - r)

    def primary_dir(r: int) -> int:
        return 0 if r < pp // 2 else 1

    f_idx = [[0, 0] for _ in range(pp)]
    b_idx = [[0, 0] for _ in range(pp)]
    w_queue: List[List[Deque[int]]] = [[deque(), deque()] for _ in range(pp)]
    in_flight = [0] * pp
    rank_free = [0.0] * pp
    done_time: Dict[Tuple[str, int, int], float] = {}
    rank_queues: List[List[ScheduledOp]] = [[] for _ in range(pp)]

    def ready_f(r: int, d: int) -> Optional[float]:
        i = f_idx[r][d]
        if i >= len(dir_mbs[d]):
            return None
        mb = dir_mbs[d][i]
        s = stage_of_dir(r, d)
        if s == 0:
            return 0.0
        prev = ("F", mb, s - 1)
        if prev not in done_time:
            return None
        return done_time[prev] + config.p2p_latency

    def ready_b(r: int, d: int) -> Optional[float]:
        i = b_idx[r][d]
        if i >= len(dir_mbs[d]):
            return None
        mb = dir_mbs[d][i]
        s = stage_of_dir(r, d)
        fk = ("F", mb, s)
        if fk not in done_time:
            return None
        t = done_time[fk]
        if s < pp - 1:
            nb = ("B", mb, s + 1)
            if nb not in done_time:
                return None
            t = max(t, done_time[nb] + config.p2p_latency)
        return t

    def ready_w(r: int, d: int) -> Optional[float]:
        if not w_queue[r][d]:
            return None
        mb = w_queue[r][d][0]
        s = stage_of_dir(r, d)
        return done_time[("B", mb, s)]

    def remaining(r: int) -> int:
        return (
            (len(dir_mbs[0]) - f_idx[r][0])
            + (len(dir_mbs[1]) - f_idx[r][1])
            + (len(dir_mbs[0]) - b_idx[r][0])
            + (len(dir_mbs[1]) - b_idx[r][1])
            + len(w_queue[r][0])
            + len(w_queue[r][1])
        )

    def choose_op(r: int) -> Optional[Tuple[float, ScheduledOp]]:
        rf = rank_free[r]
        pa = primary_dir(r)
        pb = 1 - pa

        tfa = ready_f(r, pa)
        tfb = ready_f(r, pb)
        tba = ready_b(r, pa)
        tbb = ready_b(r, pb)
        twa = ready_w(r, pa)
        twb = ready_w(r, pb)

        def avail_now(t: Optional[float]) -> bool:
            return t is not None and t <= rf + 1e-9

        fa_limit = cap if f_idx[r][pb] >= len(dir_mbs[pb]) else (cap - 1)

        # 1. Overlapped FB: pair any ready F(m1, fd) with B(m2, bd) where m1 != m2,
        # preferring opposite directions (fd != bd) first.
        pairs: List[Tuple[int, int, float, int]] = []
        for fd, bd, tf, tb, pref in (
            (pb, pa, tfb, tba, 0),
            (pa, pb, tfa, tbb, 1),
            (pb, pb, tfb, tbb, 2),
            (pa, pa, tfa, tba, 3),
        ):
            if tf is None or tb is None:
                continue
            lim = cap if fd == pb else fa_limit
            if in_flight[r] >= lim:
                continue
            if fd == bd and f_idx[r][fd] == b_idx[r][bd]:
                continue
            pairs.append((fd, bd, max(rf, tf, tb), pref))
        if pairs:
            pairs.sort(key=lambda x: (max(0.0, x[2] - rf), x[3]))
            fd, bd, st, _ = pairs[0]
            fs, bs = stage_of_dir(r, fd), stage_of_dir(r, bd)
            solo_sum = config.solo_duration("F", fs) + config.solo_duration("B", bs)
            fb_dur = config.overlapped_fb_duration(fs, bs, include_w=False)
            comm_saving = max(0.0, solo_sum - fb_dur)
            if st <= rf + 1e-9:
                return st, ScheduledOp("FB", dir_mbs[fd][f_idx[r][fd]], fs, dir_mbs[bd][b_idx[r][bd]], bs)
            if comm_saving > 1e-9 and (avail_now(twb) or avail_now(twa)):
                w_op = ScheduledOp("W", w_queue[r][pb][0], stage_of_dir(r, pb)) if avail_now(twb) else ScheduledOp("W", w_queue[r][pa][0], stage_of_dir(r, pa))
                return rf, w_op
            if (st - rf) < comm_saving * 0.5 or (
                not avail_now(tba) and not avail_now(tbb) and not avail_now(tfb) and not avail_now(tfa)
            ):
                return st, ScheduledOp("FB", dir_mbs[fd][f_idx[r][fd]], fs, dir_mbs[bd][b_idx[r][bd]], bs)

        # 2. If at memory cap, flush W first when an F is waiting to pair with B
        # (maintains DualPipe steady-state W -> FB -> W -> FB phase lock).
        if in_flight[r] >= cap:
            if tfa is None and tfb is None:
                if avail_now(tbb):
                    return rf, ScheduledOp("B", dir_mbs[pb][b_idx[r][pb]], stage_of_dir(r, pb))
                if avail_now(tba):
                    return rf, ScheduledOp("B", dir_mbs[pa][b_idx[r][pa]], stage_of_dir(r, pa))
            w_cands = []
            if twb is not None:
                w_cands.append((max(rf, twb), 0, ScheduledOp("W", w_queue[r][pb][0], stage_of_dir(r, pb))))
            if twa is not None:
                w_cands.append((max(rf, twa), 1, ScheduledOp("W", w_queue[r][pa][0], stage_of_dir(r, pa))))
            if w_cands:
                w_cands.sort(key=lambda x: (x[0], x[1]))
                return w_cands[0][0], w_cands[0][2]

        # 2b. DualPipe steady-state phase-lock when MoE comm > 0:
        has_moe_comm = any(sp.t_f_comm + sp.t_b_comm > 0 for sp in config.stage_profiles)
        if has_moe_comm and in_flight[r] >= 2:
            if avail_now(twb):
                return rf, ScheduledOp("W", w_queue[r][pb][0], stage_of_dir(r, pb))
            if avail_now(twa):
                return rf, ScheduledOp("W", w_queue[r][pa][0], stage_of_dir(r, pa))
            # Non-stalling: we already ran W above if ready

        # 3. Immediate ready ops: B(pb) > B(pa) > F(pb) > F(pa) > W(pb) > W(pa)
        immediate: List[Tuple[int, float, ScheduledOp]] = []
        if avail_now(tbb):
            immediate.append((0, rf, ScheduledOp("B", dir_mbs[pb][b_idx[r][pb]], stage_of_dir(r, pb))))
        if avail_now(tba):
            immediate.append((1, rf, ScheduledOp("B", dir_mbs[pa][b_idx[r][pa]], stage_of_dir(r, pa))))
        if avail_now(tfb) and in_flight[r] < cap:
            immediate.append((2, rf, ScheduledOp("F", dir_mbs[pb][f_idx[r][pb]], stage_of_dir(r, pb))))
        if avail_now(tfa) and in_flight[r] < fa_limit:
            immediate.append((3, rf, ScheduledOp("F", dir_mbs[pa][f_idx[r][pa]], stage_of_dir(r, pa))))
        if avail_now(twb):
            immediate.append((4, rf, ScheduledOp("W", w_queue[r][pb][0], stage_of_dir(r, pb))))
        if avail_now(twa):
            immediate.append((5, rf, ScheduledOp("W", w_queue[r][pa][0], stage_of_dir(r, pa))))

        if immediate:
            immediate.sort(key=lambda x: x[0])
            return immediate[0][1], immediate[0][2]

        # 4. Earliest future ready op
        future: List[Tuple[float, int, ScheduledOp]] = []
        if tbb is not None:
            future.append((max(rf, tbb), 0, ScheduledOp("B", dir_mbs[pb][b_idx[r][pb]], stage_of_dir(r, pb))))
        if tba is not None:
            future.append((max(rf, tba), 1, ScheduledOp("B", dir_mbs[pa][b_idx[r][pa]], stage_of_dir(r, pa))))
        if tfb is not None and in_flight[r] < cap:
            future.append((max(rf, tfb), 2, ScheduledOp("F", dir_mbs[pb][f_idx[r][pb]], stage_of_dir(r, pb))))
        if tfa is not None and in_flight[r] < fa_limit:
            future.append((max(rf, tfa), 3, ScheduledOp("F", dir_mbs[pa][f_idx[r][pa]], stage_of_dir(r, pa))))
        if twb is not None:
            future.append((max(rf, twb), 4, ScheduledOp("W", w_queue[r][pb][0], stage_of_dir(r, pb))))
        if twa is not None:
            future.append((max(rf, twa), 5, ScheduledOp("W", w_queue[r][pa][0], stage_of_dir(r, pa))))

        if not future:
            return None
        future.sort(key=lambda x: (x[0], x[1]))
        return future[0][0], future[0][2]

    while any(remaining(r) > 0 for r in range(pp)):
        best: Optional[Tuple[float, int, ScheduledOp]] = None
        for r in range(pp):
            if remaining(r) == 0:
                continue
            cand = choose_op(r)
            if cand is not None:
                st, op = cand
                if best is None or (st, r) < (best[0], best[1]):
                    best = (st, r, op)

        if best is None:
            for r in range(pp):
                if remaining(r) == 0:
                    continue
                rf = rank_free[r]
                for d in (1, 0):
                    tb = ready_b(r, d)
                    if tb is not None:
                        cand = (max(rf, tb), r, ScheduledOp("B", dir_mbs[d][b_idx[r][d]], stage_of_dir(r, d)))
                        if best is None or cand[:2] < best[:2]:
                            best = cand
                    tf = ready_f(r, d)
                    pa = primary_dir(r)
                    pb = 1 - pa
                    lim = cap if (d == pb or f_idx[r][pb] >= len(dir_mbs[pb])) else (cap - 1)
                    if tf is not None and in_flight[r] < lim:
                        cand = (max(rf, tf), r, ScheduledOp("F", dir_mbs[d][f_idx[r][d]], stage_of_dir(r, d)))
                        if best is None or cand[:2] < best[:2]:
                            best = cand
                    tw = ready_w(r, d)
                    if tw is not None:
                        cand = (max(rf, tw), r, ScheduledOp("W", w_queue[r][d][0], stage_of_dir(r, d)))
                        if best is None or cand[:2] < best[:2]:
                            best = cand
        assert best is not None, "DualPipe: Deadlock during schedule construction"
        st, r, op = best
        rank_queues[r].append(op)

        if op.kind in ("F", "B", "W"):
            dur = config.solo_duration(op.kind, op.stage)
        elif op.kind == "FB":
            dur = config.overlapped_fb_duration(op.stage, op.b_stage, include_w=False)
        else:
            raise ValueError(op.kind)

        et = st + dur
        rank_free[r] = et

        if op.kind == "F":
            d = config.mb_directions[op.mb]
            f_idx[r][d] += 1
            in_flight[r] += 1
            done_time[("F", op.mb, op.stage)] = et
        elif op.kind == "B":
            d = config.mb_directions[op.mb]
            b_idx[r][d] += 1
            w_queue[r][d].append(op.mb)
            done_time[("B", op.mb, op.stage)] = et
        elif op.kind == "W":
            d = config.mb_directions[op.mb]
            w_queue[r][d].popleft()
            in_flight[r] -= 1
            done_time[("W", op.mb, op.stage)] = et
        elif op.kind == "FB":
            fd = config.mb_directions[op.mb]
            bd = config.mb_directions[op.b_mb]
            f_idx[r][fd] += 1
            in_flight[r] += 1
            b_idx[r][bd] += 1
            w_queue[r][bd].append(op.b_mb)
            done_time[("F", op.mb, op.stage)] = et
            done_time[("B", op.b_mb, op.b_stage)] = et

    return simulate_rank_queues("DualPipe", config, rank_queues)


ALL_SCHEDULES = (
    "1F1B",
    "Interleaved-1F1B",
    "ZB-H1",
    "ZB-V",
    "DualPipe",
    "DualPipeV",
)


def run_schedule(
    name: str,
    pp: int,
    num_microbatches: int,
    t_f: float = 1.0,
    t_b: float = 1.0,
    t_w: float = 1.0,
    t_f_comm: float = 0.0,
    t_b_comm: float = 0.0,
    p2p_latency: float = 0.0,
    intra_comm_overlap: float = 0.0,
    fb_contention: float = 0.0,
    emb_overhead: float = 0.0,
    head_overhead: float = 0.0,
    moe_skew: float = 0.0,
    mem_cap_units: Optional[float] = None,
) -> SimulationResult:
    """Convenience dispatcher to construct the matching workload placement and run a schedule."""
    common = dict(
        pp=pp,
        num_microbatches=num_microbatches,
        t_f=t_f,
        t_b=t_b,
        t_w=t_w,
        t_f_comm=t_f_comm,
        t_b_comm=t_b_comm,
        p2p_latency=p2p_latency,
        intra_comm_overlap=intra_comm_overlap,
        fb_contention=fb_contention,
        emb_overhead=emb_overhead,
        head_overhead=head_overhead,
        moe_skew=moe_skew,
    )
    if name == "1F1B":
        cfg = make_uniform_workload(num_chunks=1, placement="linear", **common)
        return schedule_1f1b(cfg)
    elif name == "Interleaved-1F1B":
        cfg = make_uniform_workload(num_chunks=2, placement="interleaved", **common)
        return schedule_interleaved_1f1b(cfg)
    elif name == "ZB-H1":
        cfg = make_uniform_workload(num_chunks=1, placement="linear", **common)
        return schedule_zb_h1(cfg, mem_cap_units=mem_cap_units)
    elif name == "ZB-V":
        cfg = make_uniform_workload(num_chunks=2, placement="v_shape", **common)
        return schedule_zb_v(cfg, mem_cap_units=mem_cap_units)
    elif name == "DualPipe":
        cfg = make_uniform_workload(num_chunks=1, placement="dualpipe", **common)
        return schedule_dualpipe(cfg, mem_cap_units=mem_cap_units)
    elif name == "DualPipeV":
        cfg = make_uniform_workload(num_chunks=2, placement="v_shape", **common)
        return schedule_dualpipe_v(cfg, mem_cap_units=mem_cap_units)
    else:
        raise ValueError(f"Unknown schedule: {name}")
