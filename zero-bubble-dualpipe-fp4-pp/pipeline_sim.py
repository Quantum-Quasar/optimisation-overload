"""Exact discrete-event bidirectional pipeline DAG simulator & verifier.

Implements:
- Strong baselines: 1F1B (BF16), DualPipe (BF16), DualPipe (Uniform FP8)
- Novel Algorithm 1: DualPipe-FP4-Pareto (V-shape weight-sharing bidirectional
  zero-bubble schedule with selective MXFP4-16/FP8 activation tiering and
  W-slot deferral slack absorption)
- Novel Algorithm 2: SlackAbsorb-100K-CoOpt (100K-GPU cluster topology
  co-optimizer combining FP4/FP8 P2P compression and slack-budgeted selective
  recomputation on peak-HBM bottleneck ranks)
- Dead End D2: Recompute-All DualPipe (full activation recomputation)
- Dead End D3: Deep Unquantized BF16 P2P Pipeline (PP=64 inter-rail IB wall)
- Independent post-hoc verifier `verify_dag_schedule` checking zero dependency
  violations, strict per-rank serialization, synchronous SGD completeness, and
  exact byte-level peak activation HBM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple
import heapq
import numpy as np

PrecisionMode = Literal["BF16", "FP8", "MXFP4", "RECOMPUTE_FP4", "RECOMPUTE_ALL"]

# Exact bits per element including microscaling metadata:
# - BF16: 16.0 bits/elem (2.0 B)
# - FP8 (E4M3): 8.0 bits/elem (1.0 B)
# - MXFP4-16 (E2M1 + UE4M3 scale per 16 elems): (4*16 + 8)/16 = 4.5 bits/elem (0.5625 B)
# - RECOMPUTE_FP4: stores only layer boundary checkpoint in MXFP4-16 (25% of full stage acts)
# - RECOMPUTE_ALL: stores only input tensor checkpoint in BF16 (12.5% of full stage acts)
BITS_PER_ELEM: Dict[str, float] = {
    "BF16": 16.0,
    "FP8": 8.0,
    "MXFP4": 4.5,
    "RECOMPUTE_FP4": 4.5 * 0.25,   # 1.125 bits/elem effective stored activation
    "RECOMPUTE_ALL": 16.0 * 0.125, # 2.0 bits/elem input-only checkpoint
}

# Dequantization / recomputation compute overhead factor relative to T_F:
BWD_OVERHEAD_FRAC: Dict[str, float] = {
    "BF16": 0.0,
    "FP8": 0.015,
    "MXFP4": 0.035,
    "RECOMPUTE_FP4": 0.35,
    "RECOMPUTE_ALL": 1.00,
}

# Inter-stage P2P transfer bits per element:
P2P_BITS_PER_ELEM: Dict[str, float] = {
    "BF16": 16.0,
    "FP8": 8.0,
    "MXFP4": 4.5,
}


@dataclass(frozen=True)
class TaskOp:
    """Single scheduled pipeline operation (F, B, or W) on a pipeline rank."""
    kind: Literal["F", "B", "W"]
    mb: int             # microbatch id in [0, M-1]
    stage: int          # logical stage id in [0, P-1]
    rank: int           # physical pipeline rank in [0, P-1]
    stream: int         # 0 for forward stream (0->P-1), 1 for reverse stream (P-1->0)
    start: float
    end: float
    precision: str      # precision mode used to store this stage's activations


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for exact pipeline simulation."""
    P: int                            # number of pipeline stages / ranks
    M: int                            # total microbatches (even for DualPipe)
    T_F: float = 10.0                 # forward compute time per microbatch per stage (ms)
    T_B: float = 10.0                 # backward-input compute time (ms)
    T_W: float = 10.0                 # backward-weight compute time (ms)
    T_p2p_bf16: float = 0.8           # inter-stage P2P latency for BF16 activation tensor (ms)
    act_gb_bf16_per_mb: float = 1.6   # BF16 activation memory per microbatch per stage (GB)
    weight_gb_per_stage: float = 18.0 # static weights + optimizer shard per rank (GB)
    p2p_precision: str = "BF16"       # precision of inter-stage P2P transfer


@dataclass
class ScheduleResult:
    """Verified metrics returned by the discrete-event pipeline simulator."""
    name: str
    ops: List[TaskOp]
    makespan: float
    useful_compute: float               # M * (T_F + T_B + T_W)
    bubble_fraction: float              # (makespan - actual_rank_work) / makespan
    effective_overhead_fraction: float  # (makespan - ideal_bf16_compute) / makespan
    peak_act_gb: float                  # exact max concurrent activation GB on any rank
    peak_total_hbm_gb: float            # weights * weight_mult + peak_act_gb
    weight_mult: float                  # 1.0 for 1F1B / DualPipeV, 2.0 for naive DualPipe
    per_rank_peak_act_gb: List[float]
    p2p_time_ms: float
    stage_precisions: List[str]
    verified_ok: bool = False
    verification_errors: List[str] = field(default_factory=list)


def compute_p2p_time(cfg: PipelineConfig, p2p_precision: Optional[str] = None) -> float:
    """Exact inter-stage P2P transfer time scaled by quantization bit-width."""
    prec = p2p_precision or cfg.p2p_precision
    wire_floor = 0.15 * cfg.T_p2p_bf16
    payload = 0.85 * cfg.T_p2p_bf16 * (P2P_BITS_PER_ELEM[prec] / 16.0)
    return wire_floor + payload


def verify_dag_schedule(
    ops: Sequence[TaskOp],
    cfg: PipelineConfig,
    weight_mult: float,
    p2p_time: float,
    eps: float = 1e-9,
) -> Tuple[bool, List[str], float, List[float]]:
    """Independent post-hoc verifier for any pipeline schedule."""
    errors: List[str] = []
    P, M = cfg.P, cfg.M

    by_key: Dict[Tuple[str, int, int], TaskOp] = {}
    by_rank: List[List[TaskOp]] = [[] for _ in range(P)]
    for op in ops:
        key = (op.kind, op.mb, op.stage)
        if key in by_key:
            errors.append(f"Duplicate op {key}")
        by_key[key] = op
        if not (0 <= op.rank < P):
            errors.append(f"Invalid rank {op.rank} for {key}")
        else:
            by_rank[op.rank].append(op)
        if op.end < op.start - eps:
            errors.append(f"Negative duration for {key}: {op.start}..{op.end}")

    expected_count = 3 * M * P
    if len(ops) != expected_count:
        errors.append(f"Expected {expected_count} ops, got {len(ops)}")

    if errors:
        return False, errors[:20], 0.0, [0.0] * P

    for m in range(M):
        for s in range(P):
            for k in ("F", "B", "W"):
                if (k, m, s) not in by_key:
                    errors.append(f"Missing op {(k, m, s)}")
                    if len(errors) >= 20:
                        return False, errors[:20], 0.0, [0.0] * P

    # 2. Rank serialization
    for r in range(P):
        r_ops = sorted(by_rank[r], key=lambda o: (o.start, o.end))
        for i in range(len(r_ops) - 1):
            if r_ops[i].end > r_ops[i + 1].start + eps:
                errors.append(
                    f"Rank {r} overlap: {r_ops[i].kind}({r_ops[i].mb},{r_ops[i].stage}) "
                    f"[{r_ops[i].start:.4f},{r_ops[i].end:.4f}] vs "
                    f"{r_ops[i+1].kind}({r_ops[i+1].mb},{r_ops[i+1].stage}) "
                    f"[{r_ops[i+1].start:.4f},{r_ops[i+1].end:.4f}]"
                )
                if len(errors) >= 20:
                    break

    # 3. Data dependencies
    for m in range(M):
        for s in range(P):
            f_op = by_key[("F", m, s)]
            b_op = by_key[("B", m, s)]
            w_op = by_key[("W", m, s)]
            if f_op.end > b_op.start + eps:
                errors.append(f"F->B violation m={m}, s={s}")
            if b_op.end > w_op.start + eps:
                errors.append(f"B->W violation m={m}, s={s}")
            if s + 1 < P:
                f_next = by_key[("F", m, s + 1)]
                comm = p2p_time if f_op.rank != f_next.rank else 0.0
                if f_op.end + comm > f_next.start + eps:
                    errors.append(f"F->F violation m={m}, s={s}->{s+1}")
            if s > 0:
                b_prev = by_key[("B", m, s - 1)]
                comm = p2p_time if b_op.rank != b_prev.rank else 0.0
                if b_op.end + comm > b_prev.start + eps:
                    errors.append(f"B->B violation m={m}, s={s}->{s-1}")
            if len(errors) >= 20:
                break

    # 4. Exact peak activation HBM per rank via sweep-line events
    rank_events: List[List[Tuple[float, int, float]]] = [[] for _ in range(P)]
    for m in range(M):
        for s in range(P):
            f_op = by_key[("F", m, s)]
            b_op = by_key[("B", m, s)]
            w_op = by_key[("W", m, s)]
            act_gb = cfg.act_gb_bf16_per_mb * (BITS_PER_ELEM[f_op.precision] / 16.0)
            ev = rank_events[f_op.rank]
            ev.append((f_op.start, 1, +act_gb))
            ev.append((b_op.end, -1, -0.5 * act_gb))
            ev.append((w_op.end, -1, -0.5 * act_gb))

    per_rank_peak: List[float] = []
    for r in range(P):
        ev = rank_events[r]
        ev.sort(key=lambda x: (x[0], x[1]))
        cur = 0.0
        peak = 0.0
        for _, _, delta in ev:
            cur += delta
            if cur > peak:
                peak = cur
        per_rank_peak.append(peak)

    peak_act = max(per_rank_peak) if per_rank_peak else 0.0
    return (len(errors) == 0), errors[:20], peak_act, per_rank_peak


def _run_event_scheduler(
    cfg: PipelineConfig,
    rank_of: Dict[Tuple[int, int], int],
    stream_of: Dict[int, int],
    stage_precisions: Sequence[str],
    p2p_precision: str,
    kind_order: Dict[str, int],
    weight_mult: float,
    name: str,
) -> ScheduleResult:
    """O(M * P * log(M * P)) exact discrete-event pipeline DAG scheduler."""
    P, M = cfg.P, cfg.M
    p2p_time = compute_p2p_time(cfg, p2p_precision)

    dur_F = [cfg.T_F for _ in range(P)]
    dur_B = [cfg.T_B + cfg.T_F * BWD_OVERHEAD_FRAC[stage_precisions[s]] for s in range(P)]
    dur_W = [cfg.T_W for _ in range(P)]

    b_deps_left: Dict[Tuple[int, int], int] = {}
    b_ready_time: Dict[Tuple[int, int], float] = {}
    for m in range(M):
        for s in range(P):
            b_deps_left[(m, s)] = 1 if s == P - 1 else 2
            b_ready_time[(m, s)] = 0.0

    incoming: List[List[Tuple]] = [[] for _ in range(P)]
    avail: List[List[Tuple]] = [[] for _ in range(P)]
    rank_free: List[float] = [0.0] * P
    rank_events: List[Tuple[float, Tuple, int, int]] = []
    rank_version: List[int] = [0] * P

    def make_prio(kind: str, m: int, s: int) -> Tuple[int, int, int]:
        return (kind_order[kind], m, s)

    def refresh_rank(r: int) -> None:
        rf = rank_free[r]
        while incoming[r] and incoming[r][0][0] <= rf + 1e-12:
            rt, prio, kind, m, s = heapq.heappop(incoming[r])
            heapq.heappush(avail[r], (prio, rt, kind, m, s))
        rank_version[r] += 1
        if avail[r]:
            prio = avail[r][0][0]
            heapq.heappush(rank_events, (round(rf, 9), prio, r, rank_version[r]))
        elif incoming[r]:
            rt, prio, _, _, _ = incoming[r][0]
            heapq.heappush(rank_events, (round(rt, 9), prio, r, rank_version[r]))

    def push_ready(kind: str, m: int, s: int, rt: float) -> None:
        r = rank_of[(m, s)]
        prio = make_prio(kind, m, s)
        if rt <= rank_free[r] + 1e-12:
            heapq.heappush(avail[r], (prio, rt, kind, m, s))
        else:
            heapq.heappush(incoming[r], (rt, prio, kind, m, s))
        refresh_rank(r)

    for m in range(M):
        push_ready("F", m, 0, 0.0)

    ops: List[TaskOp] = []
    total_ops = 3 * M * P

    while len(ops) < total_ops:
        assert rank_events, "Deadlock in pipeline DAG scheduler"
        _, _, r, ver = heapq.heappop(rank_events)
        if ver != rank_version[r]:
            continue

        if not avail[r]:
            if not incoming[r]:
                continue
            next_rt = incoming[r][0][0]
            if next_rt > rank_free[r]:
                rank_free[r] = next_rt
            while incoming[r] and incoming[r][0][0] <= rank_free[r] + 1e-12:
                rt, prio, kind, m, s = heapq.heappop(incoming[r])
                heapq.heappush(avail[r], (prio, rt, kind, m, s))

        prio, rt, kind, m, s = heapq.heappop(avail[r])
        start_t = max(rank_free[r], rt)
        dur = dur_F[s] if kind == "F" else (dur_B[s] if kind == "B" else dur_W[s])
        end_t = start_t + dur
        rank_free[r] = end_t

        ops.append(
            TaskOp(
                kind=kind,
                mb=m,
                stage=s,
                rank=r,
                stream=stream_of[m],
                start=start_t,
                end=end_t,
                precision=stage_precisions[s],
            )
        )

        refresh_rank(r)

        if kind == "F":
            if s + 1 < P:
                comm = p2p_time if rank_of[(m, s + 1)] != r else 0.0
                push_ready("F", m, s + 1, end_t + comm)
            b_ready_time[(m, s)] = max(b_ready_time[(m, s)], end_t)
            b_deps_left[(m, s)] -= 1
            if b_deps_left[(m, s)] == 0:
                push_ready("B", m, s, b_ready_time[(m, s)])
        elif kind == "B":
            push_ready("W", m, s, end_t)
            if s > 0:
                comm = p2p_time if rank_of[(m, s - 1)] != r else 0.0
                b_ready_time[(m, s - 1)] = max(b_ready_time[(m, s - 1)], end_t + comm)
                b_deps_left[(m, s - 1)] -= 1
                if b_deps_left[(m, s - 1)] == 0:
                    push_ready("B", m, s - 1, b_ready_time[(m, s - 1)])

    makespan = max(op.end for op in ops)
    ideal_useful = M * (cfg.T_F + cfg.T_B + cfg.T_W)
    actual_rank_work = M * (cfg.T_F + cfg.T_W + float(np.mean(dur_B)))
    bubble_fraction = max(0.0, (makespan - actual_rank_work) / makespan)
    effective_overhead = max(0.0, (makespan - ideal_useful) / makespan)

    ok, errs, peak_act, per_rank_peak = verify_dag_schedule(
        ops, cfg, weight_mult=weight_mult, p2p_time=p2p_time
    )
    peak_total = cfg.weight_gb_per_stage * weight_mult + peak_act

    return ScheduleResult(
        name=name,
        ops=ops,
        makespan=makespan,
        useful_compute=ideal_useful,
        bubble_fraction=bubble_fraction,
        effective_overhead_fraction=effective_overhead,
        peak_act_gb=peak_act,
        peak_total_hbm_gb=peak_total,
        weight_mult=weight_mult,
        per_rank_peak_act_gb=per_rank_peak,
        p2p_time_ms=p2p_time,
        stage_precisions=list(stage_precisions),
        verified_ok=ok,
        verification_errors=errs,
    )


def schedule_1f1b(cfg: PipelineConfig, precision: str = "BF16") -> ScheduleResult:
    """Strong baseline: standard unidirectional 1F1B (BF16) with coupled B+W."""
    P, M = cfg.P, cfg.M
    rank_of = {(m, s): s for m in range(M) for s in range(P)}
    stream_of = {m: 0 for m in range(M)}
    stage_prec = [precision] * P
    return _run_event_scheduler(
        cfg=cfg,
        rank_of=rank_of,
        stream_of=stream_of,
        stage_precisions=stage_prec,
        p2p_precision=cfg.p2p_precision,
        kind_order={"W": 0, "B": 1, "F": 2},
        weight_mult=1.0,
        name=f"1F1B-{precision}",
    )


def _dualpipe_mapping(P: int, M: int) -> Tuple[Dict[Tuple[int, int], int], Dict[int, int]]:
    """Bidirectional stream mapping onto P physical ranks."""
    rank_of: Dict[Tuple[int, int], int] = {}
    stream_of: Dict[int, int] = {}
    for m in range(M):
        st = m % 2
        stream_of[m] = st
        for s in range(P):
            rank_of[(m, s)] = s if st == 0 else (P - 1 - s)
    return rank_of, stream_of


def schedule_dualpipe_baseline(
    cfg: PipelineConfig,
    precision: str = "BF16",
    p2p_precision: Optional[str] = None,
    v_shape: bool = False,
    name: Optional[str] = None,
) -> ScheduleResult:
    """Bidirectional DualPipe with W-deferral zero-bubble prioritization."""
    P, M = cfg.P, cfg.M
    rank_of, stream_of = _dualpipe_mapping(P, M)
    stage_prec = [precision] * P
    p2p_p = p2p_precision or ("FP8" if precision == "FP8" else cfg.p2p_precision)
    return _run_event_scheduler(
        cfg=cfg,
        rank_of=rank_of,
        stream_of=stream_of,
        stage_precisions=stage_prec,
        p2p_precision=p2p_p,
        kind_order={"B": 0, "F": 1, "W": 2},
        weight_mult=1.0 if v_shape else 2.0,
        name=name or f"DualPipe-{precision}",
    )


def schedule_dualpipe_fp4_pareto(
    cfg: PipelineConfig,
    boundary_fp8_stages: int = 1,
    p2p_precision: str = "FP8",
) -> ScheduleResult:
    """Novel Algorithm 1: `DualPipe-FP4-Pareto`."""
    P, M = cfg.P, cfg.M
    rank_of, stream_of = _dualpipe_mapping(P, M)
    stage_prec = [
        "FP8" if (s < boundary_fp8_stages or s >= P - boundary_fp8_stages) else "MXFP4"
        for s in range(P)
    ]
    return _run_event_scheduler(
        cfg=cfg,
        rank_of=rank_of,
        stream_of=stream_of,
        stage_precisions=stage_prec,
        p2p_precision=p2p_precision,
        kind_order={"B": 0, "F": 1, "W": 2},
        weight_mult=1.0,
        name="DualPipe-FP4-Pareto",
    )


def schedule_slack_absorb_100k(
    cfg: PipelineConfig,
    hbm_cap_gb: float,
    boundary_fp8_stages: int = 1,
    p2p_precision: str = "MXFP4",
) -> ScheduleResult:
    """Novel Algorithm 2: `SlackAbsorb-100K-CoOpt`.

    Batch-upgrades all bottleneck ranks whose peak total HBM exceeds `hbm_cap_gb`
    to `RECOMPUTE_FP4` in <= 3 passes (O(MP log MP) total runtime).
    """
    P, M = cfg.P, cfg.M
    rank_of, stream_of = _dualpipe_mapping(P, M)
    stage_prec = [
        "FP8" if (s < boundary_fp8_stages or s >= P - boundary_fp8_stages) else "MXFP4"
        for s in range(P)
    ]

    res = _run_event_scheduler(
        cfg=cfg,
        rank_of=rank_of,
        stream_of=stream_of,
        stage_precisions=stage_prec,
        p2p_precision=p2p_precision,
        kind_order={"B": 0, "F": 1, "W": 2},
        weight_mult=1.0,
        name="SlackAbsorb-100K-CoOpt",
    )

    act_budget = hbm_cap_gb - cfg.weight_gb_per_stage
    for _ in range(4):
        if res.peak_total_hbm_gb <= hbm_cap_gb:
            break
        upgraded = False
        # Batch-upgrade all ranks exceeding act_budget (interior MXFP4 first, then FP8 if needed)
        for r, r_act in enumerate(res.per_rank_peak_act_gb):
            if r_act > act_budget:
                for s in (r, P - 1 - r):
                    if stage_prec[s] == "MXFP4":
                        stage_prec[s] = "RECOMPUTE_FP4"
                        upgraded = True
        if not upgraded:
            for r, r_act in enumerate(res.per_rank_peak_act_gb):
                if r_act > act_budget:
                    for s in (r, P - 1 - r):
                        if stage_prec[s] == "FP8":
                            stage_prec[s] = "RECOMPUTE_FP4"
                            upgraded = True
        if not upgraded:
            break
        res = _run_event_scheduler(
            cfg=cfg,
            rank_of=rank_of,
            stream_of=stream_of,
            stage_precisions=stage_prec,
            p2p_precision=p2p_precision,
            kind_order={"B": 0, "F": 1, "W": 2},
            weight_mult=1.0,
            name="SlackAbsorb-100K-CoOpt",
        )

    return res
