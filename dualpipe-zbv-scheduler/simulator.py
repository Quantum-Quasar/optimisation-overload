"""Exact dependency-graph discrete-event simulator for pipeline parallelism schedules.

Supports:
- Arbitrary P ranks, V virtual chunks per rank (S = P * V logical stages), M microbatches.
- Split F, B, W operations as well as fused BW (1F1B) and overlapped F&B (DualPipe / DualPipeV).
- Heterogeneous per-stage compute times, MoE All-to-All communication latencies,
  intra-microbatch comm overlap factor, F&B SM contention factor, and inter-rank P2P latency.
- Independent post-hoc verification of:
  1. Exact synchronous SGD completeness (every (m, s) executes F, B, W once).
  2. Strict forward/backward/weight-gradient data-dependency constraints.
  3. Rank serialization (no illegal compute overlaps).
  4. Exact per-rank peak activation memory (in full-stage activation units).
  5. Bubble fraction, makespan, throughput, P2P volume, and weight memory multiplier.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class StageProfile:
    """Timing and memory profile for a single logical pipeline stage."""
    stage_id: int
    rank: int
    # Compute times (e.g., attention + MLP/MoE GEMMs)
    t_f_comp: float = 1.0
    t_b_comp: float = 1.0
    t_w_comp: float = 1.0
    # Cross-node MoE All-to-All communication times (dispatch + combine)
    t_f_comm: float = 0.0
    t_b_comm: float = 0.0
    # Activation memory footprint of this stage in full-stage units (1.0 / V)
    act_mem: float = 1.0


@dataclass(frozen=True)
class WorkloadConfig:
    """Complete hardware + model workload configuration for a pipeline run."""
    pp: int
    num_microbatches: int
    num_chunks: int = 1  # V: logical stages per rank
    p2p_latency: float = 0.0
    # Fraction of MoE All-to-All comm hidden within a single microbatch (solo F or B)
    intra_comm_overlap: float = 0.0
    # Extra compute overhead when overlapping F&B on the same rank (SM / memory bus contention)
    fb_contention: float = 0.0
    # Weight memory multiplier (1.0 for 1F1B/ZB-H1/ZB-V/DualPipeV, 2.0 for DualPipe)
    weight_mem_multiplier: float = 1.0
    # Per-stage profiles (length = pp * num_chunks for standard/V-shape; for DualPipe,
    # stage_profiles has length pp and dualpipe_dir1_rank(s) = pp - 1 - s)
    stage_profiles: Tuple[StageProfile, ...] = ()
    # Optional per-microbatch direction map for bidirectional schedules (DualPipe)
    # 0 = rank 0 -> P-1, 1 = rank P-1 -> 0
    mb_directions: Optional[Tuple[int, ...]] = None

    @property
    def num_stages(self) -> int:
        return len(self.stage_profiles)

    def stage_rank(self, mb: int, stage: int) -> int:
        if self.mb_directions is not None and self.mb_directions[mb] == 1:
            return self.pp - 1 - self.stage_profiles[stage].rank
        return self.stage_profiles[stage].rank

    def solo_duration(self, kind: str, stage: int) -> float:
        sp = self.stage_profiles[stage]
        exposed = 1.0 - self.intra_comm_overlap
        if kind == "F":
            return sp.t_f_comp + exposed * sp.t_f_comm
        elif kind == "B":
            return sp.t_b_comp + exposed * sp.t_b_comm
        elif kind == "W":
            return sp.t_w_comp
        elif kind == "BW":
            return sp.t_b_comp + exposed * sp.t_b_comm + sp.t_w_comp
        raise ValueError(f"Unknown op kind: {kind}")

    def overlapped_fb_duration(self, f_stage: int, b_stage: int, include_w: bool = False) -> float:
        """Duration of an overlapped F&B (or F&BW) pair on the same rank.

        In DualPipe / DualPipeV, F's MoE All-to-All overlaps with B's compute,
        and B's MoE All-to-All overlaps with F's compute. Compute streams serialize
        on the GPU SMs, while communication runs concurrently on RDMA/NVLink engines.
        """
        sf = self.stage_profiles[f_stage]
        sb = self.stage_profiles[b_stage]
        total_comp = sf.t_f_comp + sb.t_b_comp + (sb.t_w_comp if include_w else 0.0)
        total_comm = sf.t_f_comm + sb.t_b_comm
        if total_comm == 0.0:
            # Dense model (no MoE comm): F&B provides no comm hiding, only contention if any
            return (1.0 + self.fb_contention) * total_comp
        return (1.0 + self.fb_contention) * max(total_comp, total_comm)


def make_uniform_workload(
    pp: int,
    num_microbatches: int,
    num_chunks: int = 1,
    t_f: float = 1.0,
    t_b: float = 1.0,
    t_w: float = 1.0,
    t_f_comm: float = 0.0,
    t_b_comm: float = 0.0,
    p2p_latency: float = 0.0,
    intra_comm_overlap: float = 0.0,
    fb_contention: float = 0.0,
    placement: str = "linear",  # "linear", "interleaved", "v_shape", "dualpipe"
    emb_overhead: float = 0.0,
    head_overhead: float = 0.0,
    moe_skew: float = 0.0,
) -> WorkloadConfig:
    """Build a WorkloadConfig with normalized total model compute across placement modes.

    Total per-microbatch compute across all logical stages is always:
        sum_s T_F(s) = pp * t_f (plus emb/head/skew adjustments)
    so 1F1B (V=1), ZB-V (V=2), DualPipe (V=1, 2x weights), and DualPipeV (V=2)
    are compared on an exact iso-FLOPs, iso-layer basis.
    """
    if placement == "dualpipe":
        num_chunks = 1
        weight_mult = 2.0
        mb_dirs = tuple(0 if m < num_microbatches // 2 else 1 for m in range(num_microbatches))
    else:
        weight_mult = 1.0
        mb_dirs = None

    total_stages = pp * num_chunks
    scale = 1.0 / num_chunks
    profiles: List[StageProfile] = []

    for s in range(total_stages):
        if placement in ("linear", "dualpipe"):
            rank = s
        elif placement == "interleaved":
            rank = s % pp
        elif placement == "v_shape":
            # Chunk 0: 0 -> P-1; Chunk 1: P-1 -> 0
            chunk = s // pp
            pos = s % pp
            rank = pos if (chunk % 2 == 0) else (pp - 1 - pos)
        else:
            raise ValueError(f"Unknown placement: {placement}")

        # Stage-level compute and comm multipliers
        comp_mult = 1.0
        comm_mult = 1.0

        # Embedding overhead on first logical stage, LM-head overhead on last logical stage
        if s == 0 and emb_overhead > 0.0:
            # Embedding adds compute proportional to a full stage
            comp_mult += emb_overhead * num_chunks
        if s == total_stages - 1 and head_overhead > 0.0:
            comp_mult += head_overhead * num_chunks

        # Deterministic MoE expert load skew across stages (middle stages hotter)
        if moe_skew > 0.0 and total_stages > 1:
            # Smooth deterministic skew pattern with mean ~ 1.0 and peak (1 + moe_skew)
            # Peaks at middle stages where MoE routing skew is highest
            norm_pos = (s / (total_stages - 1)) - 0.5  # [-0.5, 0.5]
            # Cosine-like bump centered at middle stage, shifted to keep average >= 1
            skew_factor = moe_skew * (1.0 - 4.0 * norm_pos * norm_pos)
            comp_mult += skew_factor
            comm_mult += skew_factor

        profiles.append(
            StageProfile(
                stage_id=s,
                rank=rank,
                t_f_comp=t_f * scale * comp_mult,
                t_b_comp=t_b * scale * comp_mult,
                t_w_comp=t_w * scale * comp_mult,
                t_f_comm=t_f_comm * scale * comm_mult,
                t_b_comm=t_b_comm * scale * comm_mult,
                act_mem=scale,
            )
        )

    return WorkloadConfig(
        pp=pp,
        num_microbatches=num_microbatches,
        num_chunks=num_chunks,
        p2p_latency=p2p_latency,
        intra_comm_overlap=intra_comm_overlap,
        fb_contention=fb_contention,
        weight_mem_multiplier=weight_mult,
        stage_profiles=tuple(profiles),
        mb_directions=mb_dirs,
    )


@dataclass(frozen=True)
class ScheduledOp:
    """An operation queued on a specific rank."""
    kind: str  # "F", "B", "W", "BW", "FB", "FBW"
    mb: int
    stage: int
    # For overlapped FB / FBW ops:
    b_mb: int = -1
    b_stage: int = -1


@dataclass(frozen=True)
class ExecutedEvent:
    """A concrete timestamped execution event on a rank."""
    rank: int
    kind: str  # "F", "B", "W", "BW", "FB", "FBW"
    mb: int
    stage: int
    start: float
    end: float
    b_mb: int = -1
    b_stage: int = -1


@dataclass
class SimulationResult:
    """Complete trace and verified metrics for a simulated pipeline schedule."""
    schedule_name: str
    config: WorkloadConfig
    events: List[ExecutedEvent]
    makespan: float
    ideal_compute_time: float
    ideal_solo_time: float
    bubble_fraction: float  # (makespan - ideal_solo_time) / makespan
    effective_bubble_vs_comp: float  # (makespan - ideal_compute_time) / makespan
    peak_activation_mem: float  # Max across ranks in full-stage units
    per_rank_peak_act: List[float]
    weight_mem_multiplier: float
    p2p_transfers: int
    verified: bool = False
    verification_errors: List[str] = field(default_factory=list)


class DeadlockError(RuntimeError):
    """Raised when a static rank queue cannot progress due to cyclic dependencies."""


def simulate_rank_queues(
    schedule_name: str,
    config: WorkloadConfig,
    rank_queues: Sequence[Sequence[ScheduledOp]],
) -> SimulationResult:
    """Execute per-rank operation queues via exact discrete-event DAG simulation."""
    pp = config.pp
    num_stages = config.num_stages
    assert len(rank_queues) == pp, f"Expected {pp} rank queues, got {len(rank_queues)}"

    # Sanity-check rank assignments
    for r in range(pp):
        for op in rank_queues[r]:
            if op.kind in ("F", "B", "W", "BW"):
                exp_r = config.stage_rank(op.mb, op.stage)
                if exp_r != r:
                    raise ValueError(
                        f"{schedule_name}: op {op} placed on rank {r}, expected rank {exp_r}"
                    )
            elif op.kind in ("FB", "FBW"):
                exp_rf = config.stage_rank(op.mb, op.stage)
                exp_rb = config.stage_rank(op.b_mb, op.b_stage)
                if exp_rf != r or exp_rb != r:
                    raise ValueError(
                        f"{schedule_name}: overlapped op {op} on rank {r}, "
                        f"expected F@{exp_rf}, B@{exp_rb}"
                    )

    idx = [0] * pp
    rank_free = [0.0] * pp
    done_time: Dict[Tuple[str, int, int], float] = {}
    events: List[ExecutedEvent] = []
    p2p_transfers = 0

    def p2p_cost(mb: int, s_from: int, s_to: int) -> float:
        r_from = config.stage_rank(mb, s_from)
        r_to = config.stage_rank(mb, s_to)
        return config.p2p_latency if r_from != r_to else 0.0

    def op_ready_time(op: ScheduledOp) -> Optional[float]:
        if op.kind == "F":
            if op.stage == 0:
                return 0.0
            prev = ("F", op.mb, op.stage - 1)
            if prev not in done_time:
                return None
            return done_time[prev] + p2p_cost(op.mb, op.stage - 1, op.stage)
        elif op.kind in ("B", "BW"):
            f_key = ("F", op.mb, op.stage)
            if f_key not in done_time:
                return None
            t = done_time[f_key]
            if op.stage < num_stages - 1:
                next_b = ("B", op.mb, op.stage + 1)
                if next_b not in done_time:
                    return None
                t = max(t, done_time[next_b] + p2p_cost(op.mb, op.stage + 1, op.stage))
            return t
        elif op.kind == "W":
            b_key = ("B", op.mb, op.stage)
            if b_key not in done_time:
                return None
            return done_time[b_key]
        elif op.kind in ("FB", "FBW"):
            # Both F(mb, stage) and B(b_mb, b_stage) must be ready
            tf = op_ready_time(ScheduledOp("F", op.mb, op.stage))
            if tf is None:
                return None
            tb = op_ready_time(ScheduledOp("B", op.b_mb, op.b_stage))
            if tb is None:
                return None
            return max(tf, tb)
        raise ValueError(f"Unknown op kind: {op.kind}")

    total_ops = sum(len(q) for q in rank_queues)
    executed = 0

    # Priority queue of (start_time, rank, op_idx)
    while executed < total_ops:
        ready_candidates: List[Tuple[float, int]] = []
        for r in range(pp):
            if idx[r] < len(rank_queues[r]):
                op = rank_queues[r][idx[r]]
                rt = op_ready_time(op)
                if rt is not None:
                    st = max(rank_free[r], rt)
                    ready_candidates.append((st, r))

        if not ready_candidates:
            stuck = {
                r: rank_queues[r][idx[r]]
                for r in range(pp)
                if idx[r] < len(rank_queues[r])
            }
            raise DeadlockError(
                f"{schedule_name}: Deadlock after {executed}/{total_ops} ops. Stuck heads: {stuck}"
            )

        # Fire the earliest-starting ready operation
        start_time, r = min(ready_candidates)
        op = rank_queues[r][idx[r]]
        idx[r] += 1
        executed += 1

        if op.kind in ("F", "B", "W", "BW"):
            dur = config.solo_duration(op.kind, op.stage)
        elif op.kind == "FB":
            dur = config.overlapped_fb_duration(op.stage, op.b_stage, include_w=False)
        elif op.kind == "FBW":
            dur = config.overlapped_fb_duration(op.stage, op.b_stage, include_w=True)
        else:
            raise ValueError(op.kind)

        end_time = start_time + dur
        rank_free[r] = end_time

        events.append(
            ExecutedEvent(
                rank=r,
                kind=op.kind,
                mb=op.mb,
                stage=op.stage,
                start=start_time,
                end=end_time,
                b_mb=op.b_mb,
                b_stage=op.b_stage,
            )
        )

        # Record completions & count inter-rank P2P transfers
        if op.kind == "F":
            done_time[("F", op.mb, op.stage)] = end_time
            if op.stage > 0 and config.stage_rank(op.mb, op.stage - 1) != r:
                p2p_transfers += 1
        elif op.kind == "B":
            done_time[("B", op.mb, op.stage)] = end_time
            if op.stage < num_stages - 1 and config.stage_rank(op.mb, op.stage + 1) != r:
                p2p_transfers += 1
        elif op.kind == "W":
            done_time[("W", op.mb, op.stage)] = end_time
        elif op.kind == "BW":
            done_time[("B", op.mb, op.stage)] = end_time
            done_time[("W", op.mb, op.stage)] = end_time
            if op.stage < num_stages - 1 and config.stage_rank(op.mb, op.stage + 1) != r:
                p2p_transfers += 1
        elif op.kind == "FB":
            done_time[("F", op.mb, op.stage)] = end_time
            done_time[("B", op.b_mb, op.b_stage)] = end_time
            if op.stage > 0 and config.stage_rank(op.mb, op.stage - 1) != r:
                p2p_transfers += 1
            if op.b_stage < num_stages - 1 and config.stage_rank(op.b_mb, op.b_stage + 1) != r:
                p2p_transfers += 1
        elif op.kind == "FBW":
            done_time[("F", op.mb, op.stage)] = end_time
            done_time[("B", op.b_mb, op.b_stage)] = end_time
            done_time[("W", op.b_mb, op.b_stage)] = end_time
            if op.stage > 0 and config.stage_rank(op.mb, op.stage - 1) != r:
                p2p_transfers += 1
            if op.b_stage < num_stages - 1 and config.stage_rank(op.b_mb, op.b_stage + 1) != r:
                p2p_transfers += 1

    makespan = max((e.end for e in events), default=0.0)

    # Ideal per-rank work (average across ranks)
    total_comp_work = sum(
        config.stage_profiles[s].t_f_comp
        + config.stage_profiles[s].t_b_comp
        + config.stage_profiles[s].t_w_comp
        for s in range(num_stages)
    ) * config.num_microbatches
    ideal_compute_time = total_comp_work / pp

    total_solo_work = sum(
        config.solo_duration("F", s)
        + config.solo_duration("B", s)
        + config.solo_duration("W", s)
        for s in range(num_stages)
    ) * config.num_microbatches
    ideal_solo_time = total_solo_work / pp

    bubble_fraction = (makespan - ideal_solo_time) / makespan if makespan > 0 else 0.0
    effective_bubble_vs_comp = (makespan - ideal_compute_time) / makespan if makespan > 0 else 0.0

    # Compute exact per-rank peak activation memory
    per_rank_peak_act = compute_peak_activation_memory(config, events)
    peak_activation_mem = max(per_rank_peak_act) if per_rank_peak_act else 0.0

    res = SimulationResult(
        schedule_name=schedule_name,
        config=config,
        events=events,
        makespan=makespan,
        ideal_compute_time=ideal_compute_time,
        ideal_solo_time=ideal_solo_time,
        bubble_fraction=bubble_fraction,
        effective_bubble_vs_comp=effective_bubble_vs_comp,
        peak_activation_mem=peak_activation_mem,
        per_rank_peak_act=per_rank_peak_act,
        weight_mem_multiplier=config.weight_mem_multiplier,
        p2p_transfers=p2p_transfers,
    )
    verify_schedule(res)
    return res


def compute_peak_activation_memory(
    config: WorkloadConfig,
    events: Sequence[ExecutedEvent],
) -> List[float]:
    """Compute exact peak live activation memory per rank (in full-stage units).

    Conservative ZB-PP / DualPipeV accounting:
    - Activation for (mb, stage) is allocated at F start (+act_mem).
    - Activation is freed at W end (or BW / FBW end) (-act_mem).
    At identical timestamps, frees are processed before allocations only if they
    belong to strictly earlier sequential ops; for an FBW event, F allocates at start
    and W frees at end (so both are live during the overlapped FBW slot).
    """
    pp = config.pp
    deltas_by_rank: List[List[Tuple[float, int, float]]] = [[] for _ in range(pp)]
    for e in events:
        if e.kind == "F":
            mem = config.stage_profiles[e.stage].act_mem
            deltas_by_rank[e.rank].append((e.start, 1, +mem))
        elif e.kind in ("W", "BW"):
            mem = config.stage_profiles[e.stage].act_mem
            deltas_by_rank[e.rank].append((e.end, 0, -mem))
        elif e.kind == "FB":
            mem_f = config.stage_profiles[e.stage].act_mem
            deltas_by_rank[e.rank].append((e.start, 1, +mem_f))
        elif e.kind == "FBW":
            mem_f = config.stage_profiles[e.stage].act_mem
            mem_b = config.stage_profiles[e.b_stage].act_mem
            deltas_by_rank[e.rank].append((e.start, 1, +mem_f))
            deltas_by_rank[e.rank].append((e.end, 0, -mem_b))

    peaks: List[float] = []
    for r in range(pp):
        # Sort by (timestamp, priority: 0=free before 1=alloc at boundary)
        deltas_by_rank[r].sort(key=lambda x: (x[0], x[1]))
        cur = 0.0
        peak = 0.0
        for _, _, dm in deltas_by_rank[r]:
            cur += dm
            if cur > peak:
                peak = cur
        peaks.append(round(peak, 6))
    return peaks


def verify_schedule(res: SimulationResult, eps: float = 1e-9) -> bool:
    """Independent post-hoc verifier for DAG dependencies, serialization, and SGD equivalence."""
    config = res.config
    errors: List[str] = []

    # 1. Check rank serialization (no overlapping events on the same rank)
    by_rank: List[List[ExecutedEvent]] = [[] for _ in range(config.pp)]
    for e in res.events:
        by_rank[e.rank].append(e)

    for r in range(config.pp):
        evs = sorted(by_rank[r], key=lambda x: (x.start, x.end))
        for i in range(1, len(evs)):
            if evs[i].start + eps < evs[i - 1].end:
                errors.append(
                    f"Rank {r} overlap: {evs[i-1]} overlaps {evs[i]}"
                )

    # 2. Extract atomic (F, B, W) start/end intervals and check exact completeness
    f_times: Dict[Tuple[int, int], Tuple[float, float]] = {}
    b_times: Dict[Tuple[int, int], Tuple[float, float]] = {}
    w_times: Dict[Tuple[int, int], Tuple[float, float]] = {}

    for e in res.events:
        if e.kind == "F":
            key = (e.mb, e.stage)
            if key in f_times:
                errors.append(f"Duplicate F{key}")
            f_times[key] = (e.start, e.end)
        elif e.kind == "B":
            key = (e.mb, e.stage)
            if key in b_times:
                errors.append(f"Duplicate B{key}")
            b_times[key] = (e.start, e.end)
        elif e.kind == "W":
            key = (e.mb, e.stage)
            if key in w_times:
                errors.append(f"Duplicate W{key}")
            w_times[key] = (e.start, e.end)
        elif e.kind == "BW":
            key = (e.mb, e.stage)
            if key in b_times or key in w_times:
                errors.append(f"Duplicate BW{key}")
            b_times[key] = (e.start, e.end)
            w_times[key] = (e.start, e.end)
        elif e.kind == "FB":
            fk = (e.mb, e.stage)
            bk = (e.b_mb, e.b_stage)
            if fk == bk:
                errors.append(f"Illegal self-overlap FB on same {fk}")
            if fk in f_times:
                errors.append(f"Duplicate F{fk}")
            if bk in b_times:
                errors.append(f"Duplicate B{bk}")
            f_times[fk] = (e.start, e.end)
            b_times[bk] = (e.start, e.end)
        elif e.kind == "FBW":
            fk = (e.mb, e.stage)
            bk = (e.b_mb, e.b_stage)
            if fk == bk:
                errors.append(f"Illegal self-overlap FBW on same {fk}")
            if fk in f_times:
                errors.append(f"Duplicate F{fk}")
            if bk in b_times or bk in w_times:
                errors.append(f"Duplicate BW{bk}")
            f_times[fk] = (e.start, e.end)
            b_times[bk] = (e.start, e.end)
            w_times[bk] = (e.start, e.end)

    expected_keys = {
        (m, s)
        for m in range(config.num_microbatches)
        for s in range(config.num_stages)
    }
    if set(f_times.keys()) != expected_keys:
        errors.append(
            f"F completeness mismatch: got {len(f_times)}, expected {len(expected_keys)}"
        )
    if set(b_times.keys()) != expected_keys:
        errors.append(
            f"B completeness mismatch: got {len(b_times)}, expected {len(expected_keys)}"
        )
    if set(w_times.keys()) != expected_keys:
        errors.append(
            f"W completeness mismatch: got {len(w_times)}, expected {len(expected_keys)}"
        )

    # 3. Verify all data-dependency constraints
    if not errors:
        for m in range(config.num_microbatches):
            for s in range(config.num_stages):
                fs, fe = f_times[(m, s)]
                bs, be = b_times[(m, s)]
                ws, we = w_times[(m, s)]

                # F(m, s-1) -> F(m, s)
                if s > 0:
                    _, prev_fe = f_times[(m, s - 1)]
                    p2p = (
                        config.p2p_latency
                        if config.stage_rank(m, s - 1) != config.stage_rank(m, s)
                        else 0.0
                    )
                    if fs + eps < prev_fe + p2p:
                        errors.append(
                            f"F dep violated: F({m},{s}) starts {fs} < F({m},{s-1}) end {prev_fe}+{p2p}"
                        )

                # F(m, s) -> B(m, s)
                if bs + eps < fe:
                    errors.append(
                        f"F->B dep violated: B({m},{s}) starts {bs} < F({m},{s}) end {fe}"
                    )

                # B(m, s+1) -> B(m, s)
                if s < config.num_stages - 1:
                    _, next_be = b_times[(m, s + 1)]
                    p2p = (
                        config.p2p_latency
                        if config.stage_rank(m, s + 1) != config.stage_rank(m, s)
                        else 0.0
                    )
                    if bs + eps < next_be + p2p:
                        errors.append(
                            f"B dep violated: B({m},{s}) starts {bs} < B({m},{s+1}) end {next_be}+{p2p}"
                        )

                # B(m, s) -> W(m, s) (for split B and W; fused BW/FBW have ws == bs, we == be)
                if ws + eps < be and not (abs(ws - bs) <= eps and abs(we - be) <= eps):
                    errors.append(
                        f"B->W dep violated: W({m},{s}) starts {ws} < B({m},{s}) end {be}"
                    )

    res.verification_errors = errors
    res.verified = len(errors) == 0
    return res.verified
