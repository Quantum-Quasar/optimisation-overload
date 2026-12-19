"""Lock-free GPU persistent-CTA dynamic work-stealing queue simulator for
ragged MoE grouped GEMMs and variable-length FlashAttention avoiding tail-wave quantization.

Models 132-SM Hopper (H100-SXM5) persistent CTAs with:
- Novel 1: LockFree-LPT-WorkSteal (LPT-sorted + mega-task split + blockIdx-seeded + 8-GPC sharded decaying atomic claim)
- Novel 2: ChaseLev-TileSteal (Per-SM lock-free Chase-Lev deques grouped by expert/head for L2 locality + victim steal)
- Dead End D1: Static-RoundRobin-Grid (Standard CUDA grid launch without stealing or LPT)
- Dead End D2: FineGrain-GlobalAtomic-1x1 (Unsorted ascending 1-tile-at-a-time single global atomic on tiny tiles)
- Dead End D3: Coarse-Static-Chunking (Fixed N/P static slice per persistent CTA, no stealing)
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class TaskTile:
    task_id: int
    group_id: int  # expert_id or kv_head_id (for L2 locality)
    work_cycles: float


@dataclass(frozen=True)
class Workload:
    name: str
    tasks: List[TaskTile]
    num_sms: int = 132
    atomic_cost_cycles: float = 12.0  # L2 global atomic serialization cost
    steal_cas_cycles: float = 18.0  # Remote Chase-Lev CAS steal latency
    local_pop_cycles: float = 2.0  # Local deque pop (zero contention)
    l2_miss_penalty_frac: float = 0.22  # Extra cycles when switching expert/group (L2 cold)
    kernel_launch_cycles: float = 400.0  # Per-wave/grid launch overhead for non-persistent


@dataclass(frozen=True)
class ScheduleResult:
    strategy: str
    workload_name: str
    makespan_cycles: float
    ideal_lower_bound: float
    sm_utilization: float
    l2_hit_rate: float
    total_steals: int
    atomic_overhead_cycles: float
    total_work_conserved: bool


def build_benchmarks() -> List[Workload]:
    """Deterministic ragged MoE & variable-length attention workloads."""
    rng = random.Random(20261218)
    workloads: List[Workload] = []

    # 1. Ragged MoE Zipfian (64 experts, top 2 experts get 35% of tokens -> huge tile variance)
    moe_tasks: List[TaskTile] = []
    tid = 0
    for expert in range(64):
        tokens = int(4200 / ((expert + 1) ** 1.18))
        if tokens < 16:
            tokens = 16
        n_tiles = max(1, math.ceil(tokens / 64))
        per_tile_work = 180.0 + (320.0 if expert < 4 else 40.0 * rng.random())
        if expert < 2:
            moe_tasks.append(TaskTile(tid, expert, 3600.0))
            tid += 1
        for _ in range(n_tiles):
            moe_tasks.append(TaskTile(tid, expert, per_tile_work))
            tid += 1
    workloads.append(Workload("Ragged-MoE-64E-Zipf", moe_tasks))

    # 2. Variable-Length FlashAttention (64 seqs from 128 to 16,384 -> O(L^2) work spread)
    attn_tasks: List[TaskTile] = []
    tid = 0
    seq_lens = [128] * 24 + [512] * 16 + [2048] * 14 + [8192] * 7 + [16384] * 3
    for s_idx, slen in enumerate(seq_lens):
        n_qblocks = max(1, slen // 256)
        for qb in range(n_qblocks):
            kv_len = (qb + 1) * 256
            work = 12.0 + 0.35 * kv_len
            attn_tasks.append(TaskTile(tid, s_idx, work))
            tid += 1
    workloads.append(Workload("VarLen-Attn-128to16K", attn_tasks))

    # 3. Tail-Wave Quantization Stress (133 heavy tiles on 132 SMs + 132 light tiles)
    tail_tasks: List[TaskTile] = []
    for i in range(133):
        tail_tasks.append(TaskTile(i, i % 16, 1200.0))
    for i in range(133, 265):
        tail_tasks.append(TaskTile(i, i % 16, 220.0))
    workloads.append(Workload("TailWave-133Heavy-132SM", tail_tasks))

    # 4. Tiny Micro-Tile MoE Decode (2,048 tiny 42-cycle tiles -> stresses global atomic wall)
    micro_tasks: List[TaskTile] = []
    for i in range(2048):
        grp = i // 32
        w = 42.0 + (220.0 if grp < 2 and i % 32 == 0 else 0.0)
        micro_tasks.append(TaskTile(i, grp, w))
    workloads.append(Workload("MicroTile-MoE-Decode-2K", micro_tasks))

    return workloads


def _ideal_lb(wl: Workload) -> float:
    total = sum(t.work_cycles for t in wl.tasks)
    max_t = max(t.work_cycles for t in wl.tasks)
    return max(total / wl.num_sms, max_t)


def _split_mega_tasks(tasks: List[TaskTile], num_sms: int) -> List[TaskTile]:
    """Split mega-tasks exceeding threshold into balanced Split-K/Split-Q chunks."""
    total = sum(t.work_cycles for t in tasks)
    threshold = max(400.0, 0.35 * (total / num_sms))
    out: List[TaskTile] = []
    next_id = max(t.task_id for t in tasks) + 1
    for t in tasks:
        if t.work_cycles > threshold:
            parts = min(8, math.ceil(t.work_cycles / threshold))
            part_work = t.work_cycles / parts
            for _ in range(parts):
                out.append(TaskTile(next_id, t.group_id, part_work))
                next_id += 1
        else:
            out.append(t)
    return out


def sim_lockfree_lpt_worksteal(wl: Workload) -> ScheduleResult:
    """Novel Algorithm 1: Persistent-CTA Lock-Free LPT-Sorted + Mega-Task Split + Sharded Atomic Queue.

    1. Splits mega-tasks and sorts LPT.
    2. Seeds each persistent CTA sm_id with tile sm_id directly (0 atomic contention at t=0).
    3. Subsequent claims use 8-GPC sharded L2 atomic queues with guided decaying chunk size.
    """
    orig_total = sum(t.work_cycles for t in wl.tasks)
    tasks = _split_mega_tasks(wl.tasks, wl.num_sms)
    tasks.sort(key=lambda t: t.work_cycles, reverse=True)

    p = wl.num_sms
    n = len(tasks)
    num_shards = 8
    shard_free = [0.0] * num_shards

    # Seed first P tiles directly via blockIdx.x (zero atomic storm at t=0)
    sm_heap: List[Tuple[float, int, int]] = []
    l2_hits = 0
    l2_total = 0
    idx = min(p, n)
    for sm_id in range(idx):
        t = tasks[sm_id]
        l2_total += 1
        eff = t.work_cycles * (1.0 + wl.l2_miss_penalty_frac)
        sm_heap.append((eff, sm_id, t.group_id))
    for sm_id in range(idx, p):
        sm_heap.append((0.0, sm_id, -1))
    heapq.heapify(sm_heap)

    total_atomic_oh = 0.0
    while idx < n:
        free_t, sm_id, last_grp = heapq.heappop(sm_heap)
        rem = n - idx
        chunk = max(1, min(8, rem // (2 * p)))
        shard = sm_id % num_shards
        claim_start = max(free_t, shard_free[shard])
        claim_end = claim_start + wl.atomic_cost_cycles
        shard_free[shard] = claim_end
        total_atomic_oh += (claim_end - free_t)

        cur_t = claim_end
        cur_grp = last_grp
        for _ in range(chunk):
            if idx >= n:
                break
            task = tasks[idx]
            idx += 1
            l2_total += 1
            if task.group_id == cur_grp:
                l2_hits += 1
                eff_work = task.work_cycles
            else:
                eff_work = task.work_cycles * (1.0 + wl.l2_miss_penalty_frac)
            cur_t += eff_work
            cur_grp = task.group_id

        heapq.heappush(sm_heap, (cur_t, sm_id, cur_grp))

    makespan = max(t for t, _, _ in sm_heap) + wl.kernel_launch_cycles
    ideal = _ideal_lb(wl)
    return ScheduleResult(
        strategy="LockFree-LPT-WorkSteal",
        workload_name=wl.name,
        makespan_cycles=makespan,
        ideal_lower_bound=ideal,
        sm_utilization=min(1.0, orig_total / (p * makespan)),
        l2_hit_rate=l2_hits / max(1, l2_total),
        total_steals=0,
        atomic_overhead_cycles=total_atomic_oh,
        total_work_conserved=abs(sum(t.work_cycles for t in tasks) - orig_total) < 1e-6,
    )


def sim_chaselev_tilesteal(wl: Workload) -> ScheduleResult:
    """Novel Algorithm 2: Per-SM Lock-Free Chase-Lev Work-Stealing Deque with L2 Locality Grouping."""
    orig_total = sum(t.work_cycles for t in wl.tasks)
    tasks = _split_mega_tasks(wl.tasks, wl.num_sms)
    p = wl.num_sms

    groups: Dict[int, List[TaskTile]] = {}
    for t in tasks:
        groups.setdefault(t.group_id, []).append(t)
    sorted_groups = sorted(
        groups.values(), key=lambda g: sum(x.work_cycles for x in g), reverse=True
    )

    deques: List[List[TaskTile]] = [[] for _ in range(p)]
    load_heap: List[Tuple[float, int]] = [(0.0, i) for i in range(p)]
    heapq.heapify(load_heap)

    for g_tasks in sorted_groups:
        g_tasks.sort(key=lambda t: t.work_cycles, reverse=True)
        avg_target = max(300.0, orig_total / p)
        chunk_start = 0
        while chunk_start < len(g_tasks):
            cur_load, sm_id = heapq.heappop(load_heap)
            acc = 0.0
            while chunk_start < len(g_tasks) and (acc == 0.0 or acc < avg_target * 0.5):
                t = g_tasks[chunk_start]
                deques[sm_id].append(t)
                acc += t.work_cycles
                chunk_start += 1
            heapq.heappush(load_heap, (cur_load + acc, sm_id))

    sm_heap: List[Tuple[float, int, int]] = [(0.0, i, -1) for i in range(p)]
    heapq.heapify(sm_heap)
    rem_work = [sum(t.work_cycles for t in d) for d in deques]
    total_steals = 0
    total_oh = 0.0
    l2_hits = 0
    l2_total = 0
    executed_work = 0.0

    while sm_heap:
        free_t, sm_id, last_grp = heapq.heappop(sm_heap)
        task: TaskTile | None = None
        oh = 0.0
        if deques[sm_id]:
            task = deques[sm_id].pop()
            rem_work[sm_id] -= task.work_cycles
            oh = wl.local_pop_cycles
        else:
            victim = max(range(p), key=lambda i: rem_work[i])
            if deques[victim]:
                task = deques[victim].pop(0)
                rem_work[victim] -= task.work_cycles
                oh = wl.steal_cas_cycles
                total_steals += 1

        if task is None:
            heapq.heappush(sm_heap, (free_t, sm_id, last_grp))
            break

        total_oh += oh
        executed_work += task.work_cycles
        l2_total += 1
        if task.group_id == last_grp:
            l2_hits += 1
            eff_work = task.work_cycles
        else:
            eff_work = task.work_cycles * (1.0 + wl.l2_miss_penalty_frac)

        heapq.heappush(sm_heap, (free_t + oh + eff_work, sm_id, task.group_id))

    makespan = max(t for t, _, _ in sm_heap) + wl.kernel_launch_cycles
    ideal = _ideal_lb(wl)
    return ScheduleResult(
        strategy="ChaseLev-TileSteal",
        workload_name=wl.name,
        makespan_cycles=makespan,
        ideal_lower_bound=ideal,
        sm_utilization=min(1.0, orig_total / (p * makespan)),
        l2_hit_rate=l2_hits / max(1, l2_total),
        total_steals=total_steals,
        atomic_overhead_cycles=total_oh,
        total_work_conserved=abs(executed_work - orig_total) < 1e-6,
    )


def sim_dead_end_static_grid(wl: Workload) -> ScheduleResult:
    """Dead End D1: Standard CUDA Static Grid Launch (wave-quantized, no LPT, no stealing)."""
    orig_total = sum(t.work_cycles for t in wl.tasks)
    p = wl.num_sms
    n = len(wl.tasks)
    num_waves = math.ceil(n / p)
    total_time = 0.0
    l2_hits = 0
    last_grp = [-1] * p
    for w in range(num_waves):
        wave_tasks = wl.tasks[w * p : (w + 1) * p]
        wave_max = 0.0
        for sm_id, task in enumerate(wave_tasks):
            if task.group_id == last_grp[sm_id]:
                l2_hits += 1
                eff = task.work_cycles
            else:
                eff = task.work_cycles * (1.0 + wl.l2_miss_penalty_frac)
            last_grp[sm_id] = task.group_id
            if eff > wave_max:
                wave_max = eff
        total_time += wave_max + wl.kernel_launch_cycles

    ideal = _ideal_lb(wl)
    return ScheduleResult(
        strategy="DeadEnd-D1-StaticGrid",
        workload_name=wl.name,
        makespan_cycles=total_time,
        ideal_lower_bound=ideal,
        sm_utilization=min(1.0, orig_total / (p * total_time)),
        l2_hit_rate=l2_hits / max(1, n),
        total_steals=0,
        atomic_overhead_cycles=0.0,
        total_work_conserved=True,
    )


def sim_dead_end_finegrain_global_atomic(wl: Workload) -> ScheduleResult:
    """Dead End D2: Unsorted Ascending 1x1 Single Global Atomic Queue (atomic wall + tail straggler)."""
    orig_total = sum(t.work_cycles for t in wl.tasks)
    tasks = sorted(wl.tasks, key=lambda t: t.work_cycles)
    p = wl.num_sms
    sm_heap: List[Tuple[float, int, int]] = [(0.0, i, -1) for i in range(p)]
    heapq.heapify(sm_heap)
    global_atomic_free = 0.0
    total_oh = 0.0
    l2_hits = 0

    for task in tasks:
        free_t, sm_id, last_grp = heapq.heappop(sm_heap)
        claim_start = max(free_t, global_atomic_free)
        claim_end = claim_start + wl.atomic_cost_cycles * 1.5
        global_atomic_free = claim_end
        total_oh += (claim_end - free_t)
        if task.group_id == last_grp:
            l2_hits += 1
            eff = task.work_cycles
        else:
            eff = task.work_cycles * (1.0 + wl.l2_miss_penalty_frac)
        heapq.heappush(sm_heap, (claim_end + eff, sm_id, task.group_id))

    makespan = max(t for t, _, _ in sm_heap) + wl.kernel_launch_cycles
    ideal = _ideal_lb(wl)
    return ScheduleResult(
        strategy="DeadEnd-D2-FineGrainAtomic1x1",
        workload_name=wl.name,
        makespan_cycles=makespan,
        ideal_lower_bound=ideal,
        sm_utilization=min(1.0, orig_total / (p * makespan)),
        l2_hit_rate=l2_hits / max(1, len(tasks)),
        total_steals=0,
        atomic_overhead_cycles=total_oh,
        total_work_conserved=True,
    )


def sim_dead_end_coarse_static_chunk(wl: Workload) -> ScheduleResult:
    """Dead End D3: Fixed Contiguous Static Chunking per Persistent CTA (No Stealing)."""
    orig_total = sum(t.work_cycles for t in wl.tasks)
    p = wl.num_sms
    n = len(wl.tasks)
    chunk = math.ceil(n / p)
    sm_times: List[float] = [0.0] * p
    l2_hits = 0
    for sm_id in range(p):
        sub = wl.tasks[sm_id * chunk : (sm_id + 1) * chunk]
        last_grp = -1
        t_acc = 0.0
        for task in sub:
            if task.group_id == last_grp:
                l2_hits += 1
                t_acc += task.work_cycles
            else:
                t_acc += task.work_cycles * (1.0 + wl.l2_miss_penalty_frac)
            last_grp = task.group_id
        sm_times[sm_id] = t_acc

    makespan = max(sm_times) + wl.kernel_launch_cycles
    ideal = _ideal_lb(wl)
    return ScheduleResult(
        strategy="DeadEnd-D3-CoarseStaticChunk",
        workload_name=wl.name,
        makespan_cycles=makespan,
        ideal_lower_bound=ideal,
        sm_utilization=min(1.0, orig_total / (p * makespan)),
        l2_hit_rate=l2_hits / max(1, n),
        total_steals=0,
        atomic_overhead_cycles=0.0,
        total_work_conserved=True,
    )


def run_benchmark_suite() -> Dict[str, List[ScheduleResult]]:
    out: Dict[str, List[ScheduleResult]] = {}
    for wl in build_benchmarks():
        out[wl.name] = [
            sim_lockfree_lpt_worksteal(wl),
            sim_chaselev_tilesteal(wl),
            sim_dead_end_static_grid(wl),
            sim_dead_end_finegrain_global_atomic(wl),
            sim_dead_end_coarse_static_chunk(wl),
        ]
    return out
