"""Topology-aware gang scheduling with conservative Easy-Backfilling for 8-4096 GPU clusters.

Compares 2 novel algorithms (`TopoAware-Conservative-EasyBackfill`, `SlackAware-PodPack-Backfill`)
against 3 falsified dead-end baselines (`D1: Strict-FIFO-Gang`, `D2: TopologyBlind-Greedy-Backfill`,
`D3: NonConservative-SJF-Starvation`) on a 4096-GPU (16 pods x 256 GPUs) cluster.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


NUM_PODS = 16
POD_SIZE = 256
CLUSTER_GPUS = NUM_PODS * POD_SIZE  # 4096 GPUs


@dataclass(frozen=True)
class TrainingJob:
    job_id: int
    arrival_t: int
    gpus: int
    base_duration: int


@dataclass(frozen=True)
class ScheduleResult:
    policy: str
    workload: str
    mean_wait: float
    p95_wait: float
    max_large_job_wait: float
    utilization: float
    avg_frag_slowdown: float
    makespan: int
    completed_jobs: int
    invariant_violations: int


def min_pods_required(gpus: int) -> int:
    return (gpus + POD_SIZE - 1) // POD_SIZE


def frag_slowdown_factor(gpus: int, pods_used: int) -> float:
    extra = max(0, pods_used - min_pods_required(gpus))
    return min(1.70, 1.0 + 0.14 * extra)


def generate_workload(name: str, num_jobs: int = 90, seed: int = 42) -> List[TrainingJob]:
    """Deterministic heterogeneous 8-4096 GPU training job trace."""
    sizes = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    if name == "Frontier-Pretrain-Plus-EvalBurst":
        weights = [18, 16, 14, 12, 10, 10, 8, 6, 4, 2]
        inter_max = 6
    elif name == "Heavy-LargeGang-RLVR-Mix":
        weights = [12, 12, 12, 12, 12, 12, 10, 8, 6, 4]
        inter_max = 7
    else:  # "MultiTenant-FineTune-Plus-4096Sync"
        weights = [22, 18, 15, 12, 10, 8, 6, 4, 3, 2]
        inter_max = 5

    cum = []
    acc = 0
    for w in weights:
        acc += w
        cum.append(acc)

    state = (seed * 1103515245 + 12345) & 0x7FFFFFFF
    jobs: List[TrainingJob] = []
    t = 0
    for jid in range(num_jobs):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        r_size = state % acc
        gpus = sizes[-1]
        for idx, c in enumerate(cum):
            if r_size < c:
                gpus = sizes[idx]
                break
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        # Large gang jobs run longer; small eval/FT jobs run shorter
        if gpus >= 1024:
            dur = 45 + (state % 55)
        elif gpus >= 256:
            dur = 25 + (state % 45)
        else:
            dur = 10 + (state % 35)
        jobs.append(TrainingJob(job_id=jid, arrival_t=t, gpus=gpus, base_duration=dur))
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        t += 1 + (state % inter_max)
    return jobs


def _allocate_topo_aligned(
    gpus: int, free_pods: List[int], best_fit: bool
) -> Optional[Dict[int, int]]:
    """Allocate `gpus` using strictly `min_pods_required(gpus)` pods (zero spine fragmentation)."""
    if gpus <= POD_SIZE:
        candidates = [(free_pods[p], p) for p in range(NUM_PODS) if free_pods[p] >= gpus]
        if not candidates:
            return None
        if best_fit:
            # Prefer tightest partially-used pod to keep whole 256-GPU pods clean
            candidates.sort(key=lambda x: (x[0] == POD_SIZE, x[0], x[1]))
        else:
            # Standard spread-across-pods (least-loaded pod first) while staying single-pod
            candidates.sort(key=lambda x: (-x[0], x[1]))
        return {candidates[0][1]: gpus}
    else:
        need_full = gpus // POD_SIZE
        full_pods = [p for p in range(NUM_PODS) if free_pods[p] == POD_SIZE]
        if len(full_pods) < need_full:
            return None
        return {p: POD_SIZE for p in full_pods[:need_full]}


def _allocate_topo_blind(gpus: int, free_pods: List[int]) -> Optional[Dict[int, int]]:
    """Dead End D2 allocator: grabs GPUs greedily from lowest-free non-empty pods (fragments across pods)."""
    if sum(free_pods) < gpus:
        return None
    # Sort pods with least free GPUs first (>0) to reflect fragmented greedy scattering
    order = sorted([p for p in range(NUM_PODS) if free_pods[p] > 0], key=lambda p: (free_pods[p], p))
    rem = gpus
    alloc: Dict[int, int] = {}
    for p in order:
        take = min(rem, free_pods[p])
        if take > 0:
            alloc[p] = take
            rem -= take
        if rem == 0:
            break
    return alloc if rem == 0 else None


def _compute_hol_reservation(
    hol_job: TrainingJob,
    now: int,
    free_pods: List[int],
    running: List[Tuple[int, Dict[int, int], TrainingJob]],
    best_fit: bool,
) -> Tuple[int, List[int]]:
    """Compute earliest topology-aligned start time and reserved pod indices for the HoL job."""
    sim_free = list(free_pods)
    alloc = _allocate_topo_aligned(hol_job.gpus, sim_free, best_fit=best_fit)
    if alloc is not None:
        return now, sorted(alloc.keys())

    # Advance through running job completions in chronological order
    events = sorted(running, key=lambda x: x[0])
    idx = 0
    while idx < len(events):
        t_ev = events[idx][0]
        while idx < len(events) and events[idx][0] == t_ev:
            for p, cnt in events[idx][1].items():
                sim_free[p] += cnt
            idx += 1
        alloc = _allocate_topo_aligned(hol_job.gpus, sim_free, best_fit=best_fit)
        if alloc is not None:
            return t_ev, sorted(alloc.keys())
    return now, list(range(NUM_PODS))


def simulate_schedule(policy: str, workload_name: str, jobs: List[TrainingJob]) -> ScheduleResult:
    free_pods = [POD_SIZE] * NUM_PODS
    running: List[Tuple[int, Dict[int, int], TrainingJob]] = []
    waiting: List[TrainingJob] = []
    pending_idx = 0
    n_jobs = len(jobs)
    now = 0

    waits: List[int] = []
    large_waits: List[int] = []
    slowdowns: List[float] = []
    busy_gpu_time = 0
    invariant_violations = 0
    completed = 0

    while completed < n_jobs:
        # 1. Release all jobs finishing at `now`
        still_running = []
        for end_t, alloc, j in running:
            if end_t <= now:
                for p, cnt in alloc.items():
                    free_pods[p] += cnt
                completed += 1
            else:
                still_running.append((end_t, alloc, j))
        running = still_running

        # 2. Enqueue all newly arrived jobs
        while pending_idx < n_jobs and jobs[pending_idx].arrival_t <= now:
            waiting.append(jobs[pending_idx])
            pending_idx += 1

        # 3. Check cluster invariants
        if any(f < 0 or f > POD_SIZE for f in free_pods):
            invariant_violations += 1
        used_gpus = CLUSTER_GPUS - sum(free_pods)
        if used_gpus < 0 or used_gpus > CLUSTER_GPUS:
            invariant_violations += 1

        # 4. Dispatch according to policy
        def launch(job: TrainingJob, alloc: Dict[int, int]) -> None:
            nonlocal busy_gpu_time
            for p, cnt in alloc.items():
                free_pods[p] -= cnt
            sf = frag_slowdown_factor(job.gpus, len(alloc))
            eff_dur = int(math.ceil(job.base_duration * sf))
            running.append((now + eff_dur, alloc, job))
            waits.append(now - job.arrival_t)
            if job.gpus >= 1024:
                large_waits.append(now - job.arrival_t)
            slowdowns.append(sf)
            busy_gpu_time += job.gpus * eff_dur

        if policy == "D1: Strict-FIFO-Gang":
            while waiting:
                j = waiting[0]
                alloc = _allocate_topo_aligned(j.gpus, free_pods, best_fit=False)
                if alloc is None:
                    break
                waiting.pop(0)
                launch(j, alloc)

        elif policy == "D2: TopologyBlind-Greedy-Backfill":
            # Greedy first-fit across fragmented pods
            i = 0
            while i < len(waiting):
                j = waiting[i]
                alloc = _allocate_topo_blind(j.gpus, free_pods)
                if alloc is not None:
                    waiting.pop(i)
                    launch(j, alloc)
                else:
                    i += 1

        elif policy == "D3: NonConservative-SJF-Starvation":
            # Always pick shortest job that fits (starves large 1024-4096 GPU gang jobs)
            while True:
                best_i = None
                best_alloc = None
                best_key = None
                for i, j in enumerate(waiting):
                    alloc = _allocate_topo_aligned(j.gpus, free_pods, best_fit=False)
                    if alloc is not None:
                        key = (j.base_duration, j.gpus, j.arrival_t)
                        if best_key is None or key < best_key:
                            best_key = key
                            best_i = i
                            best_alloc = alloc
                if best_i is None or best_alloc is None:
                    break
                j = waiting.pop(best_i)
                launch(j, best_alloc)

        elif policy in ("TopoAware-Conservative-EasyBackfill", "SlackAware-PodPack-Backfill"):
            best_fit = policy == "SlackAware-PodPack-Backfill"
            # First dispatch any HoL jobs that can start immediately
            while waiting:
                j = waiting[0]
                alloc = _allocate_topo_aligned(j.gpus, free_pods, best_fit=best_fit)
                if alloc is None:
                    break
                waiting.pop(0)
                launch(j, alloc)

            # Conservative Easy-Backfill around HoL shadow reservation
            if waiting:
                hol = waiting[0]
                res_t, res_pods = _compute_hol_reservation(
                    hol, now, free_pods, running, best_fit=best_fit
                )
                res_pod_set = set(res_pods)

                # Candidate ordering: SlackAware prefers tightest-fit / shorter backfillable jobs
                indices = list(range(1, len(waiting)))
                if best_fit:
                    indices.sort(
                        key=lambda idx: (
                            waiting[idx].base_duration,
                            -waiting[idx].gpus,
                            waiting[idx].arrival_t,
                        )
                    )

                launched_ids = set()
                for idx in indices:
                    cand = waiting[idx]
                    # Option A: finishes before HoL reservation start (never delays HoL)
                    if now + cand.base_duration <= res_t:
                        alloc = _allocate_topo_aligned(cand.gpus, free_pods, best_fit=best_fit)
                        if alloc is not None:
                            launch(cand, alloc)
                            launched_ids.add(cand.job_id)
                            continue
                    # Option B: uses only pods disjoint from HoL reserved pod set
                    masked_free = [
                        0 if p in res_pod_set else free_pods[p] for p in range(NUM_PODS)
                    ]
                    alloc = _allocate_topo_aligned(cand.gpus, masked_free, best_fit=best_fit)
                    if alloc is not None:
                        launch(cand, alloc)
                        launched_ids.add(cand.job_id)

                if launched_ids:
                    waiting = [j for j in waiting if j.job_id not in launched_ids]
        else:
            raise ValueError(f"Unknown policy: {policy}")

        # 5. Advance simulation clock to next event
        if completed >= n_jobs:
            break
        next_times = []
        if running:
            next_times.append(min(r[0] for r in running))
        if pending_idx < n_jobs:
            next_times.append(jobs[pending_idx].arrival_t)
        if not next_times:
            break
        now = max(now + 1, min(next_times))

    makespan = now
    sorted_waits = sorted(waits)
    p95_idx = min(len(sorted_waits) - 1, int(0.95 * len(sorted_waits)))
    return ScheduleResult(
        policy=policy,
        workload=workload_name,
        mean_wait=sum(waits) / len(waits),
        p95_wait=float(sorted_waits[p95_idx]),
        max_large_job_wait=float(max(large_waits)) if large_waits else 0.0,
        utilization=busy_gpu_time / (CLUSTER_GPUS * max(1, makespan)),
        avg_frag_slowdown=sum(slowdowns) / len(slowdowns),
        makespan=makespan,
        completed_jobs=completed,
        invariant_violations=invariant_violations,
    )


def run_all_benchmarks() -> List[Dict[str, ScheduleResult]]:
    workloads = [
        ("Frontier-Pretrain-Plus-EvalBurst", 42),
        ("Heavy-LargeGang-RLVR-Mix", 43),
        ("MultiTenant-FineTune-Plus-4096Sync", 44),
    ]
    rows = []
    for wname, seed in workloads:
        jobs = generate_workload(wname, num_jobs=90, seed=seed)
        rows.append(
            {
                "workload": wname,
                "alg1": simulate_schedule("TopoAware-Conservative-EasyBackfill", wname, jobs),
                "alg2": simulate_schedule("SlackAware-PodPack-Backfill", wname, jobs),
                "d1": simulate_schedule("D1: Strict-FIFO-Gang", wname, jobs),
                "d2": simulate_schedule("D2: TopologyBlind-Greedy-Backfill", wname, jobs),
                "d3": simulate_schedule("D3: NonConservative-SJF-Starvation", wname, jobs),
            }
        )
    return rows
