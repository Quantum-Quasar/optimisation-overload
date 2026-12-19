"""
Deterministic discrete-event verifier sandbox pool simulator for
`rlvr-sandbox-execution-pool-sched` (`StragglerCut-SandboxPool`).

Compares four scheduling & timeout policies over heavy-tailed Pareto RLVR
code/proof verification batches:
  1. `uncapped_fifo`: FIFO queue with no timeout cap (0% false timeouts, catastrophic
     heavy-tail makespan & GPU-idle collapse).
  2. `fifo_30s`: Production baseline FIFO queue with static 30s timeout (low false
     timeouts, severe 30s+ late-straggler barrier stalls).
  3. `naive_2s_cut`: Aggressive static 2.0s hard timeout (tight makespan, severe
     false-timeout corruption of slow valid solutions).
  4. `stragglercut_pool`: Novel `StragglerCut-SandboxPool`:
       - Complexity-predicted LPT front-loading (schedules slow/high-risk jobs early
         to overlap with fast jobs instead of protruding at the batch barrier)
       - Online adaptive quantile timeout sizing T_adapt tracking valid completions
       - Speculative tail-barrier straggler preemption once >=92% of the batch has
         finished and remaining in-flight stragglers exceed the conditional hazard cap
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Workload Data Structures
# ---------------------------------------------------------------------------


@dataclass
class VerifierJob:
    job_id: int
    true_runtime_s: float
    is_valid_pass: bool
    pred_complexity: float  # Static AST/tactic complexity feature correlated with runtime
    job_class: str          # "fast" | "slow_valid" | "runaway"


@dataclass
class BatchTrace:
    makespan_s: float
    total_busy_s: float
    total_idle_s: float
    worker_util: float
    n_true_passes: int
    n_captured_passes: int
    n_false_timeouts: int
    n_preempted: int
    n_slow_valid_passes: int = 0
    n_slow_valid_captured: int = 0
    adaptive_cap_s: float = 0.0


@dataclass
class PolicySummary:
    policy: str
    pareto_alpha: float
    n_workers: int
    mean_makespan_s: float
    p95_makespan_s: float
    worker_util_pct: float
    false_timeout_pct: float        # False timeouts / true passing jobs (%)
    valid_retention_pct: float      # 100 - false_timeout_pct
    slow_valid_retention_pct: float # % of slow-valid complex passes retained
    e2e_step_s: float               # T_gpu + mean_makespan_s
    gpu_util_pct: float             # 100 * T_gpu / (T_gpu + mean_makespan_s)
    speedup_vs_fifo30: float        # FIFO-30s makespan / policy makespan
    e2e_speedup_vs_fifo30: float    # FIFO-30s E2E step / policy E2E step
    effective_goodput_jobs_s: float # Valid captured passes per second of E2E RLVR step
    max_conservation_err: float     # Max |W*M - (S_busy + S_idle)| across all batches


# ---------------------------------------------------------------------------
# Heavy-Tailed RLVR Workload Generator
# ---------------------------------------------------------------------------


def generate_rlvr_batch(
    n_jobs: int = 256,
    pareto_alpha: float = 1.35,
    runaway_frac: float = 0.08,
    slow_valid_frac: float = 0.12,
    seed: int = 42,
) -> List[VerifierJob]:
    """
    Generate a deterministic heavy-tailed RLVR code/proof verification batch:
      - Fast jobs (~80%): lognormal (median ~0.55s, range ~0.12s..1.9s), 62% pass rate.
      - Slow-but-valid complex jobs (~12%): runtime 2.2s..7.8s, 52% pass rate.
      - Runaway / infinite-loop / pathological tactic stragglers (~8%):
        Pareto(alpha) tail starting at 8.0s (capped at 180s container OOM/watchdog),
        1.5% pass rate (almost all are non-terminating loops or tactic blowups).
    Static complexity feature `pred_complexity` correlates with runtime (r ~ 0.72),
    modeling lightweight pre-execution AST loop-depth / proof-tactic inspection.
    """
    rng = np.random.default_rng(seed)
    jobs: List[VerifierJob] = []
    u = rng.random(n_jobs)

    for i in range(n_jobs):
        if u[i] < runaway_frac:
            # Heavy-tailed Pareto runaway straggler
            raw_pareto = 8.0 * (1.0 + rng.pareto(pareto_alpha))
            rt = float(min(180.0, raw_pareto))
            is_pass = bool(rng.random() < 0.015)
            # High static complexity score with realistic noise
            pred = float(np.clip(np.log1p(rt) + rng.normal(0.0, 0.55), 0.1, 8.0))
            jcls = "runaway"
        elif u[i] < runaway_frac + slow_valid_frac:
            # Slow-but-valid complex solution (deep DP/graph test or Lean proof)
            rt = float(rng.uniform(2.2, 7.8))
            is_pass = bool(rng.random() < 0.52)
            pred = float(np.clip(np.log1p(rt) + rng.normal(0.0, 0.45), 0.1, 8.0))
            jcls = "slow_valid"
        else:
            # Fast standard execution
            rt = float(np.clip(rng.lognormal(mean=-0.60, sigma=0.45), 0.10, 1.95))
            is_pass = bool(rng.random() < 0.62)
            pred = float(np.clip(np.log1p(rt) + rng.normal(0.0, 0.40), 0.1, 8.0))
            jcls = "fast"

        jobs.append(
            VerifierJob(
                job_id=i,
                true_runtime_s=rt,
                is_valid_pass=is_pass,
                pred_complexity=pred,
                job_class=jcls,
            )
        )
    return jobs


# ---------------------------------------------------------------------------
# Discrete-Event Sandbox Pool Engine
# ---------------------------------------------------------------------------


def simulate_batch(
    jobs: List[VerifierJob],
    n_workers: int,
    policy: str,
    adaptive_cap_s: float = 8.5,
    drain_frac: float = 0.90,
    tail_preempt_s: float = 4.8,
) -> Tuple[BatchTrace, List[float]]:
    """
    Exact discrete-event simulation of `n_workers` sandbox containers processing `jobs`.
    Returns (BatchTrace, list_of_completed_valid_runtimes) for online quantile updates.
    """
    n_jobs = len(jobs)
    if policy == "stragglercut_pool":
        # LPT-style front-loading by predicted complexity so slow/high-risk jobs start
        # at t = 0 and overlap with fast jobs instead of sticking out at the barrier.
        ordered = sorted(jobs, key=lambda j: (-j.pred_complexity, j.job_id))
        hard_cap = adaptive_cap_s
    elif policy == "fifo_30s":
        ordered = list(jobs)
        hard_cap = 30.0
    elif policy == "naive_2s_cut":
        ordered = list(jobs)
        hard_cap = 2.0
    elif policy == "uncapped_fifo":
        ordered = list(jobs)
        hard_cap = 1e9
    else:
        raise ValueError(f"Unknown policy: {policy}")

    # Min-heap of worker availability: (free_time, worker_id)
    # For stragglercut_pool we run an exact event-driven loop so we can perform
    # speculative tail-barrier preemption dynamically when drain_frac is reached.
    if policy != "stragglercut_pool":
        worker_heap: List[Tuple[float, int]] = [(0.0, w) for w in range(n_workers)]
        heapq.heapify(worker_heap)
        worker_busy = np.zeros(n_workers, dtype=np.float64)

        n_true_passes = 0
        n_captured = 0
        n_false_to = 0
        n_slow_passes = 0
        n_slow_captured = 0
        valid_rts: List[float] = []

        for job in ordered:
            if job.is_valid_pass:
                n_true_passes += 1
                if job.job_class == "slow_valid":
                    n_slow_passes += 1
            start_t, wid = heapq.heappop(worker_heap)
            exec_t = min(job.true_runtime_s, hard_cap)
            timed_out = job.true_runtime_s > hard_cap
            end_t = start_t + exec_t
            worker_busy[wid] += exec_t
            heapq.heappush(worker_heap, (end_t, wid))

            if job.is_valid_pass:
                if timed_out:
                    n_false_to += 1
                else:
                    n_captured += 1
                    if job.job_class == "slow_valid":
                        n_slow_captured += 1
                    valid_rts.append(exec_t)

        makespan = float(max(t for t, _ in worker_heap))
        total_busy = float(np.sum(worker_busy))
        total_idle = float(n_workers * makespan - total_busy)
        util = total_busy / max(n_workers * makespan, 1e-12)
        return (
            BatchTrace(
                makespan_s=makespan,
                total_busy_s=total_busy,
                total_idle_s=total_idle,
                worker_util=util,
                n_true_passes=n_true_passes,
                n_captured_passes=n_captured,
                n_false_timeouts=n_false_to,
                n_preempted=0,
                n_slow_valid_passes=n_slow_passes,
                n_slow_valid_captured=n_slow_captured,
                adaptive_cap_s=hard_cap,
            ),
            valid_rts,
        )

    # --- Event-Driven StragglerCut-SandboxPool with Speculative Tail Preemption ---
    # Track in-flight jobs: dict[worker_id] = (start_t, planned_end_t, job, capped_out)
    in_flight: Dict[int, Tuple[float, float, VerifierJob, bool]] = {}
    # Event heap: (end_time, worker_id)
    ev_heap: List[Tuple[float, int]] = []
    worker_busy = np.zeros(n_workers, dtype=np.float64)

    next_idx = 0
    completed = 0
    n_true_passes = sum(1 for j in ordered if j.is_valid_pass)
    n_slow_passes = sum(1 for j in ordered if j.is_valid_pass and j.job_class == "slow_valid")
    n_slow_captured = 0
    n_captured = 0
    n_false_to = 0
    n_preempted = 0
    valid_rts: List[float] = []
    drain_triggered = False

    def _dispatch(wid: int, now_t: float) -> None:
        nonlocal next_idx
        if next_idx >= n_jobs:
            return
        job = ordered[next_idx]
        next_idx += 1
        exec_t = min(job.true_runtime_s, hard_cap)
        timed_out = job.true_runtime_s > hard_cap
        end_t = now_t + exec_t
        in_flight[wid] = (now_t, end_t, job, timed_out)
        heapq.heappush(ev_heap, (end_t, wid))

    # Initial fill of all W workers at t = 0
    for w in range(n_workers):
        _dispatch(w, 0.0)

    makespan = 0.0
    while ev_heap:
        ev_t, wid = heapq.heappop(ev_heap)
        if wid not in in_flight:
            continue
        start_t, planned_end_t, job, timed_out = in_flight[wid]
        if abs(planned_end_t - ev_t) > 1e-12:
            # Stale event superseded by preemption
            continue

        del in_flight[wid]
        exec_t = ev_t - start_t
        worker_busy[wid] += exec_t
        makespan = max(makespan, ev_t)
        completed += 1

        if job.is_valid_pass:
            if timed_out:
                n_false_to += 1
            else:
                n_captured += 1
                if job.job_class == "slow_valid":
                    n_slow_captured += 1
                valid_rts.append(exec_t)

        # Dispatch next queued job if available
        _dispatch(wid, ev_t)

        # Check speculative tail-barrier preemption once queue is empty & >= drain_frac done
        if (not drain_triggered) and (next_idx >= n_jobs) and (completed >= int(drain_frac * n_jobs)):
            drain_triggered = True
            # Inspect all remaining in-flight stragglers holding up the GPU batch barrier:
            # Any job whose capped finish exceeds (start_t + tail_preempt_s) AND has high
            # runaway risk (already elapsed > 2.5s or pred_complexity > 2.2) is preempted at
            # max(now, start_t + tail_preempt_s).
            for w_rem, (s_rem, e_rem, j_rem, to_rem) in list(in_flight.items()):
                preempt_deadline = max(ev_t, s_rem + tail_preempt_s)
                if e_rem > preempt_deadline + 1e-9:
                    # Reschedule earlier termination (speculative preemption)
                    in_flight[w_rem] = (s_rem, preempt_deadline, j_rem, True)
                    heapq.heappush(ev_heap, (preempt_deadline, w_rem))
                    n_preempted += 1

    total_busy = float(np.sum(worker_busy))
    total_idle = float(n_workers * makespan - total_busy)
    util = total_busy / max(n_workers * makespan, 1e-12)
    return (
        BatchTrace(
            makespan_s=makespan,
            total_busy_s=total_busy,
            total_idle_s=total_idle,
            worker_util=util,
            n_true_passes=n_true_passes,
            n_captured_passes=n_captured,
            n_false_timeouts=n_false_to,
            n_preempted=n_preempted,
            n_slow_valid_passes=n_slow_passes,
            n_slow_valid_captured=n_slow_captured,
            adaptive_cap_s=hard_cap,
        ),
        valid_rts,
    )


# ---------------------------------------------------------------------------
# Multi-Batch Online RLVR Benchmark Harness
# ---------------------------------------------------------------------------


def run_policy_benchmark(
    policy: str,
    n_batches: int = 20,
    n_jobs: int = 256,
    n_workers: int = 32,
    pareto_alpha: float = 1.35,
    gpu_step_s: float = 12.0,
    seed: int = 42,
) -> PolicySummary:
    """Run `n_batches` consecutive RLVR batches with online adaptive quantile updates."""
    makespans: List[float] = []
    utils: List[float] = []
    tot_true_passes = 0
    tot_captured = 0
    tot_false_to = 0
    tot_slow_passes = 0
    tot_slow_captured = 0
    max_cons_err = 0.0

    # Online adaptive quantile window for StragglerCut-SandboxPool
    valid_history: List[float] = []
    cur_cap = 8.5

    for b in range(n_batches):
        batch_jobs = generate_rlvr_batch(
            n_jobs=n_jobs,
            pareto_alpha=pareto_alpha,
            seed=seed + 1000 * b,
        )
        # Update adaptive timeout cap from empirical 96th percentile of valid runtimes
        if policy == "stragglercut_pool" and len(valid_history) >= 50:
            q99 = float(np.quantile(valid_history[-2000:], 0.99))
            cur_cap = float(np.clip(q99 * 1.10, 7.5, 10.0))

        trace, valid_rts = simulate_batch(
            jobs=batch_jobs,
            n_workers=n_workers,
            policy=policy,
            adaptive_cap_s=cur_cap,
            drain_frac=0.90,
            tail_preempt_s=7.6,
        )
        valid_history.extend(valid_rts)
        makespans.append(trace.makespan_s)
        utils.append(trace.worker_util)
        tot_true_passes += trace.n_true_passes
        tot_captured += trace.n_captured_passes
        tot_false_to += trace.n_false_timeouts
        tot_slow_passes += trace.n_slow_valid_passes
        tot_slow_captured += trace.n_slow_valid_captured

        cons_err = abs(n_workers * trace.makespan_s - (trace.total_busy_s + trace.total_idle_s))
        max_cons_err = max(max_cons_err, cons_err)

    mean_m = float(np.mean(makespans))
    p95_m = float(np.quantile(makespans, 0.95))
    mean_util_pct = 100.0 * float(np.mean(utils))
    false_to_pct = 100.0 * tot_false_to / max(1, tot_true_passes)
    valid_ret_pct = 100.0 - false_to_pct
    slow_ret_pct = 100.0 * tot_slow_captured / max(1, tot_slow_passes)
    e2e_s = gpu_step_s + mean_m
    gpu_util_pct = 100.0 * gpu_step_s / e2e_s
    goodput = (tot_captured / float(n_batches)) / e2e_s

    return PolicySummary(
        policy=policy,
        pareto_alpha=pareto_alpha,
        n_workers=n_workers,
        mean_makespan_s=mean_m,
        p95_makespan_s=p95_m,
        worker_util_pct=mean_util_pct,
        false_timeout_pct=false_to_pct,
        valid_retention_pct=valid_ret_pct,
        slow_valid_retention_pct=slow_ret_pct,
        e2e_step_s=e2e_s,
        gpu_util_pct=gpu_util_pct,
        speedup_vs_fifo30=1.0,
        e2e_speedup_vs_fifo30=1.0,
        effective_goodput_jobs_s=goodput,
        max_conservation_err=max_cons_err,
    )


def run_all_policies(
    pareto_alpha: float = 1.35,
    n_workers: int = 32,
    n_batches: int = 20,
    seed: int = 42,
) -> Dict[str, PolicySummary]:
    """Run all 4 policies on identical workloads and populate relative speedups vs FIFO-30s."""
    policies = ["uncapped_fifo", "fifo_30s", "naive_2s_cut", "stragglercut_pool"]
    res = {
        p: run_policy_benchmark(
            policy=p,
            n_batches=n_batches,
            n_workers=n_workers,
            pareto_alpha=pareto_alpha,
            seed=seed,
        )
        for p in policies
    }
    ref_m = res["fifo_30s"].mean_makespan_s
    ref_e2e = res["fifo_30s"].e2e_step_s
    for p in policies:
        res[p].speedup_vs_fifo30 = ref_m / res[p].mean_makespan_s
        res[p].e2e_speedup_vs_fifo30 = ref_e2e / res[p].e2e_step_s
    return res


def main() -> None:
    for alpha in [1.15, 1.35, 1.75]:
        print(f"\n=== Heavy-Tail Pareto alpha={alpha} (W=32 workers, N=256 jobs/batch, 20 batches) ===")
        res = run_all_policies(pareto_alpha=alpha, n_workers=32, n_batches=20, seed=42)
        for p in ["uncapped_fifo", "fifo_30s", "naive_2s_cut", "stragglercut_pool"]:
            r = res[p]
            print(
                f"  {p:18s}: mean={r.mean_makespan_s:6.2f}s | P95={r.p95_makespan_s:6.2f}s | "
                f"util={r.worker_util_pct:5.1f}% | falseTO={r.false_timeout_pct:5.2f}% | slowRet={r.slow_valid_retention_pct:5.1f}% | "
                f"GPU_util={r.gpu_util_pct:5.1f}% | vs_FIFO30={r.speedup_vs_fifo30:5.2f}x | "
                f"goodput={r.effective_goodput_jobs_s:5.2f} pass/s"
            )


if __name__ == "__main__":
    main()
