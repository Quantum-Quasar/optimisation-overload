"""Pathway A: Heavy-Tailed RLVR Cluster Discrete-Event Simulator.

Simulates 64-256 GPU clusters running 70B GRPO/RLVR (G=8..16, CoT 512..64K) under:
1. Synchronous Colocated (veRL / HybridFlow 3D-HybridEngine, plus naive reshard baseline)
2. Static Disaggregated Rollout/Train Pools (1-step pipelined, batch-barrier)
3. Streaming Partial-Rollout Disaggregation (StreamRL / SeamlessFlow style with
   conservation-preserving bounded staleness tau_max — never silently dropping long CoTs)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import heapq
import math
import numpy as np

from hardware_models import (
    GPU_CATALOG,
    GPUSpec,
    MODEL_70B_BF16,
    MODEL_70B_FP8_ROLLOUT,
    ModelSpec,
    decode_step_time_sec,
    grpo_train_step_time_sec,
    max_kv_tokens_per_replica,
    prefill_time_sec,
    sample_cot_lengths,
    weight_sync_time_sec,
)


@dataclass
class ClusterConfig:
    n_gpus: int = 128
    gpu_name: str = "H100"
    tp_rollout: int = 4
    prompts_per_step: int = 64
    group_size: int = 8
    prompt_len: int = 512
    n_steps: int = 16
    dist: str = "pareto"
    pareto_alpha: float = 1.65
    pareto_scale: float = 1500.0
    lognorm_mu: float = 7.9
    lognorm_sigma: float = 1.10
    prompt_corr: float = 0.45
    max_cot_len: int = 65536
    seed: int = 42
    rollout_model: ModelSpec = MODEL_70B_FP8_ROLLOUT
    train_model: ModelSpec = MODEL_70B_BF16


@dataclass
class ReplicaTraj:
    prompt_id: int
    traj_id: int
    target_len: int
    prompt_len: int
    generated: int = 0
    birth_step: int = 0
    weighted_step_tokens: float = 0.0


def simulate_rollout_batch_discrete_event(
    lengths: np.ndarray,
    n_replicas: int,
    gpu: GPUSpec,
    model: ModelSpec = MODEL_70B_FP8_ROLLOUT,
    tp_size: int = 4,
    prompt_len: int = 512,
    chunk_tokens: int = 512,
    decode_speedup_fn=None,
    use_fp8_compute: bool = True,
    max_batch_per_replica: int = 64,
) -> Dict[str, float]:
    """Discrete-event continuous-batching rollout simulator for one synchronous batch.

    Uses load-balanced work-stealing dispatch across all `n_replicas` (every replica
    starts with an even share up to KV/batch cap, and pulls from the global queue as
    slots free up) and exact completion-boundary stepping.
    """
    flat_lens = lengths.reshape(-1)
    n_trajs = len(flat_lens)
    g_size = lengths.shape[1]
    kv_cap = max_kv_tokens_per_replica(gpu, model, tp_size)

    # Fair initial cap so no single replica hoards the entire batch at t=0
    fair_cap = max(1, min(max_batch_per_replica, math.ceil(n_trajs / max(n_replicas, 1))))

    active: List[List[ReplicaTraj]] = [[] for _ in range(n_replicas)]
    rep_time = [0.0] * n_replicas
    rep_busy = [0.0] * n_replicas
    rep_weighted_batch = [0.0] * n_replicas

    next_idx = 0
    completion_times: List[float] = []

    def admit_one(rep_id: int) -> bool:
        nonlocal next_idx
        if next_idx >= n_trajs:
            return False
        act = active[rep_id]
        if len(act) >= fair_cap:
            return False
        used = sum(t.prompt_len + t.generated for t in act)
        est_need = prompt_len + 2048
        if act and (used + est_need > kv_cap):
            return False
        tlen = int(flat_lens[next_idx])
        act.append(
            ReplicaTraj(
                prompt_id=next_idx // g_size,
                traj_id=next_idx,
                target_len=tlen,
                prompt_len=prompt_len,
            )
        )
        next_idx += 1
        return True

    # Round-robin initial fill across all replicas up to KV/fair cap
    initial_prefill = [0] * n_replicas
    progress = True
    while progress and next_idx < n_trajs:
        progress = False
        for r in range(n_replicas):
            if admit_one(r):
                initial_prefill[r] += prompt_len
                progress = True

    heap: List[Tuple[float, int]] = []
    for r in range(n_replicas):
        if initial_prefill[r] > 0:
            dt_pre = prefill_time_sec(
                gpu, initial_prefill[r], prompt_len, tp_size, model, use_fp8_compute=use_fp8_compute
            )
            rep_time[r] += dt_pre
            rep_busy[r] += dt_pre
        if active[r]:
            heapq.heappush(heap, (rep_time[r], r))

    while heap:
        _, r = heapq.heappop(heap)
        act = active[r]
        if not act:
            continue

        min_rem = min(t.target_len - t.generated for t in act)
        step_toks = min_rem if min_rem < chunk_tokens else chunk_tokens
        b_act = len(act)
        mean_len = sum(t.prompt_len + t.generated for t in act) / b_act + 0.5 * step_toks

        dt_tok = decode_step_time_sec(
            gpu, b_act, mean_len, tp_size, model, use_fp8_compute=use_fp8_compute
        )
        if decode_speedup_fn is not None:
            dt_tok = dt_tok / decode_speedup_fn(b_act, mean_len)

        dt = step_toks * dt_tok
        rep_time[r] += dt
        rep_busy[r] += dt
        rep_weighted_batch[r] += dt * b_act

        still_active: List[ReplicaTraj] = []
        for t in act:
            t.generated += step_toks
            if t.generated >= t.target_len:
                completion_times.append(rep_time[r])
            else:
                still_active.append(t)
        active[r] = still_active

        # Work-stealing refill as slots open
        added = 0
        while admit_one(r):
            added += 1
        if added > 0:
            dt_pre = prefill_time_sec(
                gpu, added * prompt_len, prompt_len, tp_size, model, use_fp8_compute=use_fp8_compute
            )
            rep_time[r] += dt_pre
            rep_busy[r] += dt_pre

        if active[r]:
            heapq.heappush(heap, (rep_time[r], r))

    wall_s = max(rep_time) if n_replicas > 0 else 0.0
    mean_busy_s = sum(rep_busy) / max(n_replicas, 1)
    comp_arr = np.sort(np.array(completion_times, dtype=np.float64))
    p50_t = float(np.percentile(comp_arr, 50)) if len(comp_arr) else 0.0
    p90_t = float(np.percentile(comp_arr, 90)) if len(comp_arr) else 0.0
    p99_t = float(np.percentile(comp_arr, 99)) if len(comp_arr) else 0.0

    idle_bubble_frac = max(0.0, 1.0 - (mean_busy_s / wall_s)) if wall_s > 0 else 0.0
    tail_after_p90_frac = max(0.0, (wall_s - p90_t) / wall_s) if wall_s > 0 else 0.0
    total_busy = sum(rep_busy)
    avg_active_batch = sum(rep_weighted_batch) / max(total_busy, 1e-9)

    return {
        "rollout_wall_s": wall_s,
        "mean_busy_s": mean_busy_s,
        "idle_bubble_frac": idle_bubble_frac,
        "tail_after_p90_frac": tail_after_p90_frac,
        "p50_finish_s": p50_t,
        "p90_finish_s": p90_t,
        "p99_finish_s": p99_t,
        "avg_active_batch": avg_active_batch,
        "total_gen_tokens": float(np.sum(flat_lens)),
    }


def run_colocated_verl(cfg: ClusterConfig, naive_reshard: bool = False) -> Dict[str, float]:
    """Simulate synchronous colocated veRL/HybridFlow across cfg.n_steps."""
    gpu = GPU_CATALOG[cfg.gpu_name]
    rng = np.random.default_rng(cfg.seed)
    n_replicas = cfg.n_gpus // cfg.tp_rollout
    sync_mode = "naive_colocated" if naive_reshard else "verl_colocated"
    sync_s = weight_sync_time_sec(sync_mode, cfg.n_gpus, gpu, gpu, cfg.train_model)

    rollout_times, train_times, step_times = [], [], []
    idle_fracs, tail_fracs, total_tokens_list = [], [], []

    for _ in range(cfg.n_steps):
        lens = sample_cot_lengths(
            rng,
            cfg.prompts_per_step,
            cfg.group_size,
            dist=cfg.dist,
            max_len=cfg.max_cot_len,
            pareto_alpha=cfg.pareto_alpha,
            pareto_scale=cfg.pareto_scale,
            lognorm_mu=cfg.lognorm_mu,
            lognorm_sigma=cfg.lognorm_sigma,
            prompt_corr=cfg.prompt_corr,
        )
        r_res = simulate_rollout_batch_discrete_event(
            lens, n_replicas, gpu, cfg.rollout_model, cfg.tp_rollout, cfg.prompt_len
        )
        seq_totals = lens.reshape(-1) + cfg.prompt_len
        t_train = grpo_train_step_time_sec(gpu, cfg.n_gpus, seq_totals, cfg.train_model)

        t_step = r_res["rollout_wall_s"] + sync_s + t_train
        rollout_times.append(r_res["rollout_wall_s"])
        train_times.append(t_train)
        step_times.append(t_step)
        idle_fracs.append(r_res["idle_bubble_frac"])
        tail_fracs.append(r_res["tail_after_p90_frac"])
        total_tokens_list.append(r_res["total_gen_tokens"])

    mean_step = float(np.mean(step_times))
    mean_roll = float(np.mean(rollout_times))
    mean_train = float(np.mean(train_times))
    mean_toks = float(np.mean(total_tokens_list))
    eff_gpu_util = (mean_roll * (1.0 - float(np.mean(idle_fracs))) + mean_train) / mean_step

    return {
        "mode": "naive_colocated" if naive_reshard else "verl_colocated",
        "n_gpus": cfg.n_gpus,
        "n_rollout_gpus": cfg.n_gpus,
        "n_train_gpus": cfg.n_gpus,
        "mean_step_s": mean_step,
        "std_step_s": float(np.std(step_times)),
        "mean_rollout_s": mean_roll,
        "mean_train_s": mean_train,
        "mean_sync_s": sync_s,
        "reshard_pct": 100.0 * sync_s / mean_step,
        "rollout_idle_bubble_pct": 100.0 * float(np.mean(idle_fracs)),
        "tail_after_p90_pct": 100.0 * float(np.mean(tail_fracs)),
        "eff_gpu_util_pct": 100.0 * eff_gpu_util,
        "steps_per_hour": 3600.0 / mean_step,
        "gen_toks_per_sec": mean_toks / mean_step,
        "mean_tokens_per_step": mean_toks,
        "mean_staleness": 0.0,
        "max_staleness": 0.0,
    }


def run_static_disaggregated(
    cfg: ClusterConfig,
    rollout_gpu_frac: float = 0.75,
) -> Dict[str, float]:
    """Simulate static disaggregated rollout/train pools (1-step pipelined, batch-barrier)."""
    gpu = GPU_CATALOG[cfg.gpu_name]
    rng = np.random.default_rng(cfg.seed)

    n_rollout_gpus = max(
        cfg.tp_rollout,
        int(round(cfg.n_gpus * rollout_gpu_frac / cfg.tp_rollout)) * cfg.tp_rollout,
    )
    n_rollout_gpus = min(n_rollout_gpus, cfg.n_gpus - 8)
    n_train_gpus = cfg.n_gpus - n_rollout_gpus
    n_replicas = n_rollout_gpus // cfg.tp_rollout

    sync_s = weight_sync_time_sec("disagg_blocking", cfg.n_gpus, gpu, gpu, cfg.rollout_model)

    rollout_times, train_times, step_times = [], [], []
    roll_idle_fracs, pool_imbalance_fracs, total_tokens_list = [], [], []

    prev_train_s: Optional[float] = None
    for _ in range(cfg.n_steps):
        lens = sample_cot_lengths(
            rng,
            cfg.prompts_per_step,
            cfg.group_size,
            dist=cfg.dist,
            max_len=cfg.max_cot_len,
            pareto_alpha=cfg.pareto_alpha,
            pareto_scale=cfg.pareto_scale,
            lognorm_mu=cfg.lognorm_mu,
            lognorm_sigma=cfg.lognorm_sigma,
            prompt_corr=cfg.prompt_corr,
        )
        r_res = simulate_rollout_batch_discrete_event(
            lens, n_replicas, gpu, cfg.rollout_model, cfg.tp_rollout, cfg.prompt_len
        )
        seq_totals = lens.reshape(-1) + cfg.prompt_len
        t_train = grpo_train_step_time_sec(gpu, n_train_gpus, seq_totals, cfg.train_model)

        if prev_train_s is None:
            t_step = r_res["rollout_wall_s"] + sync_s
        else:
            t_step = max(r_res["rollout_wall_s"], prev_train_s) + sync_s
            pool_imbalance_fracs.append(abs(r_res["rollout_wall_s"] - prev_train_s) / t_step)

        prev_train_s = t_train
        rollout_times.append(r_res["rollout_wall_s"])
        train_times.append(t_train)
        step_times.append(t_step)
        roll_idle_fracs.append(r_res["idle_bubble_frac"])
        total_tokens_list.append(r_res["total_gen_tokens"])

    ss_steps = step_times[1:]
    ss_roll = rollout_times[1:]
    ss_train = train_times[1:]
    mean_step = float(np.mean(ss_steps))
    mean_roll = float(np.mean(ss_roll))
    mean_train = float(np.mean(ss_train))
    mean_toks = float(np.mean(total_tokens_list[1:]))

    roll_busy_gpu_s = n_rollout_gpus * mean_roll * (1.0 - float(np.mean(roll_idle_fracs[1:])))
    train_busy_gpu_s = n_train_gpus * mean_train
    eff_gpu_util = (roll_busy_gpu_s + train_busy_gpu_s) / (cfg.n_gpus * mean_step)

    return {
        "mode": "static_disaggregated",
        "n_gpus": cfg.n_gpus,
        "n_rollout_gpus": n_rollout_gpus,
        "n_train_gpus": n_train_gpus,
        "rollout_gpu_frac": n_rollout_gpus / cfg.n_gpus,
        "mean_step_s": mean_step,
        "std_step_s": float(np.std(ss_steps)),
        "mean_rollout_s": mean_roll,
        "mean_train_s": mean_train,
        "mean_sync_s": sync_s,
        "rollout_idle_bubble_pct": 100.0 * float(np.mean(roll_idle_fracs[1:])),
        "pool_imbalance_pct": 100.0 * float(np.mean(pool_imbalance_fracs)),
        "eff_gpu_util_pct": 100.0 * eff_gpu_util,
        "steps_per_hour": 3600.0 / mean_step,
        "gen_toks_per_sec": mean_toks / mean_step,
        "mean_tokens_per_step": mean_toks,
        "mean_staleness": 1.0,
        "max_staleness": 1.0,
    }


def run_streaming_disaggregated(
    cfg: ClusterConfig,
    rollout_gpu_frac: float = 0.75,
    tau_max: int = 2,
    reprefill_on_resume: bool = True,
    chunk_tokens: int = 512,
    gpu_rollout_spec: Optional[GPUSpec] = None,
    gpu_train_spec: Optional[GPUSpec] = None,
    n_rollout_gpus_override: Optional[int] = None,
    n_train_gpus_override: Optional[int] = None,
    cross_pool_bw_factor: float = 1.0,
    decode_speedup_fn=None,
    max_batch_per_replica: int = 48,
) -> Dict[str, float]:
    """Conservation-preserving discrete-event simulator for StreamRL / SeamlessFlow.

    - Load-balanced continuous streaming across all rollout replicas (zero batch barrier).
    - Bounded staleness `tau_max` enforced via backpressure gate so 100% of sampled
      prompt groups (including 64K stragglers) are completed and trained on.
    - Partial-rollout preemption/resume re-prefill cost charged on every weight sync.
    """
    gpu_t = gpu_train_spec or GPU_CATALOG[cfg.gpu_name]
    gpu_r = gpu_rollout_spec or GPU_CATALOG[cfg.gpu_name]
    rng = np.random.default_rng(cfg.seed)

    if n_rollout_gpus_override is not None and n_train_gpus_override is not None:
        n_rollout_gpus = n_rollout_gpus_override
        n_train_gpus = n_train_gpus_override
        total_gpus = n_rollout_gpus + n_train_gpus
    else:
        n_rollout_gpus = max(
            cfg.tp_rollout,
            int(round(cfg.n_gpus * rollout_gpu_frac / cfg.tp_rollout)) * cfg.tp_rollout,
        )
        n_rollout_gpus = min(n_rollout_gpus, cfg.n_gpus - 8)
        n_train_gpus = cfg.n_gpus - n_rollout_gpus
        total_gpus = cfg.n_gpus

    n_replicas = n_rollout_gpus // cfg.tp_rollout
    kv_cap = max_kv_tokens_per_replica(gpu_r, cfg.rollout_model, cfg.tp_rollout)
    sync_s = weight_sync_time_sec(
        "disagg_overlapped", total_gpus, gpu_t, gpu_r, cfg.rollout_model, cross_pool_bw_factor
    )

    n_stream_prompts = cfg.prompts_per_step * (cfg.n_steps + 8)
    stream_lens = sample_cot_lengths(
        rng,
        n_stream_prompts,
        cfg.group_size,
        dist=cfg.dist,
        max_len=cfg.max_cot_len,
        pareto_alpha=cfg.pareto_alpha,
        pareto_scale=cfg.pareto_scale,
        lognorm_mu=cfg.lognorm_mu,
        lognorm_sigma=cfg.lognorm_sigma,
        prompt_corr=cfg.prompt_corr,
    )

    policy_step = 0
    trainer_free_at = 0.0
    next_prompt_id = 0
    pending_trajs: List[ReplicaTraj] = []

    max_inflight_prompts = cfg.prompts_per_step * (tau_max + 1)
    inflight_prompts = 0

    def refill_pending():
        nonlocal next_prompt_id, inflight_prompts
        while (
            len(pending_trajs) < n_replicas * 8
            and inflight_prompts < max_inflight_prompts
            and next_prompt_id < n_stream_prompts
        ):
            pid = next_prompt_id
            for g in range(cfg.group_size):
                pending_trajs.append(
                    ReplicaTraj(
                        prompt_id=pid,
                        traj_id=pid * cfg.group_size + g,
                        target_len=int(stream_lens[pid, g]),
                        prompt_len=cfg.prompt_len,
                        birth_step=policy_step,
                    )
                )
            next_prompt_id += 1
            inflight_prompts += 1

    refill_pending()

    group_done: Dict[int, List[ReplicaTraj]] = {}
    ready_groups: List[List[ReplicaTraj]] = []

    active: List[List[ReplicaTraj]] = [[] for _ in range(n_replicas)]
    rep_time = [0.0] * n_replicas
    rep_busy = [0.0] * n_replicas
    rep_reprefill_s = [0.0] * n_replicas

    # Target steady-state occupancy per replica so all replicas share the stream evenly
    target_per_rep = max(
        4,
        min(max_batch_per_replica, math.ceil((cfg.prompts_per_step * cfg.group_size * 1.5) / max(n_replicas, 1))),
    )

    def admit_one(r: int) -> bool:
        refill_pending()
        if not pending_trajs:
            return False
        act = active[r]
        if len(act) >= target_per_rep:
            return False
        used = sum(t.prompt_len + t.generated for t in act)
        est_need = cfg.prompt_len + 2048
        if act and (used + est_need > kv_cap):
            return False
        traj = pending_trajs.pop(0)
        traj.birth_step = policy_step
        act.append(traj)
        return True

    # Balanced round-robin initial fill
    init_prefill = [0] * n_replicas
    progress = True
    while progress:
        progress = False
        for r in range(n_replicas):
            if admit_one(r):
                init_prefill[r] += cfg.prompt_len
                progress = True

    heap: List[Tuple[float, int]] = []
    for r in range(n_replicas):
        if init_prefill[r] > 0:
            dt_pre = prefill_time_sec(
                gpu_r, init_prefill[r], cfg.prompt_len, cfg.tp_rollout, cfg.rollout_model, use_fp8_compute=True
            )
            rep_time[r] += dt_pre
            rep_busy[r] += dt_pre
        if active[r]:
            heapq.heappush(heap, (rep_time[r], r))

    step_end_times: List[float] = []
    train_durations: List[float] = []
    traj_staleness_samples: List[float] = []
    token_staleness_samples: List[float] = []
    step_gen_tokens: List[float] = []
    staleness_gate_stalls = 0

    def has_overdue_inflight(target_next_step: int) -> bool:
        for rr in range(n_replicas):
            for tr in active[rr]:
                if (target_next_step - tr.birth_step) > tau_max:
                    return True
        return False

    while policy_step < cfg.n_steps and heap:
        cur_t, r = heapq.heappop(heap)

        if len(ready_groups) >= cfg.prompts_per_step and cur_t >= trainer_free_at:
            if has_overdue_inflight(policy_step + 1):
                staleness_gate_stalls += 1
            else:
                ready_groups.sort(key=lambda grp: grp[0].prompt_id)
                batch_groups = ready_groups[: cfg.prompts_per_step]
                ready_groups = ready_groups[cfg.prompts_per_step :]
                inflight_prompts -= cfg.prompts_per_step

                seq_lens = []
                batch_gen = 0.0
                for grp in batch_groups:
                    for tr in grp:
                        seq_lens.append(tr.prompt_len + tr.generated)
                        batch_gen += tr.generated
                        age_end = max(0, policy_step - tr.birth_step)
                        traj_staleness_samples.append(float(age_end))
                        mean_tok_step = tr.weighted_step_tokens / max(tr.generated, 1)
                        token_staleness_samples.append(max(0.0, policy_step - mean_tok_step))

                t_train = grpo_train_step_time_sec(
                    gpu_t, n_train_gpus, np.array(seq_lens, dtype=np.int32), cfg.train_model
                )
                trainer_free_at = cur_t + t_train + sync_s
                step_end_times.append(trainer_free_at)
                train_durations.append(t_train)
                step_gen_tokens.append(batch_gen)
                policy_step += 1

                if reprefill_on_resume and policy_step < cfg.n_steps:
                    for rr in range(n_replicas):
                        reprefill_toks = sum(
                            tr.prompt_len + tr.generated for tr in active[rr] if tr.generated > 0
                        )
                        if reprefill_toks > 0:
                            n_partial = sum(1 for tr in active[rr] if tr.generated > 0)
                            mean_l = reprefill_toks / max(n_partial, 1)
                            dt_rp = 0.35 * prefill_time_sec(
                                gpu_r, reprefill_toks, mean_l, cfg.tp_rollout, cfg.rollout_model, use_fp8_compute=True
                            )
                            rep_time[rr] += dt_rp
                            rep_reprefill_s[rr] += dt_rp

                if policy_step >= cfg.n_steps:
                    break

        act = active[r]
        if not act:
            added = 0
            while admit_one(r):
                added += 1
            if added > 0:
                dt_pre = prefill_time_sec(
                    gpu_r, added * cfg.prompt_len, cfg.prompt_len, cfg.tp_rollout, cfg.rollout_model, use_fp8_compute=True
                )
                rep_time[r] += dt_pre
                rep_busy[r] += dt_pre
                heapq.heappush(heap, (rep_time[r], r))
            continue

        min_rem = min(t.target_len - t.generated for t in act)
        step_toks = min_rem if min_rem < chunk_tokens else chunk_tokens
        b_act = len(act)
        mean_len = sum(t.prompt_len + t.generated for t in act) / b_act + 0.5 * step_toks

        dt_tok = decode_step_time_sec(
            gpu_r, b_act, mean_len, cfg.tp_rollout, cfg.rollout_model, use_fp8_compute=True
        )
        if decode_speedup_fn is not None:
            dt_tok = dt_tok / decode_speedup_fn(b_act, mean_len)

        dt = step_toks * dt_tok
        rep_time[r] += dt
        rep_busy[r] += dt

        still_active: List[ReplicaTraj] = []
        for t in act:
            t.generated += step_toks
            t.weighted_step_tokens += policy_step * step_toks
            if t.generated >= t.target_len:
                lst = group_done.setdefault(t.prompt_id, [])
                lst.append(t)
                if len(lst) == cfg.group_size:
                    ready_groups.append(group_done.pop(t.prompt_id))
            else:
                still_active.append(t)
        active[r] = still_active

        added = 0
        while admit_one(r):
            added += 1
        if added > 0:
            dt_pre = prefill_time_sec(
                gpu_r, added * cfg.prompt_len, cfg.prompt_len, cfg.tp_rollout, cfg.rollout_model, use_fp8_compute=True
            )
            rep_time[r] += dt_pre
            rep_busy[r] += dt_pre

        if active[r]:
            heapq.heappush(heap, (rep_time[r], r))
        elif len(ready_groups) >= cfg.prompts_per_step:
            next_t = max(rep_time[r], trainer_free_at)
            rep_time[r] = next_t
            heapq.heappush(heap, (next_t, r))

    warm = min(3, max(0, len(step_end_times) - 3))
    if len(step_end_times) > warm + 1:
        total_ss_time = step_end_times[-1] - step_end_times[warm]
        n_ss_steps = len(step_end_times) - 1 - warm
        mean_step = total_ss_time / n_ss_steps
        mean_toks = float(np.mean(step_gen_tokens[warm + 1 :]))
    else:
        mean_step = (step_end_times[-1] / max(len(step_end_times), 1)) if step_end_times else 1e9
        mean_toks = float(np.mean(step_gen_tokens)) if step_gen_tokens else 0.0

    mean_train = float(np.mean(train_durations[warm:])) if len(train_durations) > warm else 0.0
    total_wall = step_end_times[-1] if step_end_times else 1.0
    roll_util = (sum(rep_busy) / max(n_replicas, 1)) / max(total_wall, 1e-9)
    train_util = sum(train_durations) / max(total_wall, 1e-9)
    eff_gpu_util = (n_rollout_gpus * min(1.0, roll_util) + n_train_gpus * min(1.0, train_util)) / total_gpus

    return {
        "mode": f"streaming_disagg_tau{tau_max}",
        "n_gpus": total_gpus,
        "n_rollout_gpus": n_rollout_gpus,
        "n_train_gpus": n_train_gpus,
        "rollout_gpu_frac": n_rollout_gpus / total_gpus,
        "tau_max": tau_max,
        "mean_step_s": mean_step,
        "mean_train_s": mean_train,
        "mean_sync_s": sync_s,
        "rollout_util_pct": 100.0 * min(1.0, roll_util),
        "train_util_pct": 100.0 * min(1.0, train_util),
        "eff_gpu_util_pct": 100.0 * eff_gpu_util,
        "steps_per_hour": 3600.0 / mean_step,
        "gen_toks_per_sec": mean_toks / max(mean_step, 1e-9),
        "mean_tokens_per_step": mean_toks,
        "mean_staleness": float(np.mean(traj_staleness_samples)) if traj_staleness_samples else 0.0,
        "mean_token_staleness": float(np.mean(token_staleness_samples)) if token_staleness_samples else 0.0,
        "max_staleness": float(np.max(traj_staleness_samples)) if traj_staleness_samples else 0.0,
        "reprefill_overhead_pct": 100.0 * (sum(rep_reprefill_s) / max(n_replicas, 1)) / max(total_wall, 1e-9),
        "staleness_gate_stalls": staleness_gate_stalls,
        "completed_steps": len(step_end_times),
    }


def find_best_split_streaming(
    cfg: ClusterConfig, tau_max: int = 2
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Sweep rollout GPU fraction to find optimal pool split for streaming disaggregation."""
    sweep = []
    for frac in [0.50, 0.625, 0.75, 0.8125, 0.875]:
        res = run_streaming_disaggregated(cfg, rollout_gpu_frac=frac, tau_max=tau_max)
        sweep.append(res)
    best = min(sweep, key=lambda x: x["mean_step_s"])
    return best, sweep


def run_pathway_a_experiments() -> Dict[str, object]:
    """Run full Pathway A benchmark suite across cluster sizes, G, and tail heaviness."""
    results: Dict[str, object] = {}

    # 1. Scale sweep: 64, 128, 256 GPUs (H100, G=8, heavy-tailed Pareto alpha=1.65)
    scale_rows = []
    for n_gpus in [64, 128, 256]:
        prompts = 32 * (n_gpus // 64)
        cfg = ClusterConfig(
            n_gpus=n_gpus, prompts_per_step=prompts, group_size=8, n_steps=14, pareto_alpha=1.65
        )
        naive = run_colocated_verl(cfg, naive_reshard=True)
        verl = run_colocated_verl(cfg, naive_reshard=False)
        static_best = min(
            [run_static_disaggregated(cfg, f) for f in [0.625, 0.75, 0.8125, 0.875]],
            key=lambda x: x["mean_step_s"],
        )
        stream_tau1, _ = find_best_split_streaming(cfg, tau_max=1)
        stream_tau2, _ = find_best_split_streaming(cfg, tau_max=2)
        stream_tau4, _ = find_best_split_streaming(cfg, tau_max=4)

        scale_rows.append({
            "n_gpus": n_gpus,
            "prompts_per_step": prompts,
            "naive_colocated": naive,
            "verl_colocated": verl,
            "static_disagg": static_best,
            "stream_tau1": stream_tau1,
            "stream_tau2": stream_tau2,
            "stream_tau4": stream_tau4,
            "speedup_verl_over_naive": naive["mean_step_s"] / verl["mean_step_s"],
            "speedup_static_over_verl": verl["mean_step_s"] / static_best["mean_step_s"],
            "speedup_stream_tau1_over_verl": verl["mean_step_s"] / stream_tau1["mean_step_s"],
            "speedup_stream_tau2_over_verl": verl["mean_step_s"] / stream_tau2["mean_step_s"],
            "speedup_stream_tau4_over_verl": verl["mean_step_s"] / stream_tau4["mean_step_s"],
        })
    results["scale_sweep"] = scale_rows

    # 2. Tail-heaviness sweep on 128 GPUs (light tail -> extreme heavy tail)
    tail_rows = []
    tail_regimes = [
        ("light_tail_short", "lognormal", {"lognorm_mu": 7.0, "lognorm_sigma": 0.40, "max_cot_len": 8192}),
        ("moderate_lognorm", "lognormal", {"lognorm_mu": 7.8, "lognorm_sigma": 0.85, "max_cot_len": 32768}),
        ("heavy_pareto_a2.0", "pareto", {"pareto_alpha": 2.0, "pareto_scale": 1500.0, "max_cot_len": 65536}),
        ("heavy_pareto_a1.65", "pareto", {"pareto_alpha": 1.65, "pareto_scale": 1500.0, "max_cot_len": 65536}),
        ("extreme_pareto_a1.3", "pareto", {"pareto_alpha": 1.30, "pareto_scale": 1500.0, "max_cot_len": 65536}),
    ]
    for label, dist, kwargs in tail_regimes:
        cfg = ClusterConfig(n_gpus=128, prompts_per_step=64, group_size=8, n_steps=14, dist=dist, **kwargs)
        rng_chk = np.random.default_rng(cfg.seed)
        sample_l = sample_cot_lengths(
            rng_chk, 256, 8, dist=dist, max_len=cfg.max_cot_len,
            pareto_alpha=cfg.pareto_alpha, pareto_scale=cfg.pareto_scale,
            lognorm_mu=cfg.lognorm_mu, lognorm_sigma=cfg.lognorm_sigma,
            prompt_corr=cfg.prompt_corr,
        )
        verl = run_colocated_verl(cfg)
        static_d = min(
            [run_static_disaggregated(cfg, f) for f in [0.625, 0.75, 0.8125, 0.875]],
            key=lambda x: x["mean_step_s"],
        )
        stream_d, _ = find_best_split_streaming(cfg, tau_max=2)
        tail_rows.append({
            "regime": label,
            "p50_len": float(np.percentile(sample_l, 50)),
            "p95_len": float(np.percentile(sample_l, 95)),
            "p99_len": float(np.percentile(sample_l, 99)),
            "p99_to_p50_ratio": float(np.percentile(sample_l, 99) / max(np.percentile(sample_l, 50), 1.0)),
            "verl_step_s": verl["mean_step_s"],
            "verl_bubble_pct": verl["rollout_idle_bubble_pct"],
            "static_step_s": static_d["mean_step_s"],
            "stream_step_s": stream_d["mean_step_s"],
            "stream_speedup_vs_verl": verl["mean_step_s"] / stream_d["mean_step_s"],
            "static_speedup_vs_verl": verl["mean_step_s"] / static_d["mean_step_s"],
            "stream_best_split": stream_d["rollout_gpu_frac"],
            "stream_mean_staleness": stream_d["mean_staleness"],
            "verl_toks_per_step": verl["mean_tokens_per_step"],
            "stream_toks_per_step": stream_d["mean_tokens_per_step"],
        })
    results["tail_sweep"] = tail_rows

    # 3. Group size G=8 vs G=16 on 128 GPUs
    g_rows = []
    for g_size, prompts in [(8, 64), (16, 32), (16, 64)]:
        cfg = ClusterConfig(
            n_gpus=128, prompts_per_step=prompts, group_size=g_size, n_steps=14, pareto_alpha=1.65
        )
        verl = run_colocated_verl(cfg)
        stream_d, _ = find_best_split_streaming(cfg, tau_max=2)
        g_rows.append({
            "group_size": g_size,
            "prompts_per_step": prompts,
            "total_trajs": g_size * prompts,
            "verl_step_s": verl["mean_step_s"],
            "stream_step_s": stream_d["mean_step_s"],
            "stream_speedup_vs_verl": verl["mean_step_s"] / stream_d["mean_step_s"],
            "verl_bubble_pct": verl["rollout_idle_bubble_pct"],
            "stream_util_pct": stream_d["eff_gpu_util_pct"],
        })
    results["group_size_sweep"] = g_rows

    # 4. Rollout/Train ratio drift penalty during RLVR emergent reasoning growth
    drift_rows = []
    fixed_split = 0.625
    for scale_mult, label in [(0.7, "early_rl_0.7x"), (1.4, "mid_rl_1.4x"), (2.4, "late_rl_2.4x")]:
        cfg = ClusterConfig(
            n_gpus=128, prompts_per_step=64, group_size=8, n_steps=14,
            pareto_alpha=1.65, pareto_scale=1200.0 * scale_mult,
        )
        verl = run_colocated_verl(cfg)
        stream_fixed = run_streaming_disaggregated(cfg, rollout_gpu_frac=fixed_split, tau_max=2)
        stream_elastic, _ = find_best_split_streaming(cfg, tau_max=2)
        drift_rows.append({
            "stage": label,
            "scale_mult": scale_mult,
            "verl_step_s": verl["mean_step_s"],
            "stream_fixed_split_s": stream_fixed["mean_step_s"],
            "stream_elastic_split_s": stream_elastic["mean_step_s"],
            "elastic_optimal_frac": stream_elastic["rollout_gpu_frac"],
            "fixed_split_penalty_pct": 100.0 * (stream_fixed["mean_step_s"] - stream_elastic["mean_step_s"]) / stream_elastic["mean_step_s"],
        })
    results["cot_drift_test"] = drift_rows

    return results


if __name__ == "__main__":
    res = run_pathway_a_experiments()
    print("=== Pathway A: Scale Sweep (H100, G=8, Pareto alpha=1.65) ===")
    for row in res["scale_sweep"]:
        print(
            f"N={row['n_gpus']:3d} | Naive={row['naive_colocated']['mean_step_s']:6.1f}s "
            f"| veRL={row['verl_colocated']['mean_step_s']:6.1f}s (bubble {row['verl_colocated']['rollout_idle_bubble_pct']:4.1f}%) "
            f"| StaticDisagg={row['static_disagg']['mean_step_s']:6.1f}s ({row['speedup_static_over_verl']:.2f}x) "
            f"| Stream(t=1)={row['stream_tau1']['mean_step_s']:6.1f}s ({row['speedup_stream_tau1_over_verl']:.2f}x) "
            f"| Stream(t=2)={row['stream_tau2']['mean_step_s']:6.1f}s ({row['speedup_stream_tau2_over_verl']:.2f}x, "
            f"avg_tau={row['stream_tau2']['mean_staleness']:.2f})"
        )
    print("\n=== Pathway A: Tail-Heaviness Sweep (128x H100) ===")
    for row in res["tail_sweep"]:
        print(
            f"{row['regime']:22s} | P99/P50={row['p99_to_p50_ratio']:5.1f}x "
            f"| veRL={row['verl_step_s']:6.1f}s (bubble {row['verl_bubble_pct']:4.1f}%) "
            f"| Static={row['static_step_s']:6.1f}s ({row['static_speedup_vs_verl']:.2f}x) "
            f"| StreamRL={row['stream_step_s']:6.1f}s ({row['stream_speedup_vs_verl']:.2f}x) "
            f"| toks_ratio={row['stream_toks_per_step']/row['verl_toks_per_step']:.2f}"
        )
