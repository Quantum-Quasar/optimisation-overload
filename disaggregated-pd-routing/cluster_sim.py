"""Discrete-Event Continuous-Batching Cluster Simulator for LLM Serving.

Compares 5 serving architectures on 8-16 H100/B200 GPUs:
  1. `naive_fcfs`      : Colocated continuous batching without chunked prefill (head-of-line blocking)
  2. `chunked_prefill` : Sarathi-Serve / vLLM V1 token-budgeted chunked prefill (configurable C)
  3. `static_pd`       : Static Prefill-Decode disaggregation (fixed N_P : N_D, blocking or pipelined)
  4. `dynamic_pd`      : Elastic role-switching PD disaggregation + KV-cache-aware prefix routing
  5. `mooncake_pool`   : Mooncake-style global KVCache pool + prefix-hit routing + transfer-vs-recompute gate

Evaluates joint (TTFT, TPOT) SLO goodput across:
  - Chat (short prompt / medium output)
  - Long-Context RAG / Summarization (8K-64K prompt / short output)
  - Reasoning / Codegen (short prompt / long output)
  - Diurnal Workload Shift (RAG -> Chat -> Reasoning phase transitions)
"""

from __future__ import annotations

import heapq
import random
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from hardware_models import (
    GPUS,
    INTERCONNECTS,
    MODELS,
    iteration_time_s,
    prefill_time_s,
    replica_kv_capacity_tokens,
)
from kv_breakeven import kv_transfer_time_s


@dataclass
class Request:
    req_id: int
    arrival_time: float
    prompt_len: int
    output_len: int
    prefix_id: int
    prefix_len: int

    # Runtime state
    prefill_done_tokens: int = 0
    decode_done_tokens: int = 0
    first_token_time: Optional[float] = None
    completion_time: Optional[float] = None
    itl_samples_ms: List[float] = field(default_factory=list)
    last_token_time: Optional[float] = None
    kv_transfer_s: float = 0.0
    prefix_hit_tokens: int = 0
    remote_fetch_s: float = 0.0

    @property
    def ttft_s(self) -> float:
        if self.first_token_time is None:
            return float("inf")
        return self.first_token_time - self.arrival_time

    @property
    def tpot_ms(self) -> float:
        if self.completion_time is None or self.first_token_time is None:
            return float("inf")
        if self.output_len <= 1:
            return 0.0
        return 1e3 * (self.completion_time - self.first_token_time) / (self.output_len - 1)

    @property
    def max_itl_ms(self) -> float:
        return max(self.itl_samples_ms) if self.itl_samples_ms else 0.0


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    arrival_rate_rps: float
    duration_s: float
    prompt_choices: Tuple[int, ...]
    output_range: Tuple[int, int]
    prefix_fraction: float          # Fraction of prompt shared across prefix_pool_size groups
    prefix_pool_size: int
    ttft_slo_s: float
    tpot_slo_ms: float


@dataclass(frozen=True)
class SimConfig:
    gpu_key: str = "H100"
    model_key: str = "llama3_70b_gqa_fp8"
    num_gpus: int = 16
    tp: int = 2
    interconnect_key: str = "ib_400g"
    policy: str = "chunked_prefill"  # naive_fcfs | chunked_prefill | static_pd | dynamic_pd | mooncake_pool
    chunk_size: int = 512            # For chunked_prefill
    num_prefill_replicas: int = 4    # Initial N_P for PD policies
    pipelined_kv: bool = True        # Layer-wise pipelined vs. blocking KV transfer
    rebalance_interval_s: float = 2.5
    switch_overhead_s: float = 0.25  # Elastic role-switch drain penalty
    local_prefix_cap: int = 12       # Local GPU HBM prefix LRU capacity per replica
    global_pool_cap: int = 256       # Mooncake global host-DRAM KVCache pool capacity
    mooncake_gate: bool = True       # Transfer-vs-recompute gating for Mooncake
    seed: int = 42


@dataclass
class SimResult:
    policy: str
    workload: str
    total_arrived: int
    total_completed: int
    slo_compliant: int
    goodput_rps: float
    throughput_rps: float
    slo_attainment_pct: float
    p50_ttft_s: float
    p95_ttft_s: float
    p50_tpot_ms: float
    p95_tpot_ms: float
    p95_max_itl_ms: float
    avg_prefill_util_pct: float
    avg_decode_util_pct: float
    stranding_pct: float
    prefix_hit_rate_pct: float
    remote_pool_hits: int
    gate_fallbacks: int
    role_switches: int
    final_np_nd: Tuple[int, int]


def generate_requests(workload: WorkloadSpec, seed: int = 42) -> List[Request]:
    """Generate deterministic Poisson arrivals for a single-regime workload."""
    rng = random.Random(seed)
    reqs: List[Request] = []
    t = 0.0
    req_id = 0
    while t < workload.duration_s:
        dt = rng.expovariate(workload.arrival_rate_rps)
        t += dt
        if t >= workload.duration_s:
            break
        p_len = rng.choice(workload.prompt_choices)
        o_len = rng.randint(workload.output_range[0], workload.output_range[1])
        if rng.random() < 0.65:
            pid = rng.randint(0, max(0, int(workload.prefix_pool_size * 0.30) - 1))
        else:
            pid = rng.randint(0, max(0, workload.prefix_pool_size - 1))
        pref_len = int(p_len * workload.prefix_fraction)
        reqs.append(Request(
            req_id=req_id,
            arrival_time=t,
            prompt_len=p_len,
            output_len=o_len,
            prefix_id=pid,
            prefix_len=pref_len,
        ))
        req_id += 1
    return reqs


def generate_diurnal_requests(
    phases: List[Tuple[WorkloadSpec, float]],
    seed: int = 42,
) -> Tuple[List[Request], float]:
    """Generate a multi-phase diurnal workload shifting across regimes."""
    rng = random.Random(seed)
    reqs: List[Request] = []
    t_offset = 0.0
    req_id = 0
    for wl, dur in phases:
        t = 0.0
        while t < dur:
            dt = rng.expovariate(wl.arrival_rate_rps)
            t += dt
            if t >= dur:
                break
            p_len = rng.choice(wl.prompt_choices)
            o_len = rng.randint(wl.output_range[0], wl.output_range[1])
            if rng.random() < 0.65:
                pid = rng.randint(0, max(0, int(wl.prefix_pool_size * 0.30) - 1))
            else:
                pid = rng.randint(0, max(0, wl.prefix_pool_size - 1))
            pref_len = int(p_len * wl.prefix_fraction)
            req = Request(
                req_id=req_id,
                arrival_time=t_offset + t,
                prompt_len=p_len,
                output_len=o_len,
                prefix_id=pid,
                prefix_len=pref_len,
            )
            req._ttft_slo_s = wl.ttft_slo_s      # type: ignore[attr-defined]
            req._tpot_slo_ms = wl.tpot_slo_ms    # type: ignore[attr-defined]
            reqs.append(req)
            req_id += 1
        t_offset += dur
    return reqs, t_offset


class ReplicaState:
    def __init__(self, replica_id: int, role: str, kv_cap_tokens: int, max_cached_prefixes: int = 12):
        self.replica_id = replica_id
        self.role = role  # "colocated", "prefill", "decode"
        self.kv_cap_tokens = kv_cap_tokens
        self.prefill_queue: Deque[Request] = deque()
        self.decode_active: List[Request] = []
        self.decode_waiting: Deque[Request] = deque()
        self.busy_until: float = 0.0
        self.waiting_blocking_xfer: bool = False
        self.step_scheduled: bool = False
        self.active_time_s: float = 0.0
        self.prefill_busy_s: float = 0.0
        self.decode_busy_s: float = 0.0
        self.window_p_busy_s: float = 0.0
        self.window_d_busy_s: float = 0.0
        self.nic_free_at: float = 0.0
        self.prefix_lru: OrderedDict[int, int] = OrderedDict()
        self.max_cached_prefixes = max_cached_prefixes
        self.draining_to_role: Optional[str] = None

    @property
    def used_kv_tokens(self) -> int:
        used = sum(r.prompt_len + r.decode_done_tokens for r in self.decode_active)
        if self.prefill_queue:
            used += self.prefill_queue[0].prefill_done_tokens
        return used

    def has_prefix(self, prefix_id: int) -> bool:
        return prefix_id in self.prefix_lru

    def record_prefix(self, prefix_id: int, prefix_len: int) -> None:
        if prefix_len <= 0:
            return
        if prefix_id in self.prefix_lru:
            self.prefix_lru.move_to_end(prefix_id)
        else:
            self.prefix_lru[prefix_id] = prefix_len
            if len(self.prefix_lru) > self.max_cached_prefixes:
                self.prefix_lru.popitem(last=False)


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(p * len(s)))
    return s[idx]


def run_simulation(
    config: SimConfig,
    workload: WorkloadSpec,
    custom_requests: Optional[List[Request]] = None,
    custom_duration_s: Optional[float] = None,
) -> SimResult:
    """Run deterministic discrete-event simulation for a cluster configuration."""
    gpu = GPUS[config.gpu_key]
    model = MODELS[config.model_key]
    ic = INTERCONNECTS[config.interconnect_key]

    assert config.num_gpus % config.tp == 0, "num_gpus must be divisible by tp"
    num_replicas = config.num_gpus // config.tp
    kv_cap = replica_kv_capacity_tokens(gpu, model, config.tp)
    assert kv_cap > 0, f"Model {config.model_key} does not fit on {config.gpu_key} TP={config.tp}"

    if custom_requests is not None:
        requests = []
        for r in custom_requests:
            nr = Request(
                req_id=r.req_id,
                arrival_time=r.arrival_time,
                prompt_len=r.prompt_len,
                output_len=r.output_len,
                prefix_id=r.prefix_id,
                prefix_len=r.prefix_len,
            )
            if hasattr(r, "_ttft_slo_s"):
                nr._ttft_slo_s = r._ttft_slo_s      # type: ignore[attr-defined]
                nr._tpot_slo_ms = r._tpot_slo_ms    # type: ignore[attr-defined]
            requests.append(nr)
        duration_s = custom_duration_s if custom_duration_s is not None else workload.duration_s
    else:
        requests = generate_requests(workload, seed=config.seed)
        duration_s = workload.duration_s

    is_pd = config.policy in ("static_pd", "dynamic_pd", "mooncake_pool")
    replicas: List[ReplicaState] = []
    if is_pd:
        np_init = max(1, min(num_replicas - 1, config.num_prefill_replicas))
        for i in range(num_replicas):
            role = "prefill" if i < np_init else "decode"
            replicas.append(ReplicaState(i, role, kv_cap, max_cached_prefixes=config.local_prefix_cap))
    else:
        for i in range(num_replicas):
            replicas.append(ReplicaState(i, "colocated", kv_cap, max_cached_prefixes=config.local_prefix_cap))

    global_kv_pool: OrderedDict[int, int] = OrderedDict()
    fabric_free_at: float = 0.0

    # Events: ARRIVAL | REPLICA_STEP | START_BLOCKING_XFER | KV_ARRIVED | REBALANCE
    events: List[Tuple[float, int, str, object]] = []
    ev_seq = 0

    def push_event(t: float, etype: str, payload: object) -> None:
        nonlocal ev_seq
        ev_seq += 1
        heapq.heappush(events, (t, ev_seq, etype, payload))

    for r in requests:
        push_event(r.arrival_time, "ARRIVAL", r)

    if config.policy in ("dynamic_pd", "mooncake_pool"):
        t_reb = config.rebalance_interval_s
        while t_reb < duration_s:
            push_event(t_reb, "REBALANCE", None)
            t_reb += config.rebalance_interval_s

    completed: List[Request] = []
    role_switches = 0
    prefix_hits = 0
    remote_pool_hits = 0
    gate_fallbacks = 0
    sim_end_horizon = duration_s + 90.0

    def kick_replica(rep: ReplicaState, now: float) -> None:
        """Guarantees zero missed wakeups and zero duplicate scheduled steps."""
        if rep.step_scheduled or rep.waiting_blocking_xfer:
            return
        if rep.prefill_queue or rep.decode_active or rep.decode_waiting or rep.draining_to_role is not None:
            wake_t = max(now, rep.busy_until)
            if wake_t < sim_end_horizon:
                rep.step_scheduled = True
                push_event(wake_t, "REPLICA_STEP", rep.replica_id)

    def choose_colocated_replica(req: Request) -> ReplicaState:
        best = None
        best_score = float("inf")
        for rep in replicas:
            load = sum(x.prompt_len for x in rep.prefill_queue) / 2048.0 + len(rep.decode_active) * 0.15
            if rep.has_prefix(req.prefix_id):
                load -= 0.75
            if load < best_score:
                best_score = load
                best = rep
        assert best is not None
        return best

    def choose_prefill_replica(req: Request, now: float) -> ReplicaState:
        p_reps = [r for r in replicas if r.role == "prefill" and r.draining_to_role is None]
        if not p_reps:
            p_reps = [r for r in replicas if r.role == "prefill"]
        if not p_reps:
            p_reps = replicas
        best = None
        best_score = float("inf")
        for rep in p_reps:
            backlog = sum(x.prompt_len for x in rep.prefill_queue) + max(0.0, rep.busy_until - now) * 1.5e4
            if config.policy in ("dynamic_pd", "mooncake_pool") and rep.has_prefix(req.prefix_id):
                backlog -= req.prefix_len * 0.9
            if backlog < best_score:
                best_score = backlog
                best = rep
        assert best is not None
        return best

    def choose_decode_replica() -> ReplicaState:
        d_reps = [r for r in replicas if r.role == "decode" and r.draining_to_role is None]
        if not d_reps:
            d_reps = [r for r in replicas if r.role == "decode"]
        if not d_reps:
            d_reps = replicas
        return min(d_reps, key=lambda r: (r.used_kv_tokens + len(r.decode_waiting) * 2048, len(r.decode_active)))

    def execute_colocated_step(rep: ReplicaState, now: float) -> None:
        nonlocal prefix_hits
        if not rep.prefill_queue and not rep.decode_active:
            return

        if config.policy == "naive_fcfs":
            if rep.prefill_queue:
                req = rep.prefill_queue[0]
                if rep.used_kv_tokens + req.prompt_len <= rep.kv_cap_tokens or not rep.decode_active:
                    rep.prefill_queue.popleft()
                    cached = req.prefix_len if (req.prefix_len > 0 and rep.has_prefix(req.prefix_id)) else 0
                    if cached > 0:
                        prefix_hits += 1
                        req.prefix_hit_tokens = cached
                    dt = prefill_time_s(gpu, model, config.tp, req.prompt_len, prefix_cached=cached)
                    rep.record_prefix(req.prefix_id, req.prefix_len)
                    finish_t = now + dt
                    rep.busy_until = finish_t
                    rep.active_time_s += dt
                    rep.prefill_busy_s += dt
                    req.prefill_done_tokens = req.prompt_len
                    req.decode_done_tokens = 1
                    req.first_token_time = finish_t
                    req.last_token_time = finish_t
                    if req.output_len <= 1:
                        req.completion_time = finish_t
                        completed.append(req)
                    else:
                        rep.decode_active.append(req)
                    kick_replica(rep, finish_t)
                    return

            if rep.decode_active:
                kv_sum = sum(r.prompt_len + r.decode_done_tokens for r in rep.decode_active)
                dt = iteration_time_s(gpu, model, config.tp, kv_sum, len(rep.decode_active), 0, 0)
                finish_t = now + dt
                rep.busy_until = finish_t
                rep.active_time_s += dt
                rep.decode_busy_s += dt
                still_active: List[Request] = []
                for d_req in rep.decode_active:
                    if d_req.last_token_time is not None:
                        d_req.itl_samples_ms.append(1e3 * (finish_t - d_req.last_token_time))
                    d_req.last_token_time = finish_t
                    d_req.decode_done_tokens += 1
                    if d_req.decode_done_tokens >= d_req.output_len:
                        d_req.completion_time = finish_t
                        completed.append(d_req)
                    else:
                        still_active.append(d_req)
                rep.decode_active = still_active
                kick_replica(rep, finish_t)
            return

        # --- Chunked Prefill (Sarathi-Serve / vLLM V1) ---
        budget = config.chunk_size
        prefill_toks = 0
        prefill_ctx_sum = 0
        promoted: List[Request] = []

        while rep.prefill_queue and prefill_toks < budget:
            req = rep.prefill_queue[0]
            if req.prefill_done_tokens == 0:
                if rep.used_kv_tokens + req.prompt_len > rep.kv_cap_tokens and rep.decode_active:
                    break
                if req.prefix_len > 0 and rep.has_prefix(req.prefix_id):
                    req.prefill_done_tokens = req.prefix_len
                    req.prefix_hit_tokens = req.prefix_len
                    prefix_hits += 1
            rem = req.prompt_len - req.prefill_done_tokens
            take = min(rem, budget - prefill_toks)
            if take <= 0:
                rep.prefill_queue.popleft()
                promoted.append(req)
                continue
            avg_pos = req.prefill_done_tokens + 0.5 * take
            prefill_ctx_sum += int(take * avg_pos)
            req.prefill_done_tokens += take
            prefill_toks += take
            if req.prefill_done_tokens >= req.prompt_len:
                rep.prefill_queue.popleft()
                rep.record_prefix(req.prefix_id, req.prefix_len)
                promoted.append(req)

        dec_kv_sum = sum(r.prompt_len + r.decode_done_tokens for r in rep.decode_active)
        dt = iteration_time_s(
            gpu, model, config.tp,
            decode_kv_tokens_sum=dec_kv_sum,
            decode_batch_size=len(rep.decode_active),
            prefill_chunk_tokens=prefill_toks,
            prefill_ctx_tokens_sum=prefill_ctx_sum,
        )
        if dt <= 0.0:
            return
        finish_t = now + dt
        rep.busy_until = finish_t
        rep.active_time_s += dt
        if prefill_toks > 0:
            rep.prefill_busy_s += dt
        if rep.decode_active:
            rep.decode_busy_s += dt

        still_active = []
        for d_req in rep.decode_active:
            if d_req.last_token_time is not None:
                d_req.itl_samples_ms.append(1e3 * (finish_t - d_req.last_token_time))
            d_req.last_token_time = finish_t
            d_req.decode_done_tokens += 1
            if d_req.decode_done_tokens >= d_req.output_len:
                d_req.completion_time = finish_t
                completed.append(d_req)
            else:
                still_active.append(d_req)

        for p_req in promoted:
            p_req.decode_done_tokens = 1
            p_req.first_token_time = finish_t
            p_req.last_token_time = finish_t
            if p_req.output_len <= 1:
                p_req.completion_time = finish_t
                completed.append(p_req)
            else:
                still_active.append(p_req)

        rep.decode_active = still_active
        kick_replica(rep, finish_t)

    def execute_prefill_step(rep: ReplicaState, now: float) -> None:
        nonlocal prefix_hits, remote_pool_hits, gate_fallbacks, fabric_free_at
        if not rep.prefill_queue:
            if rep.draining_to_role == "decode":
                rep.role = "decode"
                rep.draining_to_role = None
                rep.busy_until = now + 0.05
                kick_replica(rep, rep.busy_until)
            return

        req = rep.prefill_queue.popleft()
        cached_tokens = 0
        remote_fetch_s = 0.0

        if req.prefix_len > 0 and rep.has_prefix(req.prefix_id):
            cached_tokens = req.prefix_len
            req.prefix_hit_tokens = cached_tokens
            prefix_hits += 1
        elif config.policy == "mooncake_pool" and req.prefix_len > 0 and req.prefix_id in global_kv_pool:
            t_recompute = prefill_time_s(gpu, model, config.tp, req.prefix_len, prefix_cached=0)
            t_wire = kv_transfer_time_s(model, ic, req.prefix_len) + ic.setup_latency_ms * 1e-3
            fabric_wait = max(0.0, fabric_free_at - now)
            t_fetch_total = fabric_wait + t_wire
            if (not config.mooncake_gate) or (t_fetch_total < t_recompute):
                cached_tokens = req.prefix_len
                req.prefix_hit_tokens = cached_tokens
                prefix_hits += 1
                remote_pool_hits += 1
                remote_fetch_s = t_fetch_total
                req.remote_fetch_s = remote_fetch_s
                fabric_free_at = max(now, fabric_free_at) + t_wire
            else:
                gate_fallbacks += 1

        t_p = prefill_time_s(gpu, model, config.tp, req.prompt_len, prefix_cached=cached_tokens)
        rep.record_prefix(req.prefix_id, req.prefix_len)
        if config.policy == "mooncake_pool" and req.prefix_len > 0:
            global_kv_pool[req.prefix_id] = req.prefix_len
            global_kv_pool.move_to_end(req.prefix_id)
            if len(global_kv_pool) > config.global_pool_cap:
                global_kv_pool.popitem(last=False)

        prefill_start = now + remote_fetch_s
        prefill_end = prefill_start + t_p

        if config.pipelined_kv:
            d_rep = choose_decode_replica()
            t_x_wire = kv_transfer_time_s(model, ic, req.prompt_len)
            setup_s = ic.setup_latency_ms * 1e-3
            n_l = model.num_layers
            # Layer-wise pipelined transfer starts after layer 1 completes
            nic_start = max(prefill_start + (t_p / n_l), rep.nic_free_at, d_rep.nic_free_at)
            nic_end = nic_start + t_x_wire + setup_s
            kv_ready_t = max(prefill_end + (t_x_wire / n_l), nic_end)
            rep.nic_free_at = nic_end
            d_rep.nic_free_at = nic_end
            rep.busy_until = prefill_end

            busy_dt = prefill_end - now
            rep.active_time_s += busy_dt
            rep.prefill_busy_s += busy_dt
            rep.window_p_busy_s += busy_dt

            req.kv_transfer_s = kv_ready_t - prefill_end
            req.prefill_done_tokens = req.prompt_len
            req.decode_done_tokens = 1
            req.first_token_time = kv_ready_t
            req.last_token_time = kv_ready_t

            if req.output_len <= 1:
                req.completion_time = kv_ready_t
                completed.append(req)
            elif kv_ready_t < sim_end_horizon:
                push_event(kv_ready_t, "KV_ARRIVED", (d_rep.replica_id, req))

            if rep.draining_to_role == "decode" and not rep.prefill_queue:
                rep.role = "decode"
                rep.draining_to_role = None
                rep.busy_until += 0.05
            kick_replica(rep, rep.busy_until)
        else:
            # Blocking KV transfer: acquire NIC at prefill_end (no phantom future NIC lock!)
            rep.waiting_blocking_xfer = True
            rep.busy_until = prefill_end
            busy_dt = prefill_end - now
            rep.active_time_s += busy_dt
            rep.prefill_busy_s += busy_dt
            rep.window_p_busy_s += busy_dt
            if prefill_end < sim_end_horizon:
                push_event(prefill_end, "START_BLOCKING_XFER", (rep.replica_id, req))

    def execute_blocking_xfer(rep: ReplicaState, req: Request, now: float) -> None:
        d_rep = choose_decode_replica()
        t_x_wire = kv_transfer_time_s(model, ic, req.prompt_len)
        setup_s = ic.setup_latency_ms * 1e-3
        nic_start = max(now, rep.nic_free_at, d_rep.nic_free_at)
        kv_ready_t = nic_start + t_x_wire + setup_s
        rep.nic_free_at = kv_ready_t
        d_rep.nic_free_at = kv_ready_t
        rep.waiting_blocking_xfer = False
        rep.busy_until = kv_ready_t

        xfer_dt = kv_ready_t - now
        rep.active_time_s += xfer_dt
        rep.prefill_busy_s += xfer_dt
        rep.window_p_busy_s += xfer_dt

        req.kv_transfer_s = xfer_dt
        req.prefill_done_tokens = req.prompt_len
        req.decode_done_tokens = 1
        req.first_token_time = kv_ready_t
        req.last_token_time = kv_ready_t

        if req.output_len <= 1:
            req.completion_time = kv_ready_t
            completed.append(req)
        elif kv_ready_t < sim_end_horizon:
            push_event(kv_ready_t, "KV_ARRIVED", (d_rep.replica_id, req))

        if rep.draining_to_role == "decode" and not rep.prefill_queue:
            rep.role = "decode"
            rep.draining_to_role = None
            rep.busy_until += 0.05
        kick_replica(rep, rep.busy_until)

    def execute_decode_step(rep: ReplicaState, now: float) -> None:
        if rep.draining_to_role is None:
            while rep.decode_waiting:
                cand = rep.decode_waiting[0]
                if rep.used_kv_tokens + cand.prompt_len + cand.output_len <= rep.kv_cap_tokens or not rep.decode_active:
                    rep.decode_waiting.popleft()
                    rep.decode_active.append(cand)
                else:
                    break

        if not rep.decode_active:
            if rep.draining_to_role == "prefill":
                rep.role = "prefill"
                rep.draining_to_role = None
                rep.busy_until = now + config.switch_overhead_s
                kick_replica(rep, rep.busy_until)
            return

        kv_sum = sum(r.prompt_len + r.decode_done_tokens for r in rep.decode_active)
        dt = iteration_time_s(gpu, model, config.tp, kv_sum, len(rep.decode_active), 0, 0)
        finish_t = now + dt
        rep.busy_until = finish_t
        rep.active_time_s += dt
        rep.decode_busy_s += dt
        rep.window_d_busy_s += dt

        still_active: List[Request] = []
        for d_req in rep.decode_active:
            if d_req.last_token_time is not None:
                d_req.itl_samples_ms.append(1e3 * (finish_t - d_req.last_token_time))
            d_req.last_token_time = finish_t
            d_req.decode_done_tokens += 1
            if d_req.decode_done_tokens >= d_req.output_len:
                d_req.completion_time = finish_t
                completed.append(d_req)
            else:
                still_active.append(d_req)
        rep.decode_active = still_active

        if rep.draining_to_role == "prefill" and not rep.decode_active:
            while rep.decode_waiting:
                w = rep.decode_waiting.popleft()
                other_d = choose_decode_replica()
                other_d.decode_waiting.append(w)
                kick_replica(other_d, finish_t)
            rep.role = "prefill"
            rep.draining_to_role = None
            rep.busy_until = finish_t + config.switch_overhead_s
            kick_replica(rep, rep.busy_until)
        else:
            kick_replica(rep, finish_t)

    def maybe_rebalance(now: float) -> None:
        """Damped work-proportional elastic P:D controller (zero oscillation).

        Estimates empirical optimal prefill share r_hat = W_P / (W_P + W_D) from
        rolling replica-seconds of prefill vs. decode work plus queued prefill backlog,
        and moves at most 1 replica per interval when no drain is in flight.
        """
        nonlocal role_switches
        total_p_work = sum(r.window_p_busy_s for r in replicas)
        total_d_work = sum(r.window_d_busy_s for r in replicas)
        for r in replicas:
            r.window_p_busy_s = 0.0
            r.window_d_busy_s = 0.0

        # Never start a new switch while any replica is draining
        if any(r.draining_to_role is not None for r in replicas):
            return

        p_reps = [r for r in replicas if r.role == "prefill"]
        d_reps = [r for r in replicas if r.role == "decode"]
        if not p_reps or not d_reps:
            return

        # Include queued prefill backlog work so sudden RAG bursts react promptly
        queued_p_work = sum(
            prefill_time_s(gpu, model, config.tp, x.prompt_len, prefix_cached=0)
            for r in p_reps for x in r.prefill_queue
        )
        eff_p_work = total_p_work + 0.5 * queued_p_work
        # Include decode KV pressure as effective decode demand
        d_kv_util = sum(r.used_kv_tokens / r.kv_cap_tokens for r in d_reps) / len(d_reps)
        eff_d_work = total_d_work * (1.0 + max(0.0, d_kv_util - 0.5))

        if eff_p_work + eff_d_work < 1e-4:
            return

        r_hat = eff_p_work / (eff_p_work + eff_d_work)
        target_np = max(1, min(num_replicas - 1, int(round(r_hat * num_replicas))))
        cur_np = len(p_reps)

        # Hysteresis: switch only when target differs by >= 1 and imbalance is clear
        if target_np > cur_np and len(d_reps) > 1 and (r_hat * num_replicas - cur_np) >= 0.65:
            cand = min(d_reps, key=lambda r: len(r.decode_active) + len(r.decode_waiting))
            if cand.decode_active or cand.decode_waiting:
                cand.draining_to_role = "prefill"
                while cand.decode_waiting:
                    w = cand.decode_waiting.popleft()
                    other = min([x for x in d_reps if x.replica_id != cand.replica_id], key=lambda x: x.used_kv_tokens)
                    other.decode_waiting.append(w)
                    kick_replica(other, now)
                kick_replica(cand, now)
            else:
                cand.role = "prefill"
                cand.busy_until = max(cand.busy_until, now + config.switch_overhead_s)
            role_switches += 1
        elif target_np < cur_np and len(p_reps) > 1 and (cur_np - r_hat * num_replicas) >= 0.65:
            cand = min(p_reps, key=lambda r: len(r.prefill_queue))
            if not cand.prefill_queue and cand.busy_until <= now + 1e-9 and not cand.waiting_blocking_xfer:
                cand.role = "decode"
                cand.busy_until = now + 0.05
            else:
                cand.draining_to_role = "decode"
                kick_replica(cand, now)
            role_switches += 1

    # --- Main Event Loop ---
    while events:
        now, _, etype, payload = heapq.heappop(events)
        if now > sim_end_horizon:
            break

        if etype == "ARRIVAL":
            req: Request = payload  # type: ignore[assignment]
            if is_pd:
                p_rep = choose_prefill_replica(req, now)
                p_rep.prefill_queue.append(req)
                kick_replica(p_rep, now)
            else:
                c_rep = choose_colocated_replica(req)
                c_rep.prefill_queue.append(req)
                kick_replica(c_rep, now)

        elif etype == "START_BLOCKING_XFER":
            p_id, req = payload  # type: ignore[misc]
            execute_blocking_xfer(replicas[p_id], req, now)

        elif etype == "KV_ARRIVED":
            d_id, req = payload  # type: ignore[misc]
            d_rep = replicas[d_id]
            if d_rep.role != "decode" or d_rep.draining_to_role == "prefill":
                d_rep = choose_decode_replica()
            d_rep.decode_waiting.append(req)
            kick_replica(d_rep, now)

        elif etype == "REPLICA_STEP":
            rep = replicas[payload]  # type: ignore[index]
            rep.step_scheduled = False
            if rep.waiting_blocking_xfer:
                continue
            if rep.busy_until > now + 1e-12:
                kick_replica(rep, now)
                continue
            if rep.role == "colocated":
                execute_colocated_step(rep, now)
            elif rep.role == "prefill":
                execute_prefill_step(rep, now)
            else:
                execute_decode_step(rep, now)

        elif etype == "REBALANCE":
            maybe_rebalance(now)

    total_arrived = len(requests)
    total_completed = len(completed)
    compliant = 0
    ttfts: List[float] = []
    tpots: List[float] = []
    max_itls: List[float] = []

    for r in completed:
        ttft_slo = getattr(r, "_ttft_slo_s", workload.ttft_slo_s)
        tpot_slo = getattr(r, "_tpot_slo_ms", workload.tpot_slo_ms)
        ttfts.append(r.ttft_s)
        tpots.append(r.tpot_ms)
        max_itls.append(r.max_itl_ms)
        if r.ttft_s <= ttft_slo and r.tpot_ms <= tpot_slo:
            compliant += 1

    if is_pd:
        p_utils = [min(1.0, r.prefill_busy_s / duration_s) for r in replicas if r.prefill_busy_s > 0 or r.role == "prefill"]
        d_utils = [min(1.0, r.decode_busy_s / duration_s) for r in replicas if r.decode_busy_s > 0 or r.role == "decode"]
        avg_p_util = 100.0 * (sum(p_utils) / max(1, len(p_utils)))
        avg_d_util = 100.0 * (sum(d_utils) / max(1, len(d_utils)))
        stranding_pct = abs(avg_p_util - avg_d_util)
        final_np = sum(1 for r in replicas if r.role == "prefill")
        final_nd = sum(1 for r in replicas if r.role == "decode")
    else:
        avg_util = 100.0 * sum(min(1.0, r.active_time_s / duration_s) for r in replicas) / num_replicas
        avg_p_util = avg_util
        avg_d_util = avg_util
        stranding_pct = 0.0
        final_np, final_nd = num_replicas, 0

    return SimResult(
        policy=config.policy,
        workload=workload.name,
        total_arrived=total_arrived,
        total_completed=total_completed,
        slo_compliant=compliant,
        goodput_rps=round(compliant / duration_s, 3),
        throughput_rps=round(total_completed / duration_s, 3),
        slo_attainment_pct=round(100.0 * compliant / max(1, total_arrived), 2),
        p50_ttft_s=round(_percentile(ttfts, 0.50), 4),
        p95_ttft_s=round(_percentile(ttfts, 0.95), 4),
        p50_tpot_ms=round(_percentile(tpots, 0.50), 2),
        p95_tpot_ms=round(_percentile(tpots, 0.95), 2),
        p95_max_itl_ms=round(_percentile(max_itls, 0.95), 2),
        avg_prefill_util_pct=round(avg_p_util, 1),
        avg_decode_util_pct=round(avg_d_util, 1),
        stranding_pct=round(stranding_pct, 1),
        prefix_hit_rate_pct=round(100.0 * prefix_hits / max(1, total_arrived), 1),
        remote_pool_hits=remote_pool_hits,
        gate_fallbacks=gate_fallbacks,
        role_switches=role_switches,
        final_np_nd=(final_np, final_nd),
    )
