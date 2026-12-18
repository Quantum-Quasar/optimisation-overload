"""Discrete-event DAG scheduler, speculative tool prefetch simulator, and exact bounds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import heapq
import math
import numpy as np

from workloads import AgentDAG


@dataclass(frozen=True)
class ScheduleResult:
    policy: str
    makespan_ms: float
    total_api_cost: float
    tool_calls_executed: int
    wasted_speculations: int
    start_times: Dict[str, float]
    end_times: Dict[str, float]


@dataclass(frozen=True)
class GrahamBounds:
    critical_path_ms: float
    total_work_ms: float
    lower_bound_ms: float
    upper_bound_ms: float


def graham_list_bounds(
    dag: AgentDAG,
    concurrency_cap: int,
    durations: Optional[Dict[str, float]] = None,
) -> GrahamBounds:
    """Exact Graham list-scheduling makespan bounds for a DAG under concurrency cap C.

    Lower bound: max(L_CP, W / C)
    Upper bound: L_CP + (W - L_CP) / C
    """
    if concurrency_cap < 1:
        raise ValueError("concurrency_cap must be >= 1")
    l_cp = dag.critical_path_length(durations)
    w = dag.total_work(durations)
    lb = max(l_cp, w / concurrency_cap)
    ub = l_cp + (w - l_cp) / concurrency_cap
    return GrahamBounds(l_cp, w, lb, ub)


def asymmetric_fanout_fifo_vs_cp_bound(
    num_short: int,
    short_ms: float,
    long_ms: float,
    concurrency_cap: int,
) -> Tuple[float, float, float]:
    """Closed-form makespan of the tool fan-out stage (excluding plan/reduce LLM)
    for num_short tasks of duration short_ms placed before 1 straggler of duration long_ms.

    Returns (fifo_stage_ms, cp_stage_ms, speedup_ratio).
    """
    if concurrency_cap < 1:
        raise ValueError("concurrency_cap must be >= 1")
    # FIFO dispatches the num_short short tasks first across C slots.
    # The straggler enters at wave floor(num_short / C) * short_ms.
    straggler_start_fifo = (num_short // concurrency_cap) * short_ms
    fifo_stage = max(
        math.ceil(num_short / concurrency_cap) * short_ms,
        straggler_start_fifo + long_ms,
    )
    # CP-first dispatches the straggler at t=0 on slot 0, and packs short tasks
    # onto the remaining (C-1) slots (plus slot 0 after long_ms if needed).
    if concurrency_cap == 1:
        cp_stage = num_short * short_ms + long_ms
    else:
        waves_on_rest = math.ceil(num_short / (concurrency_cap - 1)) * short_ms
        if waves_on_rest <= long_ms:
            cp_stage = long_ms
        else:
            # Once straggler finishes at long_ms, all C slots drain remaining short tasks
            done_before_long = int(long_ms // short_ms) * (concurrency_cap - 1)
            rem = max(0, num_short - done_before_long)
            cp_stage = long_ms + math.ceil(rem / concurrency_cap) * short_ms
    return fifo_stage, cp_stage, fifo_stage / max(cp_stage, 1e-9)


def speculative_breakeven_confidence(
    overlap_saved_ms: float,
    api_cost_usd: float,
    latency_value_usd_per_s: float,
    contention_delay_ms: float = 0.0,
) -> float:
    """Exact break-even speculative prefetch confidence p*.

    Net utility per speculative prefetch:
      U(p) = lambda * [p * DeltaT_hit - (1 - p) * D_contend] - (1 - p) * c_tool >= 0
    where DeltaT_hit and D_contend are in seconds.

    Solving U(p*) = 0 gives:
      p* = (c_tool + lambda * D_contend) / (lambda * DeltaT_hit + c_tool + lambda * D_contend)
    """
    if overlap_saved_ms <= 0.0:
        return 1.0
    dt_s = overlap_saved_ms / 1000.0
    dc_s = max(0.0, contention_delay_ms) / 1000.0
    penalty = api_cost_usd + latency_value_usd_per_s * dc_s
    benefit = latency_value_usd_per_s * dt_s
    if benefit <= 0.0:
        return 1.0
    return penalty / (benefit + penalty)


def speculative_queue_stability_threshold(base_utilization_rho: float) -> float:
    """Exact minimum speculation accuracy p_stab required to keep a rate-limited queue stable.

    Base arrival rate lambda_0 = rho * R.
    Under blind speculation (1 speculative call per request; if wrong with prob 1-p,
    the true tool must also be called), effective arrival rate is:
      lambda_eff = lambda_0 * (1 + (1 - p)) = lambda_0 * (2 - p)
    Queue stability requires rho_eff = rho * (2 - p) < 1  <=>  p > 2 - 1 / rho.
    """
    if base_utilization_rho <= 0.5:
        return 0.0
    if base_utilization_rho >= 1.0:
        return 1.0
    return 2.0 - (1.0 / base_utilization_rho)


def sample_dag_durations(
    dag: AgentDAG,
    rng: np.random.Generator,
    in_burst: bool = False,
) -> Dict[str, float]:
    """Deterministically sample durations for every node in topological order."""
    durations: Dict[str, float] = {}
    for nid in dag.topological_order():
        durations[nid] = dag.nodes[nid].latency.sample(rng, in_burst=in_burst)
    return durations


def simulate_dag_schedule(
    dag: AgentDAG,
    durations: Dict[str, float],
    policy: str = "cp_heft",
    concurrency_cap: int = 4,
    rate_limit_rps: Optional[float] = None,
) -> ScheduleResult:
    """Discrete-event simulator for a single agentic DAG under concurrency & rate-limit caps.

    Policies:
      - 'sequential_react': Executes all nodes strictly sequentially (concurrency = 1).
      - 'static_llmcompiler_fifo': Parallel DAG execution with FIFO dispatch order
        (lexicographic node_id tie-break, representing emission order).
      - 'cp_heft': Parallel DAG execution prioritizing highest upward critical-path rank
        (computed from expected node latencies, i.e., static HEFT without oracle knowledge).
    """
    if policy not in ("sequential_react", "static_llmcompiler_fifo", "cp_heft"):
        raise ValueError(f"Unknown scheduling policy: {policy}")

    eff_cap = 1 if policy == "sequential_react" else max(1, concurrency_cap)
    # Upward ranks computed from expected means (realistic scheduler, no oracle)
    exp_ranks = dag.upward_ranks(durations=None)
    children = dag.children_map()
    rem_deps = {nid: len(n.deps) for nid, n in dag.nodes.items()}

    # Token bucket rate limiter for tool calls (min spacing = 1000 / rate_limit_rps ms)
    min_tool_gap_ms = (1000.0 / rate_limit_rps) if (rate_limit_rps and rate_limit_rps > 0) else 0.0
    next_tool_token_ms = 0.0

    start_times: Dict[str, float] = {}
    end_times: Dict[str, float] = {}

    # Track ready queues separately for LLM vs tool (LLM nodes don't consume tool rate-limit slots,
    # while tool nodes share the concurrency cap `eff_cap` and tool rate limiter).
    # In sequential_react, LLM and tools share the single global execution thread.
    ready_llm: List[str] = []
    ready_tool: List[str] = []
    for nid in sorted(dag.nodes.keys()):
        if rem_deps[nid] == 0:
            if dag.nodes[nid].kind == "llm":
                ready_llm.append(nid)
            else:
                ready_tool.append(nid)

    def sort_ready(q: List[str]) -> None:
        if policy == "cp_heft":
            q.sort(key=lambda nid: (-exp_ranks[nid], nid))
        else:
            q.sort()  # deterministic FIFO / emission order

    # Event heap: (time_ms, event_type, node_id)
    # event_type: 0 = node_finish, 1 = token_ready
    events: List[Tuple[float, int, str]] = []
    now = 0.0
    active_tools = 0
    active_llms = 0

    def try_dispatch(t: float) -> None:
        nonlocal active_tools, active_llms, next_tool_token_ms
        sort_ready(ready_llm)
        sort_ready(ready_tool)

        if policy == "sequential_react":
            if active_tools == 0 and active_llms == 0:
                if ready_llm:
                    nid = ready_llm.pop(0)
                    start_times[nid] = t
                    end_times[nid] = t + durations[nid]
                    active_llms += 1
                    heapq.heappush(events, (end_times[nid], 0, nid))
                elif ready_tool:
                    if t + 1e-9 < next_tool_token_ms:
                        heapq.heappush(events, (next_tool_token_ms, 1, "__token__"))
                        return
                    nid = ready_tool.pop(0)
                    start_times[nid] = t
                    end_times[nid] = t + durations[nid]
                    active_tools += 1
                    next_tool_token_ms = t + min_tool_gap_ms
                    heapq.heappush(events, (end_times[nid], 0, nid))
            return

        # Parallel policies: dispatch ready LLMs immediately, and ready tools up to eff_cap + rate limit
        while ready_llm:
            nid = ready_llm.pop(0)
            start_times[nid] = t
            end_times[nid] = t + durations[nid]
            active_llms += 1
            heapq.heappush(events, (end_times[nid], 0, nid))

        while ready_tool and active_tools < eff_cap:
            if t + 1e-9 < next_tool_token_ms:
                heapq.heappush(events, (next_tool_token_ms, 1, "__token__"))
                break
            nid = ready_tool.pop(0)
            start_times[nid] = t
            end_times[nid] = t + durations[nid]
            active_tools += 1
            next_tool_token_ms = t + min_tool_gap_ms
            heapq.heappush(events, (end_times[nid], 0, nid))

    try_dispatch(now)
    while events:
        t, etype, nid = heapq.heappop(events)
        now = t
        if etype == 0:
            if dag.nodes[nid].kind == "llm":
                active_llms -= 1
            else:
                active_tools -= 1
            for ch in children[nid]:
                rem_deps[ch] -= 1
                if rem_deps[ch] == 0:
                    if dag.nodes[ch].kind == "llm":
                        ready_llm.append(ch)
                    else:
                        ready_tool.append(ch)
        try_dispatch(now)

    makespan = max(end_times.values()) if end_times else 0.0
    total_cost = sum(n.api_cost for n in dag.nodes.values())
    tool_count = sum(1 for n in dag.nodes.values() if n.kind == "tool")
    return ScheduleResult(
        policy=policy,
        makespan_ms=makespan,
        total_api_cost=total_cost,
        tool_calls_executed=tool_count,
        wasted_speculations=0,
        start_times=start_times,
        end_times=end_times,
    )


@dataclass(frozen=True)
class SpeculativeBatchMetrics:
    policy: str
    mean_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    mean_api_cost_usd: float
    net_utility_usd: float
    wasted_spec_rate: float
    effective_utilization: float


def simulate_conditional_speculation_queue(
    n_requests: int,
    arrival_rate_rps: float,
    service_rate_rps: float,
    llm_ms: float,
    tool_ms: float,
    true_confidence_p: float,
    api_cost_usd: float,
    latency_value_usd_per_s: float,
    policy: str = "gated",
    concurrency_cap: int = 4,
    emit_offset_ms: float = 0.0,
    seed: int = 42,
) -> SpeculativeBatchMetrics:
    """Discrete-event multi-request queueing simulator for conditional-branch speculative prefetch.

    Each request has:
      1. LLM router think step of duration `llm_ms`.
      2. True branch is primary with prob `true_confidence_p`, else alternative.
      3. Tool execution takes `tool_ms` and consumes 1 server slot from a pool of
         `concurrency_cap` slots with aggregate rate limit `service_rate_rps`.
      4. Final synthesis LLM step takes `0.5 * llm_ms`.

    Policies:
      - 'no_spec': Wait for LLM router to finish, then execute true tool.
      - 'blind_spec': Always launch speculative primary tool at `arrival + emit_offset_ms`.
      - 'gated_spec': Launch speculative primary tool ONLY if `true_confidence_p >= p*`
        AND effective utilization `rho * (2 - p) < 0.90` (headroom guard).
    """
    rng = np.random.default_rng(seed)
    rho = arrival_rate_rps / service_rate_rps
    overlap_ms = max(0.0, min(llm_ms - emit_offset_ms, tool_ms))

    # Compute exact p* assuming base contention penalty when cap is tight
    d_contend_est = max(0.0, tool_ms - (llm_ms - emit_offset_ms)) if concurrency_cap == 1 else 0.0
    p_star = speculative_breakeven_confidence(
        overlap_saved_ms=overlap_ms,
        api_cost_usd=api_cost_usd,
        latency_value_usd_per_s=latency_value_usd_per_s,
        contention_delay_ms=d_contend_est,
    )
    p_stab = speculative_queue_stability_threshold(rho)

    should_spec = False
    if policy == "blind_spec":
        should_spec = True
    elif policy == "gated_spec":
        should_spec = (true_confidence_p >= p_star) and (true_confidence_p > p_stab + 0.05) and (rho * (2.0 - true_confidence_p) < 0.92)
    elif policy != "no_spec":
        raise ValueError(f"Unknown speculation policy: {policy}")

    # Generate Poisson arrivals
    inter_arrivals_ms = rng.exponential(scale=1000.0 / arrival_rate_rps, size=n_requests)
    arrivals_ms = np.cumsum(inter_arrivals_ms)
    is_primary = rng.random(n_requests) < true_confidence_p

    # Multi-server FCFS tool queue with `concurrency_cap` servers + token-bucket rate limit `service_rate_rps`
    # Min spacing between tool starts to enforce service_rate_rps
    min_gap_ms = 1000.0 / service_rate_rps
    slot_free_ms = [0.0] * max(1, concurrency_cap)
    next_rate_token_ms = 0.0

    def schedule_tool_call(ready_t: float) -> float:
        """Schedules a tool call on the earliest available slot respecting rate limit; returns finish time."""
        nonlocal next_rate_token_ms
        # Find earliest free slot
        best_idx = min(range(len(slot_free_ms)), key=lambda i: slot_free_ms[i])
        start_t = max(ready_t, slot_free_ms[best_idx], next_rate_token_ms)
        finish_t = start_t + tool_ms
        slot_free_ms[best_idx] = finish_t
        next_rate_token_ms = start_t + min_gap_ms
        return finish_t

    # Build chronological event list of tool submissions so queue ordering is causal
    # For each request i:
    #   llm_done = arrivals_ms[i] + llm_ms
    #   if should_spec: spec_submit = arrivals_ms[i] + emit_offset_ms
    #   if miss (or no_spec): real_submit = llm_done
    # Process all tool submissions in chronological order of submission time!
    submissions: List[Tuple[float, int, bool]] = []  # (submit_t, req_idx, is_spec)
    for i in range(n_requests):
        llm_done = float(arrivals_ms[i] + llm_ms)
        if should_spec:
            submissions.append((float(arrivals_ms[i] + emit_offset_ms), i, True))
            if not is_primary[i]:
                submissions.append((llm_done, i, False))
        else:
            submissions.append((llm_done, i, False))

    submissions.sort(key=lambda x: (x[0], x[1], not x[2]))

    req_tool_done = np.zeros(n_requests, dtype=float)
    wasted_specs = 0
    total_tool_calls = 0

    for submit_t, req_idx, is_spec in submissions:
        finish_t = schedule_tool_call(submit_t)
        total_tool_calls += 1
        if is_spec:
            if is_primary[req_idx]:
                req_tool_done[req_idx] = finish_t
            else:
                wasted_specs += 1
        else:
            req_tool_done[req_idx] = finish_t

    latencies = np.zeros(n_requests, dtype=float)
    costs = np.zeros(n_requests, dtype=float)
    for i in range(n_requests):
        llm_done = arrivals_ms[i] + llm_ms
        # Synthesis starts only after both LLM router and the true tool finish
        synth_start = max(llm_done, req_tool_done[i])
        end_t = synth_start + 0.5 * llm_ms
        latencies[i] = end_t - arrivals_ms[i]
        # Base cost = 1 tool call (+ 1 wasted if speculative miss)
        extra = 1 if (should_spec and not is_primary[i]) else 0
        costs[i] = (1 + extra) * api_cost_usd

    mean_lat = float(np.mean(latencies))
    p95_lat = float(np.percentile(latencies, 95))
    p99_lat = float(np.percentile(latencies, 99))
    mean_cost = float(np.mean(costs))
    # Utility relative to zero-latency, zero-cost ideal (higher is better)
    net_utility = -latency_value_usd_per_s * (mean_lat / 1000.0) - mean_cost
    eff_util = rho * (total_tool_calls / n_requests)

    return SpeculativeBatchMetrics(
        policy=policy,
        mean_latency_ms=mean_lat,
        p95_latency_ms=p95_lat,
        p99_latency_ms=p99_lat,
        mean_api_cost_usd=mean_cost,
        net_utility_usd=net_utility,
        wasted_spec_rate=wasted_specs / n_requests,
        effective_utilization=eff_util,
    )
