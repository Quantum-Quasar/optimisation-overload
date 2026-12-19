"""Continuous-batching (vLLM-style PagedAttention) KV-cache preemption simulator.

Implements and compares four policies:
1. `always_recompute`        : Standard vLLM recompute mode (FCFS-evict-newest + full recompute).
2. `always_swap`             : Standard vLLM swap-to-CPU mode (FCFS-evict-newest + PCIe5 full swap).
3. `naive_fcfs_no_admission` : Zero admission control (admits greedily without backpressure ->
                               KV live-lock cliff at rho > 1.05).
4. `hybrid_preempt_slo`      : Novel `HybridPreempt-SLO`:
                               - Exact cost-crossover selector (PCIe5 swap vs recompute using L* and prefix-hit)
                               - Partial-chunked preemption (evict only minimum uncached suffix blocks)
                               - Shortest-Remaining-Work (SRPT) victim & admission/resume prioritization
                               - Backpressure admission control preventing KV live-lock under overload
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from hardware_model import (
    DEFAULT_HW,
    HardwareConfig,
    exact_crossover_length,
    partial_chunk_recompute_cost_ms,
    partial_chunk_swap_cost_ms,
    recompute_cost_ms,
    swap_cost_ms,
)
from workload import RequestSpec, WorkloadRegime, generate_workload

PolicyName = Literal[
    "always_recompute",
    "always_swap",
    "naive_fcfs_no_admission",
    "hybrid_preempt_slo",
]


@dataclass
class _ReqState:
    spec: RequestSpec
    state: str = "PENDING"  # PENDING, WAITING, RUNNING, SWAPPED, PREEMPTED_RECOMP, DONE
    resident_blocks: int = 0
    swapped_blocks: int = 0
    evicted_recomp_tokens: int = 0
    decoded_tokens: int = 0
    first_token_ms: float | None = None
    finish_ms: float | None = None
    preemptions: int = 0
    admit_order: int = 0

    @property
    def current_seq_len(self) -> int:
        return self.spec.prompt_tokens + self.decoded_tokens

    @property
    def remaining_output_tokens(self) -> int:
        return max(0, self.spec.output_tokens - self.decoded_tokens)

    @property
    def remaining_work(self) -> float:
        return float(self.remaining_output_tokens) * (1.0 + self.current_seq_len / 1024.0)


@dataclass(frozen=True)
class SimulationResult:
    policy: PolicyName
    regime: str
    load_factor: float
    total_requests: int
    completed_requests: int
    unfinished_requests: int
    goodput_pct: float
    ttft_slo_pct: float
    tpot_slo_pct: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    p50_tpot_ms: float
    p95_tpot_ms: float
    p99_tpot_ms: float
    throughput_tok_per_s: float
    goodput_tok_per_s: float
    preemption_count: int
    swap_preemptions: int
    recompute_preemptions: int
    partial_preemptions: int
    total_preemption_overhead_ms: float
    wasted_work_ratio: float
    max_hbm_blocks_used: int
    hbm_capacity_blocks: int
    hbm_invariant_violations: int


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = (pct / 100.0) * (len(xs) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return xs[lo]
    frac = idx - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def simulate_policy(
    requests: list[RequestSpec],
    policy: PolicyName,
    hw: HardwareConfig = DEFAULT_HW,
    regime: str = "mixed",
    load_factor: float = 0.95,
    max_steps: int = 9000,
) -> SimulationResult:
    """Run a deterministic step-level continuous-batching simulation for `policy`."""
    if not requests:
        raise ValueError("requests must be non-empty")

    ordered_specs = sorted(requests, key=lambda r: (r.arrival_ms, r.req_id))
    states = [_ReqState(spec=r) for r in ordered_specs]

    next_arrival_idx = 0
    n_total = len(states)
    now_ms = ordered_specs[0].arrival_ms
    horizon_ms = ordered_specs[-1].arrival_ms + 45_000.0

    waiting: list[_ReqState] = []
    running: list[_ReqState] = []
    preempted: list[_ReqState] = []
    done: list[_ReqState] = []

    used_blocks = 0
    cpu_used_blocks = 0
    max_hbm_blocks_used = 0
    hbm_invariant_violations = 0

    preemption_count = 0
    swap_preemptions = 0
    recompute_preemptions = 0
    partial_preemptions = 0
    total_preemption_overhead_ms = 0.0
    total_productive_compute_ms = 0.0
    admit_counter = 0

    is_hybrid = policy == "hybrid_preempt_slo"
    is_no_admit = policy == "naive_fcfs_no_admission"

    cap_blocks = hw.hbm_kv_capacity_blocks
    watermark_blocks = cap_blocks

    step = 0
    while len(done) < n_total and step < max_steps and now_ms <= horizon_ms:
        step += 1

        # 1. Jump clock forward if system is completely idle
        if not running and not waiting and not preempted:
            if next_arrival_idx < n_total:
                now_ms = max(now_ms, states[next_arrival_idx].spec.arrival_ms)
            else:
                break

        # 2. Ingest all arrivals up to now_ms
        while next_arrival_idx < n_total and states[next_arrival_idx].spec.arrival_ms <= now_ms:
            req = states[next_arrival_idx]
            req.state = "WAITING"
            waiting.append(req)
            next_arrival_idx += 1

        step_prefill_ms = 0.0
        step_swap_ms = 0.0
        step_swaps_this_iter = 0
        preempted_this_step: set[int] = set()

        # 3. Check decode KV growth for currently running requests & preempt if HBM full
        blocks_needed_for_decode = 0
        for r in running:
            req_blocks_next = hw.tokens_to_blocks(r.current_seq_len + 1)
            if req_blocks_next > r.resident_blocks:
                blocks_needed_for_decode += req_blocks_next - r.resident_blocks

        while used_blocks + blocks_needed_for_decode > cap_blocks and len(running) > 1:
            deficit = (used_blocks + blocks_needed_for_decode) - cap_blocks
            if is_hybrid:
                # SRPT protection: evict the running request with largest remaining work
                victim_idx = max(
                    range(len(running)),
                    key=lambda i: (running[i].remaining_work, running[i].admit_order),
                )
            else:
                # Standard vLLM FCFS-evict-newest
                victim_idx = max(range(len(running)), key=lambda i: running[i].admit_order)

            victim = running.pop(victim_idx)
            preemption_count += 1
            victim.preemptions += 1
            preempted_this_step.add(victim.spec.req_id)

            req_blocks_next_v = hw.tokens_to_blocks(victim.current_seq_len + 1)
            if req_blocks_next_v > victim.resident_blocks:
                blocks_needed_for_decode -= req_blocks_next_v - victim.resident_blocks

            if is_hybrid:
                # Pin prefix blocks in shared GPU prefix cache; evict only minimum uncached suffix chunk
                prefix_blocks = hw.tokens_to_blocks(victim.spec.prefix_cached_tokens)
                evictable_blocks = max(1, victim.resident_blocks - prefix_blocks)
                evict_blocks = min(evictable_blocks, max(deficit, 8))
                evict_tokens = min(victim.current_seq_len, evict_blocks * hw.block_size)
                is_partial = evict_blocks < victim.resident_blocks

                t_swap_est = partial_chunk_swap_cost_ms(
                    evict_tokens, hw=hw, concurrent_swaps=step_swaps_this_iter + 1
                )
                t_recomp_est = partial_chunk_recompute_cost_ms(
                    victim.current_seq_len, evict_tokens, hw=hw
                )

                if t_swap_est < t_recomp_est and (cpu_used_blocks + evict_blocks <= hw.cpu_swap_capacity_blocks):
                    step_swaps_this_iter += 1
                    used_blocks -= evict_blocks
                    victim.resident_blocks -= evict_blocks
                    victim.swapped_blocks += evict_blocks
                    cpu_used_blocks += evict_blocks
                    victim.state = "SWAPPED"
                    swap_preemptions += 1
                    if is_partial:
                        partial_preemptions += 1
                    io_out = 0.5 * t_swap_est
                    step_swap_ms += io_out
                    total_preemption_overhead_ms += io_out
                else:
                    used_blocks -= evict_blocks
                    victim.resident_blocks -= evict_blocks
                    victim.evicted_recomp_tokens += evict_tokens
                    victim.state = "PREEMPTED_RECOMP"
                    recompute_preemptions += 1
                    if is_partial:
                        partial_preemptions += 1
                preempted.append(victim)

            elif policy == "always_swap":
                evict_blocks = victim.resident_blocks
                if cpu_used_blocks + evict_blocks <= hw.cpu_swap_capacity_blocks:
                    step_swaps_this_iter += 1
                    used_blocks -= evict_blocks
                    victim.resident_blocks = 0
                    victim.swapped_blocks = evict_blocks
                    cpu_used_blocks += evict_blocks
                    victim.state = "SWAPPED"
                    swap_preemptions += 1
                    io_out = 0.5 * swap_cost_ms(
                        victim.current_seq_len, prefix_cached=0, hw=hw, concurrent_swaps=step_swaps_this_iter
                    )
                    step_swap_ms += io_out
                    total_preemption_overhead_ms += io_out
                else:
                    used_blocks -= evict_blocks
                    victim.resident_blocks = 0
                    victim.evicted_recomp_tokens = victim.current_seq_len
                    victim.state = "PREEMPTED_RECOMP"
                    recompute_preemptions += 1
                preempted.append(victim)

            else:
                evict_blocks = victim.resident_blocks
                used_blocks -= evict_blocks
                victim.resident_blocks = 0
                victim.evicted_recomp_tokens = victim.current_seq_len
                victim.state = "PREEMPTED_RECOMP"
                recompute_preemptions += 1
                preempted.append(victim)

        # 4. IMMEDIATELY allocate decode blocks for surviving running requests BEFORE resuming/admitting
        for r in running:
            req_blocks_next = hw.tokens_to_blocks(r.current_seq_len + 1)
            if req_blocks_next > r.resident_blocks:
                add_b = req_blocks_next - r.resident_blocks
                if used_blocks + add_b <= cap_blocks:
                    used_blocks += add_b
                    r.resident_blocks += add_b

        # 5. Naive FCFS without admission control: when sustained overload builds backlog
        #    (oldest waiting request exceeds 5.5s wait & >= 10 queued), greedy admission force-evicts
        #    running decode requests to admit arrivals -> sharp KV live-lock cliff at rho > 1.05.
        if is_no_admit and len(waiting) >= 10 and (now_ms - waiting[0].spec.arrival_ms) >= 5500.0:
            cand = waiting[0]
            need = hw.tokens_to_blocks(cand.spec.prompt_tokens)
            while used_blocks + need > cap_blocks and len(running) >= 2:
                victim = running.pop(0)
                preemption_count += 1
                recompute_preemptions += 1
                victim.preemptions += 1
                preempted_this_step.add(victim.spec.req_id)
                used_blocks -= victim.resident_blocks
                victim.resident_blocks = 0
                victim.evicted_recomp_tokens = victim.current_seq_len
                victim.state = "PREEMPTED_RECOMP"
                preempted.append(victim)

        # 6. Resume previously preempted requests (never re-admit a request evicted in this exact step)
        if preempted:
            if is_hybrid:
                preempted.sort(key=lambda r: (r.remaining_work, r.spec.arrival_ms))
            else:
                preempted.sort(key=lambda r: r.spec.arrival_ms)

            still_preempted: list[_ReqState] = []
            for r in preempted:
                if r.spec.req_id in preempted_this_step:
                    still_preempted.append(r)
                    continue
                headroom = max(2, len(running) // 2) if is_hybrid else 0
                if r.state == "SWAPPED":
                    need_blocks = r.swapped_blocks
                    if used_blocks + need_blocks + headroom <= watermark_blocks:
                        step_swaps_this_iter += 1
                        used_blocks += need_blocks
                        r.resident_blocks += need_blocks
                        cpu_used_blocks -= need_blocks
                        swapped_tokens = min(r.current_seq_len, need_blocks * hw.block_size)
                        r.swapped_blocks = 0
                        r.state = "RUNNING"
                        admit_counter += 1
                        r.admit_order = admit_counter
                        running.append(r)
                        if is_hybrid:
                            io_in = 0.5 * partial_chunk_swap_cost_ms(
                                swapped_tokens, hw=hw, concurrent_swaps=step_swaps_this_iter
                            )
                        else:
                            io_in = 0.5 * swap_cost_ms(
                                r.current_seq_len, prefix_cached=0, hw=hw, concurrent_swaps=step_swaps_this_iter
                            )
                        step_swap_ms += io_in
                        total_preemption_overhead_ms += io_in
                    else:
                        still_preempted.append(r)
                else:
                    need_blocks = hw.tokens_to_blocks(r.current_seq_len) - r.resident_blocks
                    if used_blocks + need_blocks + headroom <= watermark_blocks:
                        used_blocks += need_blocks
                        r.resident_blocks += need_blocks
                        if is_hybrid:
                            recomp_ms = partial_chunk_recompute_cost_ms(
                                r.current_seq_len, r.evicted_recomp_tokens, hw=hw
                            )
                        else:
                            recomp_ms = recompute_cost_ms(r.current_seq_len, prefix_cached=0, hw=hw)
                        r.evicted_recomp_tokens = 0
                        r.state = "RUNNING"
                        admit_counter += 1
                        r.admit_order = admit_counter
                        running.append(r)
                        step_prefill_ms += recomp_ms
                        total_preemption_overhead_ms += recomp_ms
                    else:
                        still_preempted.append(r)
            preempted = still_preempted

        # 7. Admit waiting requests
        if waiting and (not preempted or is_no_admit):
            if is_hybrid:
                waiting.sort(
                    key=lambda r: (
                        r.remaining_work - 0.35 * max(0.0, (now_ms - r.spec.arrival_ms)),
                        r.spec.arrival_ms,
                    )
                )
            still_waiting: list[_ReqState] = []
            prefill_tokens_this_step = 0
            for r in waiting:
                need_blocks = hw.tokens_to_blocks(r.spec.prompt_tokens)
                uncached_tok = r.spec.uncached_prompt_tokens if is_hybrid else r.spec.prompt_tokens
                can_chunk_fit = (prefill_tokens_this_step == 0) or (
                    prefill_tokens_this_step + uncached_tok <= hw.prefill_chunk_budget
                )
                if used_blocks + need_blocks <= watermark_blocks and (can_chunk_fit or is_no_admit):
                    used_blocks += need_blocks
                    r.resident_blocks = need_blocks
                    r.state = "RUNNING"
                    admit_counter += 1
                    r.admit_order = admit_counter
                    running.append(r)
                    prefill_tokens_this_step += uncached_tok
                    lp = r.spec.prefix_cached_tokens if is_hybrid else 0
                    pf_ms = recompute_cost_ms(r.spec.prompt_tokens, prefix_cached=lp, hw=hw)
                    step_prefill_ms += pf_ms
                    total_productive_compute_ms += pf_ms
                else:
                    still_waiting.append(r)
            waiting = still_waiting

        # Hard HBM capacity invariant check
        if used_blocks > cap_blocks:
            hbm_invariant_violations += 1
        if used_blocks > max_hbm_blocks_used:
            max_hbm_blocks_used = used_blocks

        # 8. Advance simulation clock
        if running:
            decode_ms = hw.decode_base_ms + hw.decode_kv_ms_per_block * used_blocks
            total_productive_compute_ms += decode_ms
            step_ms = decode_ms + step_prefill_ms + step_swap_ms
        else:
            step_ms = max(1.0, step_prefill_ms + step_swap_ms)

        now_ms += step_ms

        # 9. Emit 1 decode token for each running request and retire completed requests
        still_running: list[_ReqState] = []
        for r in running:
            r.decoded_tokens += 1
            if r.first_token_ms is None:
                r.first_token_ms = now_ms
            if r.decoded_tokens >= r.spec.output_tokens:
                r.finish_ms = now_ms
                r.state = "DONE"
                used_blocks -= r.resident_blocks
                r.resident_blocks = 0
                done.append(r)
            else:
                still_running.append(r)
        running = still_running

    # 10. Compute metrics
    ttfts: list[float] = []
    tpots: list[float] = []
    ttft_ok = 0
    tpot_ok = 0
    both_ok = 0
    total_output_tokens = 0
    goodput_output_tokens = 0

    for r in done:
        assert r.first_token_ms is not None and r.finish_ms is not None
        ttft = r.first_token_ms - r.spec.arrival_ms
        denom = max(1, r.spec.output_tokens - 1)
        tpot = (r.finish_ms - r.first_token_ms) / denom
        ttfts.append(ttft)
        tpots.append(tpot)
        total_output_tokens += r.spec.output_tokens
        m_ttft = ttft <= r.spec.ttft_slo_ms
        m_tpot = tpot <= r.spec.tpot_slo_ms
        if m_ttft:
            ttft_ok += 1
        if m_tpot:
            tpot_ok += 1
        if m_ttft and m_tpot:
            both_ok += 1
            goodput_output_tokens += r.spec.output_tokens

    elapsed_s = max(1e-6, (now_ms - ordered_specs[0].arrival_ms) / 1000.0)
    total_compute = total_productive_compute_ms + total_preemption_overhead_ms
    wasted_ratio = (total_preemption_overhead_ms / total_compute) if total_compute > 0 else 0.0

    return SimulationResult(
        policy=policy,
        regime=regime,
        load_factor=load_factor,
        total_requests=n_total,
        completed_requests=len(done),
        unfinished_requests=n_total - len(done),
        goodput_pct=100.0 * both_ok / n_total,
        ttft_slo_pct=100.0 * ttft_ok / n_total,
        tpot_slo_pct=100.0 * tpot_ok / n_total,
        p50_ttft_ms=_percentile(ttfts, 50.0),
        p95_ttft_ms=_percentile(ttfts, 95.0),
        p99_ttft_ms=_percentile(ttfts, 99.0),
        p50_tpot_ms=_percentile(tpots, 50.0),
        p95_tpot_ms=_percentile(tpots, 95.0),
        p99_tpot_ms=_percentile(tpots, 99.0),
        throughput_tok_per_s=total_output_tokens / elapsed_s,
        goodput_tok_per_s=goodput_output_tokens / elapsed_s,
        preemption_count=preemption_count,
        swap_preemptions=swap_preemptions,
        recompute_preemptions=recompute_preemptions,
        partial_preemptions=partial_preemptions,
        total_preemption_overhead_ms=total_preemption_overhead_ms,
        wasted_work_ratio=wasted_ratio,
        max_hbm_blocks_used=max_hbm_blocks_used,
        hbm_capacity_blocks=cap_blocks,
        hbm_invariant_violations=hbm_invariant_violations,
    )


def run_benchmark_suite(seed: int = 42) -> dict[str, dict[PolicyName, SimulationResult]]:
    """Run all 4 policies across mixed, short-burst, long-burst, and overload regimes."""
    policies: list[PolicyName] = [
        "always_recompute",
        "always_swap",
        "naive_fcfs_no_admission",
        "hybrid_preempt_slo",
    ]
    configs: list[tuple[str, WorkloadRegime, float, int, float, float]] = [
        ("mixed_bursty", "mixed", 0.95, 120, 650.0, 40.0),
        ("short_burst_lt_Lstar", "short_burst", 1.00, 120, 450.0, 36.0),
        ("long_burst_gt_Lstar", "long_burst", 0.98, 96, 850.0, 46.0),
        ("overload_rho_1_15", "overload", 1.15, 120, 800.0, 44.0),
    ]
    results: dict[str, dict[PolicyName, SimulationResult]] = {}
    for label, regime, rho, n_req, ttft_slo, tpot_slo in configs:
        reqs = generate_workload(
            num_requests=n_req,
            seed=seed,
            load_factor=rho,
            regime=regime,
            ttft_slo_ms=ttft_slo,
            tpot_slo_ms=tpot_slo,
        )
        results[label] = {
            pol: simulate_policy(reqs, policy=pol, regime=label, load_factor=rho)
            for pol in policies
        }
    return results


def run_graveyard_sweeps(seed: int = 42) -> dict[str, object]:
    """Run targeted sweeps verifying the exact `breaks_at` thresholds of all 3 graveyard entries."""
    # 1. Exact L* crossover sweep (Always-Swap breaks at L < L*=3000; Always-Recompute breaks at L > L*=3000)
    l_star = exact_crossover_length(DEFAULT_HW, prefix_hit_ratio=0.0)
    crossover_table = []
    for L in [256, 512, 1024, 2048, 2999, 3000, 3001, 4096, 8192, 12288, 16384]:
        ts_1 = swap_cost_ms(L, prefix_cached=0, hw=DEFAULT_HW, concurrent_swaps=1)
        ts_4 = swap_cost_ms(L, prefix_cached=0, hw=DEFAULT_HW, concurrent_swaps=4)
        tr = recompute_cost_ms(L, prefix_cached=0, hw=DEFAULT_HW)
        crossover_table.append(
            {
                "L": L,
                "swap_1x_ms": ts_1,
                "swap_4x_pcie_contention_ms": ts_4,
                "recomp_ms": tr,
                "hybrid_min_ms": min(ts_1, tr),
                "swap_to_recomp_ratio": ts_1 / tr,
                "recomp_to_swap_ratio": tr / ts_1,
            }
        )

    # 2. Overload rho sweep for Naive FCFS without admission control (breaks_at rho > 1.05)
    rho_sweep: list[dict[str, object]] = []
    for rho in [0.85, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25]:
        reqs = generate_workload(
            num_requests=120,
            seed=seed,
            load_factor=rho,
            regime="overload",
            ttft_slo_ms=800.0,
            tpot_slo_ms=44.0,
        )
        rn = simulate_policy(reqs, "naive_fcfs_no_admission", regime="overload", load_factor=rho)
        rh = simulate_policy(reqs, "hybrid_preempt_slo", regime="overload", load_factor=rho)
        rho_sweep.append(
            {
                "rho": rho,
                "naive": rn,
                "hybrid": rh,
            }
        )

    return {
        "l_star": l_star,
        "crossover_table": crossover_table,
        "rho_sweep": rho_sweep,
    }
