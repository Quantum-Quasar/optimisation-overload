"""
SLO-Aware DVFS Controller & Continuous-Batching LLM Queueing Simulator.

Compares four primary serving policies (plus a fixed-frequency sweep for dead-end analysis):
  (a) max_clock:         Constant f_max baseline (1980 MHz H100 / 1965 MHz B200)
  (b) static_power_cap:  Hardware static power cap (`nvidia-smi -pl P_cap`)
  (c) phase_aware_dvfs:  Decoupled SM clock by phase (high SM clock in prefill,
                         roofline-tracking SM clock in decode; HBM clock held at max)
  (d) slo_aware_dvfs:    Batch- & queue-adaptive SLO-aware DVFS targeting strict
                         p99 TTFT and p99 TPOT bounds with switching-cost amortization

Models bursty arrivals (2-state Markov-Modulated Poisson Process), chunked prefill,
continuous batching, DVFS PLL switching latency (tau_switch_ms), and idle GPU power.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np

from .gpu_power_model import (
    GPUSpec,
    LLMModelSpec,
    StepMetrics,
    evaluate_llm_step,
    find_energy_optimal_frequency,
)

PolicyName = Literal[
    "max_clock",
    "static_power_cap",
    "phase_aware_dvfs",
    "slo_aware_dvfs",
    "fixed_freq",
]


@dataclass
class Request:
    """Single LLM inference request."""

    req_id: int
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    # Runtime state
    prefill_done: int = 0
    decode_done: int = 0
    first_token_ms: Optional[float] = None
    completion_ms: Optional[float] = None
    last_token_ms: Optional[float] = None
    tpot_samples_ms: List[float] = field(default_factory=list)

    @property
    def ttft_ms(self) -> float:
        assert self.first_token_ms is not None
        return self.first_token_ms - self.arrival_ms


@dataclass(frozen=True)
class WorkloadConfig:
    """Deterministic bursty LLM serving workload specification."""

    n_requests: int = 180
    base_arrival_rps: float = 2.0       # Normal-state arrival rate (req/s)
    burst_arrival_rps: float = 6.5      # Burst-state arrival rate (req/s)
    burst_prob: float = 0.25            # Fraction of requests in burst clusters
    prompt_mean_tokens: int = 640
    prompt_max_tokens: int = 2048
    output_mean_tokens: int = 64
    output_max_tokens: int = 192
    prefill_chunk_tokens: int = 256
    max_batch_size: int = 32
    slo_ttft_ms: float = 420.0
    slo_tpot_ms: float = 65.0
    seed: int = 42


@dataclass(frozen=True)
class ControllerConfig:
    """Configuration for a DVFS or power-capping policy."""

    policy: PolicyName
    label: str = ""
    power_cap_w: Optional[float] = None       # Used by static_power_cap
    fixed_freq_mhz: Optional[float] = None    # Used by fixed_freq
    decode_freq_margin: float = 1.05          # Safety multiplier above f_ridge in phase_aware/slo_aware
    prefill_freq_mhz: Optional[float] = None  # Defaults to gpu.f_max_mhz
    switch_latency_ms: float = 0.75           # Driver/PLL DVFS transition latency (ms)
    min_dwell_steps: int = 2                  # Hysteresis dwell steps to prevent frequency thrashing
    ttft_slack_boost_frac: float = 0.45       # Boost SM clock when remaining TTFT slack < frac * slo_ttft


@dataclass(frozen=True)
class SimulationSummary:
    """End-to-end energy, latency, throughput, and SLO metrics for a simulation run."""

    policy: str
    label: str
    gpu_name: str
    model_name: str
    n_requests: int
    total_prompt_tokens: int
    total_output_tokens: int
    makespan_s: float
    total_energy_j: float
    active_energy_j: float
    idle_energy_j: float
    switch_energy_j: float
    avg_power_w: float
    joules_per_output_token: float
    joules_per_total_token: float
    throughput_out_tok_s: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    p50_tpot_ms: float
    p95_tpot_ms: float
    p99_tpot_ms: float
    ttft_slo_attainment_pct: float
    tpot_slo_attainment_pct: float
    joint_slo_attainment_pct: float
    n_freq_switches: int
    avg_prefill_freq_mhz: float
    avg_decode_freq_mhz: float


def generate_workload(cfg: WorkloadConfig) -> List[Request]:
    """Generate a deterministic bursty LLM request trace."""
    rng = np.random.default_rng(cfg.seed)
    requests: List[Request] = []
    t_ms = 0.0
    in_burst = False

    for i in range(cfg.n_requests):
        # 2-state Markov chain for realistic bursty traffic
        if in_burst:
            if rng.random() < 0.25:
                in_burst = False
        else:
            if rng.random() < cfg.burst_prob * 0.25 / max(1e-6, 1.0 - cfg.burst_prob):
                in_burst = True

        rate_rps = cfg.burst_arrival_rps if in_burst else cfg.base_arrival_rps
        inter_arrival_ms = float(rng.exponential(1000.0 / rate_rps))
        t_ms += inter_arrival_ms

        p_raw = int(round(rng.lognormal(mean=math.log(cfg.prompt_mean_tokens) - 0.18, sigma=0.60)))
        prompt_tok = max(64, min(cfg.prompt_max_tokens, p_raw))

        o_raw = int(round(rng.gamma(shape=2.5, scale=cfg.output_mean_tokens / 2.5)))
        output_tok = max(16, min(cfg.output_max_tokens, o_raw))

        requests.append(
            Request(
                req_id=i,
                arrival_ms=t_ms,
                prompt_tokens=prompt_tok,
                output_tokens=output_tok,
            )
        )
    return requests


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def run_simulation(
    gpu: GPUSpec,
    model: LLMModelSpec,
    workload_cfg: WorkloadConfig,
    ctrl_cfg: ControllerConfig,
) -> SimulationSummary:
    """
    Run deterministic step-level continuous-batching LLM serving simulation.
    """
    requests = generate_workload(workload_cfg)
    n_total = len(requests)
    next_arrival_idx = 0

    waiting: List[Request] = []
    decoding: List[Request] = []
    completed: List[Request] = []

    now_ms = 0.0
    cur_freq_mhz = gpu.f_max_mhz
    steps_since_switch = 100
    n_freq_switches = 0

    active_energy_j = 0.0
    idle_energy_j = 0.0
    switch_energy_j = 0.0
    prefill_freqs: List[float] = []
    decode_freqs: List[float] = []

    p_idle_w = gpu.total_power(gpu.f_min_mhz, u_sm=0.0, u_mem=0.0)

    def admit_arrivals(t_ms: float) -> None:
        nonlocal next_arrival_idx
        while next_arrival_idx < n_total and requests[next_arrival_idx].arrival_ms <= t_ms + 1e-9:
            waiting.append(requests[next_arrival_idx])
            next_arrival_idx += 1

    def choose_frequency(
        phase: Literal["prefill", "decode"],
        batch_size: int,
        tokens_per_seq: int,
        avg_kv_len: int,
        now_t_ms: float,
    ) -> Tuple[float, Optional[float]]:
        """Return (requested_freq_mhz, optional_power_cap_w)."""
        if ctrl_cfg.policy == "max_clock":
            return gpu.f_max_mhz, None

        if ctrl_cfg.policy == "static_power_cap":
            assert ctrl_cfg.power_cap_w is not None
            return gpu.f_max_mhz, ctrl_cfg.power_cap_w

        if ctrl_cfg.policy == "fixed_freq":
            assert ctrl_cfg.fixed_freq_mhz is not None
            return ctrl_cfg.fixed_freq_mhz, None

        probe = evaluate_llm_step(
            gpu, model, gpu.f_max_mhz, batch_size=batch_size, tokens_per_seq=tokens_per_seq,
            avg_kv_len=avg_kv_len, phase=phase
        )

        if ctrl_cfg.policy == "phase_aware_dvfs":
            if phase == "prefill":
                target_f = ctrl_cfg.prefill_freq_mhz if ctrl_cfg.prefill_freq_mhz is not None else gpu.f_max_mhz
            else:
                target_f = min(gpu.f_max_mhz, max(gpu.f_min_mhz, probe.ridge_freq_mhz * ctrl_cfg.decode_freq_margin))
            if abs(target_f - cur_freq_mhz) < 45.0 or (steps_since_switch < ctrl_cfg.min_dwell_steps and phase == "decode"):
                return cur_freq_mhz, None
            return target_f, None

        if ctrl_cfg.policy == "slo_aware_dvfs":
            min_ttft_slack_ms = float("inf")
            if waiting:
                oldest_wait_ms = now_t_ms - waiting[0].arrival_ms
                min_ttft_slack_ms = workload_cfg.slo_ttft_ms - oldest_wait_ms

            if phase == "prefill":
                pending_prefill_toks = sum(r.prompt_tokens - r.prefill_done for r in waiting)
                urgent_ttft = (
                    min_ttft_slack_ms < workload_cfg.slo_ttft_ms * ctrl_cfg.ttft_slack_boost_frac
                    or len(waiting) >= 3
                    or pending_prefill_toks > 2 * workload_cfg.prefill_chunk_tokens
                )
                # Also compute TPOT-safe prefill budget for currently decoding sequences!
                tpot_prefill_cap_ms = float("inf")
                if decoding:
                    b_dec = len(decoding)
                    avg_kv_dec = int(round(sum(r.prompt_tokens + r.decode_done for r in decoding) / b_dec))
                    next_dec_probe = evaluate_llm_step(
                        gpu, model, gpu.f_max_mhz, batch_size=b_dec, tokens_per_seq=1, avg_kv_len=avg_kv_dec, phase="decode"
                    )
                    max_elapsed = max(now_t_ms - (r.last_token_ms or now_t_ms) for r in decoding)
                    # Leave safety headroom for next decode step + possible switch latency
                    tpot_prefill_cap_ms = max(
                        1.0,
                        workload_cfg.slo_tpot_ms * 0.94 - max_elapsed - next_dec_probe.t_step_ms - 2.0 * ctrl_cfg.switch_latency_ms,
                    )

                if urgent_ttft or tpot_prefill_cap_ms <= probe.t_step_ms * 1.08:
                    target_f = gpu.f_max_mhz
                else:
                    budget_ms = min(max(15.0, min_ttft_slack_ms * 0.45), tpot_prefill_cap_ms)
                    opt = find_energy_optimal_frequency(
                        gpu, model, batch_size=batch_size, tokens_per_seq=tokens_per_seq,
                        avg_kv_len=avg_kv_len, phase="prefill", max_t_step_ms=budget_ms, grid_step_mhz=30.0
                    )
                    target_f = opt.f_mhz
            else:
                # Decode step: enforce BOTH roofline floor (never underclock into compute-bound cliff)
                # AND strict TPOT SLO budget
                max_elapsed = max(now_t_ms - (r.last_token_ms or now_t_ms) for r in decoding)
                rem_tpot_ms = max(1.0, workload_cfg.slo_tpot_ms * 0.94 - max_elapsed - ctrl_cfg.switch_latency_ms)
                opt = find_energy_optimal_frequency(
                    gpu, model, batch_size=batch_size, tokens_per_seq=1,
                    avg_kv_len=avg_kv_len, phase="decode", max_t_step_ms=rem_tpot_ms, grid_step_mhz=20.0
                )
                target_f = max(opt.f_mhz, min(gpu.f_max_mhz, probe.ridge_freq_mhz * ctrl_cfg.decode_freq_margin))
                if waiting and min_ttft_slack_ms < workload_cfg.slo_ttft_ms * 0.35:
                    target_f = gpu.f_max_mhz

            if abs(target_f - cur_freq_mhz) < 60.0:
                return cur_freq_mhz, None
            if steps_since_switch < ctrl_cfg.min_dwell_steps and target_f < cur_freq_mhz:
                return cur_freq_mhz, None
            return target_f, None

        raise ValueError(f"Unknown policy: {ctrl_cfg.policy}")

    while len(completed) < n_total:
        admit_arrivals(now_ms)

        if not waiting and not decoding:
            next_t = requests[next_arrival_idx].arrival_ms
            idle_ms = next_t - now_ms
            idle_energy_j += p_idle_w * (idle_ms * 1e-3)
            now_ms = next_t
            cur_freq_mhz = gpu.f_min_mhz
            admit_arrivals(now_ms)

        do_prefill = False
        if waiting and len(decoding) < workload_cfg.max_batch_size:
            if not decoding:
                do_prefill = True
            else:
                max_since_tok = max(now_ms - (r.last_token_ms or now_ms) for r in decoding)
                if max_since_tok < workload_cfg.slo_tpot_ms * 0.25:
                    do_prefill = True

        if do_prefill:
            req = waiting[0]
            rem = req.prompt_tokens - req.prefill_done
            chunk = min(rem, workload_cfg.prefill_chunk_tokens)
            avg_kv = req.prefill_done

            req_f, p_cap = choose_frequency("prefill", batch_size=1, tokens_per_seq=chunk, avg_kv_len=avg_kv, now_t_ms=now_ms)
            if p_cap is None and abs(req_f - cur_freq_mhz) >= 1.0 and ctrl_cfg.switch_latency_ms > 0.0:
                sw_ms = ctrl_cfg.switch_latency_ms
                sw_p = gpu.total_power(0.5 * (req_f + cur_freq_mhz), u_sm=0.05, u_mem=0.05)
                switch_energy_j += sw_p * (sw_ms * 1e-3)
                now_ms += sw_ms
                n_freq_switches += 1
                steps_since_switch = 0
                cur_freq_mhz = req_f
            else:
                steps_since_switch += 1

            step: StepMetrics = evaluate_llm_step(
                gpu, model, req_f, batch_size=1, tokens_per_seq=chunk, avg_kv_len=avg_kv,
                phase="prefill", power_cap_w=p_cap
            )
            now_ms += step.t_step_ms
            active_energy_j += step.energy_j
            prefill_freqs.append(step.f_mhz)

            req.prefill_done += chunk
            if req.prefill_done >= req.prompt_tokens:
                waiting.pop(0)
                req.first_token_ms = now_ms
                req.last_token_ms = now_ms
                req.decode_done = 1
                if req.decode_done >= req.output_tokens:
                    req.completion_ms = now_ms
                    completed.append(req)
                else:
                    decoding.append(req)
        else:
            b = len(decoding)
            avg_kv = int(round(sum(r.prompt_tokens + r.decode_done for r in decoding) / b))
            req_f, p_cap = choose_frequency("decode", batch_size=b, tokens_per_seq=1, avg_kv_len=avg_kv, now_t_ms=now_ms)

            if p_cap is None and abs(req_f - cur_freq_mhz) >= 1.0 and ctrl_cfg.switch_latency_ms > 0.0:
                sw_ms = ctrl_cfg.switch_latency_ms
                sw_p = gpu.total_power(0.5 * (req_f + cur_freq_mhz), u_sm=0.05, u_mem=0.05)
                switch_energy_j += sw_p * (sw_ms * 1e-3)
                now_ms += sw_ms
                n_freq_switches += 1
                steps_since_switch = 0
                cur_freq_mhz = req_f
            else:
                steps_since_switch += 1

            step = evaluate_llm_step(
                gpu, model, req_f, batch_size=b, tokens_per_seq=1, avg_kv_len=avg_kv,
                phase="decode", power_cap_w=p_cap
            )
            now_ms += step.t_step_ms
            active_energy_j += step.energy_j
            decode_freqs.append(step.f_mhz)

            still_decoding: List[Request] = []
            for r in decoding:
                assert r.last_token_ms is not None
                r.tpot_samples_ms.append(now_ms - r.last_token_ms)
                r.last_token_ms = now_ms
                r.decode_done += 1
                if r.decode_done >= r.output_tokens:
                    r.completion_ms = now_ms
                    completed.append(r)
                else:
                    still_decoding.append(r)
            decoding = still_decoding

    ttfts = [r.ttft_ms for r in completed]
    all_tpots = [t for r in completed for t in r.tpot_samples_ms]
    req_p99_tpots = [_percentile(r.tpot_samples_ms, 99.0) if r.tpot_samples_ms else 0.0 for r in completed]

    ttft_ok = sum(1 for x in ttfts if x <= workload_cfg.slo_ttft_ms)
    tpot_ok = sum(1 for x in req_p99_tpots if x <= workload_cfg.slo_tpot_ms)
    joint_ok = sum(
        1 for r, p99_t in zip(completed, req_p99_tpots)
        if r.ttft_ms <= workload_cfg.slo_ttft_ms and p99_t <= workload_cfg.slo_tpot_ms
    )

    total_prompt = sum(r.prompt_tokens for r in completed)
    total_output = sum(r.output_tokens for r in completed)
    total_energy = active_energy_j + idle_energy_j + switch_energy_j
    makespan_s = (now_ms - requests[0].arrival_ms) * 1e-3

    return SimulationSummary(
        policy=ctrl_cfg.policy,
        label=ctrl_cfg.label or ctrl_cfg.policy,
        gpu_name=gpu.name,
        model_name=model.name,
        n_requests=n_total,
        total_prompt_tokens=total_prompt,
        total_output_tokens=total_output,
        makespan_s=makespan_s,
        total_energy_j=total_energy,
        active_energy_j=active_energy_j,
        idle_energy_j=idle_energy_j,
        switch_energy_j=switch_energy_j,
        avg_power_w=total_energy / max(1e-9, makespan_s),
        joules_per_output_token=total_energy / total_output,
        joules_per_total_token=total_energy / (total_prompt + total_output),
        throughput_out_tok_s=total_output / max(1e-9, makespan_s),
        p50_ttft_ms=_percentile(ttfts, 50.0),
        p95_ttft_ms=_percentile(ttfts, 95.0),
        p99_ttft_ms=_percentile(ttfts, 99.0),
        p50_tpot_ms=_percentile(all_tpots, 50.0),
        p95_tpot_ms=_percentile(all_tpots, 95.0),
        p99_tpot_ms=_percentile(all_tpots, 99.0),
        ttft_slo_attainment_pct=100.0 * ttft_ok / n_total,
        tpot_slo_attainment_pct=100.0 * tpot_ok / n_total,
        joint_slo_attainment_pct=100.0 * joint_ok / n_total,
        n_freq_switches=n_freq_switches,
        avg_prefill_freq_mhz=float(np.mean(prefill_freqs)) if prefill_freqs else 0.0,
        avg_decode_freq_mhz=float(np.mean(decode_freqs)) if decode_freqs else 0.0,
    )


def compute_pareto_frontier(
    summaries: Sequence[SimulationSummary],
    latency_metric: Literal["p99_ttft_ms", "p99_tpot_ms"] = "p99_ttft_ms",
) -> List[SimulationSummary]:
    """
    Extract exact non-dominated 2D Pareto frontier minimizing
    (joules_per_output_token, latency_metric).
    """
    ordered = sorted(summaries, key=lambda s: (s.joules_per_output_token, getattr(s, latency_metric)))
    frontier: List[SimulationSummary] = []
    best_lat = float("inf")
    for s in ordered:
        lat = getattr(s, latency_metric)
        if lat < best_lat - 1e-9:
            frontier.append(s)
            best_lat = lat
    return frontier
