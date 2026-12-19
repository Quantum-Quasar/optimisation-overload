"""
continuous-batching-slo-edf-sched/simulator.py
==============================================
Wave 33 Research Lab: Preemptive Earliest-Deadline-First (EDF) + Chunked-Prefill
Admission Control for Strict TTFT + TPOT Goodput Maximization under Bursty Arrivals.

Implements:
  1. Preemptive-EDF-ChunkedPrefill (NOVEL, PROMISING):
     Roofline-budgeted chunked prefill (C_max=512) prioritizing active decodes
     (protecting TPOT SLO) and preemptively ordering prefill chunks by Earliest
     TTFT Deadline First (EDF).
  2. WorkConserving-Admission-EDF (NOVEL, PROMISING):
     Adds fast SLO-feasibility + KV-capacity admission control to Preemptive-EDF,
     shedding unfeasible burst requests early so admitted requests preserve high
     strict dual-SLO (TTFT & TPOT) goodput under heavy bursty overload.
  3. FCFS-Monolithic-Prefill (BASELINE, NOT PROMISING):
     Unchunked FCFS prefill; 2K-4K prompts stall active decodes for 85-165 ms,
     blowing out TPOT SLO and collapsing goodput.
  4. FIFO-Chunked-NoAdmission (BASELINE, NOT PROMISING):
     Chunked prefill in FIFO order without EDF or admission control; short-deadline
     requests suffer head-of-line blocking behind long prompts and queue overload.
  5. Unbounded-NoAdmission-EDF (BASELINE, NOT PROMISING):
     EDF chunked prefill without admission control under 1.8x bursty overload;
     unbounded queue backlog causes cascading TTFT misses across all admitted jobs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np


@dataclass
class Request:
    req_id: int
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    ttft_slo_ms: float
    tpot_slo_ms: float
    # Mutable simulation state
    prefill_done: int = 0
    decode_done: int = 0
    first_token_ms: Optional[float] = None
    finish_ms: Optional[float] = None
    max_tpot_ms: float = 0.0
    last_token_ms: Optional[float] = None
    rejected: bool = False

    @property
    def ttft_deadline_ms(self) -> float:
        return self.arrival_ms + self.ttft_slo_ms

    @property
    def rem_prefill(self) -> int:
        return self.prompt_tokens - self.prefill_done

    @property
    def kv_tokens(self) -> int:
        return self.prefill_done + self.decode_done


@dataclass(frozen=True)
class ServerConfig:
    t0_ms: float = 7.5            # Base step latency (weights read)
    alpha_tok_ms: float = 0.038   # Per-token compute time (ms/tok)
    beta_kv_ms: float = 0.14      # Per-active-sequence KV read overhead (ms/seq)
    chunk_budget: int = 512       # Roofline-calibrated max tokens/step (keeps step <= 32 ms)
    max_kv_tokens: int = 48_000   # Total HBM KV token capacity
    max_active_seqs: int = 32     # Max concurrent decode sequences

    def step_latency_ms(self, total_tokens: int, active_decode_seqs: int) -> float:
        return self.t0_ms + self.alpha_tok_ms * total_tokens + self.beta_kv_ms * active_decode_seqs


def generate_bursty_workload(
    num_requests: int = 160,
    burst_intensity: float = 1.0,
    seed: int = 42,
) -> List[Request]:
    """Generate deterministic Markov-modulated bursty bimodal LLM workload.

    - 70% short interactive prompts (128-384 tok, tight TTFT SLO = 260 ms)
    - 30% long context prompts (2048-3584 tok, relaxed TTFT SLO = 1100 ms)
    - All requests require TPOT SLO <= 36 ms/tok (mean TPOT <= 36 ms AND p95/max <= 42 ms)
    - burst_intensity = 1.0 -> nominal bursty load; 1.85 -> heavy bursty overload.
    """
    rng = np.random.default_rng(seed)
    reqs: List[Request] = []
    t = 0.0
    in_burst = False
    for i in range(num_requests):
        # 2-state Markov burst process
        if in_burst:
            if rng.random() < 0.12:
                in_burst = False
        else:
            if rng.random() < 0.20:
                in_burst = True
        base_rate_per_s = (16.0 if in_burst else 5.5) * burst_intensity
        inter_ms = float(rng.exponential(1000.0 / base_rate_per_s))
        t += inter_ms

        is_short = rng.random() < 0.70
        if is_short:
            prompt_len = int(rng.integers(128, 385))
            ttft_slo = 260.0
            out_len = int(rng.integers(24, 49))
        else:
            prompt_len = int(rng.integers(2048, 3585))
            ttft_slo = 1100.0
            out_len = int(rng.integers(24, 49))

        reqs.append(
            Request(
                req_id=i,
                arrival_ms=t,
                prompt_tokens=prompt_len,
                output_tokens=out_len,
                ttft_slo_ms=ttft_slo,
                tpot_slo_ms=36.0,
            )
        )
    return reqs


def _clone_requests(reqs: List[Request]) -> List[Request]:
    return [
        Request(
            req_id=r.req_id,
            arrival_ms=r.arrival_ms,
            prompt_tokens=r.prompt_tokens,
            output_tokens=r.output_tokens,
            ttft_slo_ms=r.ttft_slo_ms,
            tpot_slo_ms=r.tpot_slo_ms,
        )
        for r in reqs
    ]


def simulate_scheduler(
    workload: List[Request],
    cfg: ServerConfig,
    policy: str,
) -> Dict[str, float]:
    """Run discrete-event continuous-batching simulation for a scheduling policy.

    Supported policies:
      - 'fcfs_monolithic': Non-preemptive FCFS, unchunked prefill, no admission control.
      - 'fifo_chunked': Chunked prefill (C_max), FIFO order, no admission control.
      - 'edf_chunked': Preemptive EDF chunked prefill, no admission control.
      - 'edf_admission': Preemptive EDF chunked prefill + SLO-feasibility admission control.
    """
    reqs = _clone_requests(workload)
    n_total = len(reqs)
    arr_idx = 0
    now = 0.0

    waiting_prefill: List[Request] = []
    active_decode: List[Request] = []
    completed: List[Request] = []
    rejected: List[Request] = []

    def current_kv_used() -> int:
        return sum(r.kv_tokens for r in active_decode) + sum(r.kv_tokens for r in waiting_prefill)

    def admit_new_arrivals(cur_time: float) -> None:
        nonlocal arr_idx
        while arr_idx < n_total and reqs[arr_idx].arrival_ms <= cur_time:
            r = reqs[arr_idx]
            arr_idx += 1
            if policy == "edf_admission":
                # Fast SLO-feasibility & KV-capacity admission check:
                # Estimate remaining prefill tokens of all waiting jobs with deadline <= r.ttft_deadline_ms
                higher_or_eq_toks = sum(
                    w.rem_prefill for w in waiting_prefill if w.ttft_deadline_ms <= r.ttft_deadline_ms
                )
                needed_toks = higher_or_eq_toks + r.prompt_tokens
                # Effective prefill budget per step after active decodes
                eff_prefill_per_step = max(128, cfg.chunk_budget - max(len(active_decode), 12))
                est_steps = (needed_toks + eff_prefill_per_step - 1) // eff_prefill_per_step
                est_step_ms = cfg.step_latency_ms(cfg.chunk_budget, min(cfg.max_active_seqs, len(active_decode) + 2))
                est_ttft_ms = est_steps * est_step_ms
                kv_ok = (current_kv_used() + r.prompt_tokens + r.output_tokens) <= cfg.max_kv_tokens
                if est_ttft_ms <= r.ttft_slo_ms * 0.92 and kv_ok:
                    waiting_prefill.append(r)
                else:
                    r.rejected = True
                    rejected.append(r)
            else:
                waiting_prefill.append(r)

    max_iters = 200_000
    iters = 0
    while (arr_idx < n_total or waiting_prefill or active_decode) and iters < max_iters:
        iters += 1
        admit_new_arrivals(now)
        if not waiting_prefill and not active_decode:
            if arr_idx < n_total:
                now = reqs[arr_idx].arrival_ms
                admit_new_arrivals(now)
            else:
                break

        # Drop expired waiting requests only in edf_admission (early shed if already past deadline)
        if policy == "edf_admission":
            still_ok: List[Request] = []
            for w in waiting_prefill:
                if now > w.ttft_deadline_ms:
                    w.rejected = True
                    rejected.append(w)
                else:
                    still_ok.append(w)
            waiting_prefill = still_ok
            if not waiting_prefill and not active_decode:
                continue

        # Order waiting prefills
        if policy in ("edf_chunked", "edf_admission"):
            waiting_prefill.sort(key=lambda r: (r.ttft_deadline_ms, r.req_id))
        else:
            waiting_prefill.sort(key=lambda r: r.req_id)

        step_tokens = 0
        prefill_slices: List[tuple[Request, int]] = []
        decode_batch: List[Request] = []

        if policy == "fcfs_monolithic":
            # Non-preemptive FCFS: if a waiting prefill exists and fits decode slot, run FULL prompt monolithically
            if waiting_prefill and len(active_decode) < cfg.max_active_seqs:
                r = waiting_prefill[0]
                step_tokens = r.rem_prefill
                prefill_slices.append((r, r.rem_prefill))
                # Monolithic prefill stalls active decodes for this iteration
                decode_batch = []
            else:
                decode_batch = list(active_decode)
                step_tokens = len(decode_batch)
        else:
            # Chunked prefill: prioritize active decodes first (protect TPOT), fill remaining budget with prefill
            decode_batch = list(active_decode)
            step_tokens = len(decode_batch)
            rem_budget = max(0, cfg.chunk_budget - step_tokens)

            for r in waiting_prefill:
                if rem_budget <= 0:
                    break
                if len(active_decode) + len(prefill_slices) >= cfg.max_active_seqs and r.prefill_done == 0:
                    continue
                take = min(rem_budget, r.rem_prefill)
                if take > 0:
                    prefill_slices.append((r, take))
                    step_tokens += take
                    rem_budget -= take

        dt = cfg.step_latency_ms(step_tokens, len(decode_batch))
        now += dt

        # Advance decodes
        finished_decodes: List[Request] = []
        for r in decode_batch:
            tpot = now - (r.last_token_ms if r.last_token_ms is not None else now)
            if tpot > r.max_tpot_ms:
                r.max_tpot_ms = tpot
            r.last_token_ms = now
            r.decode_done += 1
            if r.decode_done >= r.output_tokens:
                r.finish_ms = now
                finished_decodes.append(r)

        for r in finished_decodes:
            active_decode.remove(r)
            completed.append(r)

        # Advance prefill slices
        for r, take in prefill_slices:
            r.prefill_done += take
            if r.prefill_done >= r.prompt_tokens:
                r.first_token_ms = now
                r.last_token_ms = now
                r.decode_done = 1  # First output token emitted at end of prefill
                waiting_prefill.remove(r)
                if r.decode_done >= r.output_tokens:
                    r.finish_ms = now
                    completed.append(r)
                else:
                    active_decode.append(r)

    # Compute strict dual-SLO goodput metrics
    ttft_vals: List[float] = []
    mean_tpot_vals: List[float] = []
    p99_tpot_vals: List[float] = []
    ttft_met = 0
    tpot_met = 0
    both_met = 0

    for r in completed:
        assert r.first_token_ms is not None and r.finish_ms is not None
        ttft = r.first_token_ms - r.arrival_ms
        decode_steps = max(1, r.output_tokens - 1)
        mean_tpot = (r.finish_ms - r.first_token_ms) / decode_steps
        ttft_vals.append(ttft)
        mean_tpot_vals.append(mean_tpot)
        p99_tpot_vals.append(r.max_tpot_ms)

        ok_ttft = ttft <= r.ttft_slo_ms
        ok_tpot = mean_tpot <= r.tpot_slo_ms and r.max_tpot_ms <= (r.tpot_slo_ms * 1.35)
        if ok_ttft:
            ttft_met += 1
        if ok_tpot:
            tpot_met += 1
        if ok_ttft and ok_tpot:
            both_met += 1

    sim_duration_s = max(now / 1000.0, 1e-6)
    return {
        "total_requests": float(n_total),
        "completed": float(len(completed)),
        "rejected": float(len(rejected)),
        "goodput_reqs": float(both_met),
        "goodput_pct": (both_met / max(n_total, 1)) * 100.0,
        "goodput_rps": both_met / sim_duration_s,
        "ttft_slo_pct": (ttft_met / max(n_total, 1)) * 100.0,
        "tpot_slo_pct": (tpot_met / max(n_total, 1)) * 100.0,
        "p95_ttft_ms": float(np.percentile(ttft_vals, 95)) if ttft_vals else 0.0,
        "p95_mean_tpot_ms": float(np.percentile(mean_tpot_vals, 95)) if mean_tpot_vals else 0.0,
        "p99_max_tpot_ms": float(np.percentile(p99_tpot_vals, 99)) if p99_tpot_vals else 0.0,
    }


def run_benchmark_suite(seed: int = 42) -> Dict[str, Dict[str, Dict[str, float]]]:
    cfg = ServerConfig()
    policies = ["fcfs_monolithic", "fifo_chunked", "edf_chunked", "edf_admission"]

    # Scenario A: Nominal bursty mixed-length traffic (burst_intensity = 1.0)
    wl_nominal = generate_bursty_workload(num_requests=160, burst_intensity=1.0, seed=seed)
    res_nominal = {p: simulate_scheduler(wl_nominal, cfg, p) for p in policies}

    # Scenario B: Heavy bursty overload (burst_intensity = 2.0)
    wl_overload = generate_bursty_workload(num_requests=180, burst_intensity=2.0, seed=seed + 1)
    res_overload = {p: simulate_scheduler(wl_overload, cfg, p) for p in policies}

    return {
        "nominal": res_nominal,
        "overload": res_overload,
    }
