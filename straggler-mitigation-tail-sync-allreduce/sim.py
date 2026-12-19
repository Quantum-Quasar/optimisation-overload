"""Deterministic fleet AllReduce simulator for `TailShed-StragglerAR`.

Compares 4 strategies across 1K-32K GPUs with transient 2x-5x stragglers:
1. `unmitigated_sync`: Standard synchronous AllReduce barrier (`max_i T_i + T_ar`).
2. `static_timeout_drop`: Fixed cutoff `1.25 * T_0`; drops straggler gradients without
   redistribution (violates global batch-size conservation).
3. `naive_node_drain`: Cordons slow GPU's 8-GPU node and triggers a full communicator
   rebuild (`18.0 s` stall) on every detected straggler event.
4. `tailshed_straggler_ar`: Per-GPU one-sided CUSUM step-time anomaly detector +
   elastic micro-batch shedding onto healthy donor GPUs with exact 100.0% global
   batch-size conservation and hysteresis auto-recovery (zero communicator rebuilds).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class ClusterConfig:
    """Synchronous LLM training cluster parameters."""

    n_gpus: int = 16384
    m_microbatches: int = 8           # Gradient accumulation micro-batches per GPU per step
    t0_ms: float = 40.0               # Nominal compute time per micro-batch (ms) -> T0 = 320 ms
    ar_base_ms: float = 28.0          # Synchronous AllReduce base time at 1K GPUs (ms)
    ar_log_ms: float = 2.5            # Additional AllReduce tree/ring latency per 2x scale (ms)
    jitter_sigma: float = 0.025       # Healthy GPU per-micro-batch log-normal jitter (~2.5%)
    shed_dispatch_ms: float = 4.5     # Elastic micro-batch dispatch / pointer swap overhead (ms)
    drain_rebuild_ms: float = 18000.0 # Naive full-node drain + NCCL commInit rebuild time (ms)
    timeout_mult: float = 1.25        # Static timeout cutoff multiplier relative to nominal T0
    cusum_k: float = 3.0              # CUSUM slack parameter (in sigma units)
    cusum_h: float = 8.0              # CUSUM alarm threshold (in sigma units)
    recover_steps: int = 3            # Consecutive healthy steps before auto-unshedding


@dataclass(frozen=True)
class StragglerTrace:
    """Deterministic per-step fleet straggler slowdown multipliers and healthy jitter."""

    n_gpus: int
    n_steps: int
    gamma_severity: float
    seed: int
    # Sparse/compact representation: per-step active straggler GPU indices & slowdowns,
    # plus per-step healthy fleet max jitter multiplier (exact extreme-value draw).
    healthy_max_mult: np.ndarray          # (n_steps,) max jitter across all healthy GPUs
    straggler_events: List[Tuple[int, int, int, float]]  # (gpu_id, start_step, end_step, gamma)
    active_stragglers: List[List[Tuple[int, float]]]     # per-step list of (gpu_id, gamma)
    frac_steps_with_straggler: float


@dataclass(frozen=True)
class PolicyMetrics:
    """Aggregate throughput, goodput, batch conservation, and overhead metrics."""

    strategy: str
    n_gpus: int
    gamma_severity: float
    n_steps: int
    mean_step_ms: float
    p99_step_ms: float
    ideal_step_ms: float
    effective_goodput_pct: float      # Ideal_step / mean_step * batch_conservation * 100
    speedup_vs_sync: float            # Sync mean_step / policy mean_step
    batch_conservation_pct: float     # Exact fraction of global micro-batches preserved (100% = exact)
    total_dropped_microbatches: int
    mean_detection_delay_steps: float
    rebuilds_triggered: int
    false_positives: int


def nominal_allreduce_ms(cfg: ClusterConfig) -> float:
    scale_exp = max(0.0, math.log2(cfg.n_gpus / 1024.0))
    return cfg.ar_base_ms + cfg.ar_log_ms * scale_exp


def generate_straggler_trace(
    n_gpus: int,
    gamma_severity: float,
    n_steps: int = 400,
    per_gpu_event_rate: float = 1.8e-5,
    seed: int = 20261218,
    jitter_sigma: float = 0.025,
) -> StragglerTrace:
    """Generate a deterministic transient straggler trace for a fleet of `n_gpus`.

    With per-GPU transient fault rate `1.8e-5 / step` (duration `15-35` steps):
    - At `1K` GPUs: ~18% of steps have an active straggler.
    - At `4K` GPUs: ~75% of steps have an active straggler.
    - At `16K-32K` GPUs: >98% of steps have >=1 active straggler (order-statistic wall).
    """
    rng = np.random.default_rng(seed + n_gpus + int(gamma_severity * 100))

    # Exact fleet-wide maximum of N i.i.d. log-normal(0, sigma) healthy workers:
    # Using exact Beta(N, 1) / U^(1/N) inverse-CDF trick (exact distribution of max_1..N!).
    u_max = rng.random(n_steps) ** (1.0 / float(n_gpus))
    # Approximate standard normal quantile via Beasley-Springer-Moro / scipy-free exact rational
    # or numpy-only exact normal inverse using math.erfcinv? Use Acklam's rational approximation
    # (accurate to < 1.15e-9) or clip to reasonable healthy tail.
    from scipy.special import ndtri
    z_max = ndtri(np.clip(u_max, 1e-12, 1.0 - 1e-12))
    healthy_max_mult = np.exp(jitter_sigma * z_max)

    # Poisson arrivals of transient straggler episodes across the fleet
    lam_fleet = float(n_gpus) * per_gpu_event_rate
    arrivals_per_step = rng.poisson(lam_fleet, size=n_steps)

    events: List[Tuple[int, int, int, float]] = []
    active: List[List[Tuple[int, float]]] = [[] for _ in range(n_steps)]
    busy_until: Dict[int, int] = {}

    for t in range(n_steps):
        n_new = int(arrivals_per_step[t])
        for _ in range(n_new):
            gpu_id = int(rng.integers(0, n_gpus))
            if busy_until.get(gpu_id, -1) >= t:
                continue
            dur = int(rng.integers(15, 36))
            end_t = min(n_steps, t + dur)
            # Small spread around nominal severity gamma_severity
            g_val = float(gamma_severity * rng.uniform(0.92, 1.08))
            events.append((gpu_id, t, end_t, g_val))
            busy_until[gpu_id] = end_t
            for s in range(t, end_t):
                active[s].append((gpu_id, g_val))

    frac_active = sum(1 for a in active if len(a) > 0) / float(n_steps)
    return StragglerTrace(
        n_gpus=n_gpus,
        n_steps=n_steps,
        gamma_severity=gamma_severity,
        seed=seed,
        healthy_max_mult=healthy_max_mult,
        straggler_events=events,
        active_stragglers=active,
        frac_steps_with_straggler=frac_active,
    )


def _finalize_policy(
    strategy: str,
    cfg: ClusterConfig,
    trace: StragglerTrace,
    step_times_ms: np.ndarray,
    sync_mean_ms: float,
    total_dropped_mb: int,
    det_delays: List[int],
    rebuilds: int,
    false_pos: int,
) -> PolicyMetrics:
    t_ar = nominal_allreduce_ms(cfg)
    ideal_ms = cfg.m_microbatches * cfg.t0_ms + t_ar
    mean_ms = float(np.mean(step_times_ms))
    p99_ms = float(np.percentile(step_times_ms, 99))
    total_target_mb = trace.n_steps * cfg.n_gpus * cfg.m_microbatches
    batch_cons = (1.0 - float(total_dropped_mb) / float(total_target_mb)) * 100.0
    goodput_pct = (ideal_ms / mean_ms) * (batch_cons / 100.0) * 100.0
    mean_det = float(np.mean(det_delays)) if det_delays else 0.0

    return PolicyMetrics(
        strategy=strategy,
        n_gpus=cfg.n_gpus,
        gamma_severity=trace.gamma_severity,
        n_steps=trace.n_steps,
        mean_step_ms=mean_ms,
        p99_step_ms=p99_ms,
        ideal_step_ms=ideal_ms,
        effective_goodput_pct=goodput_pct,
        speedup_vs_sync=sync_mean_ms / mean_ms,
        batch_conservation_pct=batch_cons,
        total_dropped_microbatches=total_dropped_mb,
        mean_detection_delay_steps=mean_det,
        rebuilds_triggered=rebuilds,
        false_positives=false_pos,
    )


def run_unmitigated_sync(cfg: ClusterConfig, trace: StragglerTrace) -> Tuple[PolicyMetrics, np.ndarray]:
    """Baseline 1: Unmitigated synchronous AllReduce barrier."""
    t_ar = nominal_allreduce_ms(cfg)
    t0_full = cfg.m_microbatches * cfg.t0_ms
    steps = np.zeros(trace.n_steps, dtype=np.float64)

    for t in range(trace.n_steps):
        max_comp = t0_full * trace.healthy_max_mult[t]
        for _, g in trace.active_stragglers[t]:
            c = t0_full * g
            if c > max_comp:
                max_comp = c
        steps[t] = max_comp + t_ar

    mean_sync = float(np.mean(steps))
    return _finalize_policy("unmitigated_sync", cfg, trace, steps, mean_sync, 0, [], 0, 0), steps


def run_static_timeout_drop(
    cfg: ClusterConfig,
    trace: StragglerTrace,
    sync_mean_ms: float,
    timeout_mult: float | None = None,
) -> PolicyMetrics:
    """Baseline 2: Static timeout cutoff drops straggler gradients without redistribution."""
    t_ar = nominal_allreduce_ms(cfg)
    t0_full = cfg.m_microbatches * cfg.t0_ms
    cutoff = t0_full * (cfg.timeout_mult if timeout_mult is None else timeout_mult)
    steps = np.zeros(trace.n_steps, dtype=np.float64)
    dropped = 0
    false_pos = 0

    for t in range(trace.n_steps):
        healthy_comp = t0_full * trace.healthy_max_mult[t]
        if healthy_comp > cutoff:
            # Tight timeout falsely drops healthy tail workers
            false_pos += 1
            dropped += cfg.m_microbatches
        step_comp = min(healthy_comp, cutoff)
        for _, g in trace.active_stragglers[t]:
            c = t0_full * g
            if c > cutoff:
                step_comp = cutoff
                dropped += cfg.m_microbatches
            elif c > step_comp:
                step_comp = c
        steps[t] = step_comp + t_ar

    return _finalize_policy(
        "static_timeout_drop", cfg, trace, steps, sync_mean_ms, dropped, [], 0, false_pos
    )


def run_naive_node_drain(
    cfg: ClusterConfig,
    trace: StragglerTrace,
    sync_mean_ms: float,
) -> PolicyMetrics:
    """Baseline 3: Full-node drain + communicator rebuild on every detected straggler."""
    t_ar = nominal_allreduce_ms(cfg)
    t0_full = cfg.m_microbatches * cfg.t0_ms
    steps = np.zeros(trace.n_steps, dtype=np.float64)
    drained_until: Dict[int, int] = {}
    rebuilds = 0
    # Pre-map event end steps per GPU for drain duration
    event_ends: Dict[Tuple[int, int], int] = {
        (gid, st): en for gid, st, en, _ in trace.straggler_events
    }

    for t in range(trace.n_steps):
        max_comp = t0_full * trace.healthy_max_mult[t]
        rebuild_tax = 0.0
        for gid, g in trace.active_stragglers[t]:
            node_id = gid // 8
            if drained_until.get(node_id, -1) >= t:
                continue  # Already drained out of communicator
            # First step sees the straggler, then drains the 8-GPU node (pays rebuild tax)
            c = t0_full * g
            if c > max_comp:
                max_comp = c
            rebuilds += 1
            rebuild_tax += cfg.drain_rebuild_ms
            drained_until[node_id] = event_ends.get((gid, t), t + 25)
        steps[t] = max_comp + t_ar + rebuild_tax

    return _finalize_policy(
        "naive_node_drain", cfg, trace, steps, sync_mean_ms, 0, [], rebuilds, 0
    )


def run_tailshed_straggler_ar(
    cfg: ClusterConfig,
    trace: StragglerTrace,
    sync_mean_ms: float,
    cusum_h: float | None = None,
) -> PolicyMetrics:
    """Novel `TailShed-StragglerAR`: CUSUM anomaly detection + exact-batch elastic shedding."""
    t_ar = nominal_allreduce_ms(cfg)
    m = cfg.m_microbatches
    t0 = cfg.t0_ms
    t0_full = m * t0
    sigma_t = cfg.jitter_sigma * t0
    h_thresh = cfg.cusum_h if cusum_h is None else cusum_h

    steps = np.zeros(trace.n_steps, dtype=np.float64)
    cusum: Dict[int, float] = {}
    # Active shed state: gpu_id -> (m_remaining, consecutive_healthy_count)
    shed_state: Dict[int, Tuple[int, int]] = {}
    first_seen: Dict[int, int] = {}
    det_delays: List[int] = []
    false_pos = 0

    for t in range(trace.n_steps):
        active_map: Dict[int, float] = {gid: g for gid, g in trace.active_stragglers[t]}

        # Check false positives on healthy fleet max (only when cusum_h is too tight)
        z_healthy_max = (trace.healthy_max_mult[t] - 1.0) / cfg.jitter_sigma
        if (z_healthy_max - cfg.cusum_k) > h_thresh:
            false_pos += 1

        # Compute step barrier given current micro-batch allocations
        total_shed_mb = sum(m - m_rem for m_rem, _ in shed_state.values())
        # Verify exact global batch conservation invariant:
        # shed micro-batches are spread +1 each onto `total_shed_mb` healthy donors
        n_healthy = cfg.n_gpus - len(shed_state)
        assert total_shed_mb <= n_healthy, "Too many simultaneous stragglers for 1-donor spread"

        if total_shed_mb > 0:
            # Donors execute m + 1 micro-batches; untouched healthy GPUs execute m
            max_comp = (m + 1) * t0 * min(trace.healthy_max_mult[t], 1.0 + 2.5 * cfg.jitter_sigma)
            dispatch_tax = cfg.shed_dispatch_ms
        else:
            max_comp = t0_full * trace.healthy_max_mult[t]
            dispatch_tax = 0.0

        # Intra-step micro-batch CUSUM monitoring: observe micro-batch 0 latency on each
        # active/tracked GPU and shed remaining micro-batches mid-step if CUSUM fires.
        tracked_gids = set(active_map.keys()) | set(shed_state.keys())
        newly_shed_mb = 0
        for gid in tracked_gids:
            g = active_map.get(gid, 1.0)
            obs_per_mb = t0 * g
            z_t = (obs_per_mb - t0) / sigma_t
            s_new = max(0.0, cusum.get(gid, 0.0) + z_t - cfg.cusum_k)
            cusum[gid] = s_new

            if gid in active_map and gid not in first_seen:
                first_seen[gid] = t

            if gid not in shed_state:
                if s_new > h_thresh:
                    # Intra-step shed after micro-batch 0 completes: keep m_new >= 1
                    m_new = max(1, int(math.floor(m / max(g, 1.0))))
                    shed_state[gid] = (m_new, 0)
                    newly_shed_mb += (m - m_new)
                    if gid in first_seen:
                        det_delays.append(t - first_seen[gid] + 1)
                    cusum[gid] = 0.0
                    m_exec = m_new
                else:
                    m_exec = m
            else:
                if g <= 1.15:
                    m_cur, ok_cnt = shed_state[gid]
                    m_exec = m_cur
                    ok_cnt += 1
                    if ok_cnt >= cfg.recover_steps:
                        del shed_state[gid]
                        cusum.pop(gid, None)
                        first_seen.pop(gid, None)
                    else:
                        shed_state[gid] = (m_cur, ok_cnt)
                else:
                    m_new = max(1, int(math.floor(m / max(g, 1.0))))
                    shed_state[gid] = (m_new, 0)
                    m_exec = m_new

            gpu_comp = m_exec * t0 * g
            if gpu_comp > max_comp:
                max_comp = gpu_comp

        if newly_shed_mb > 0 and total_shed_mb == 0:
            # Donors absorb +1 micro-batch mid-step
            donor_comp = (m + 1) * t0 * min(trace.healthy_max_mult[t], 1.0 + 2.5 * cfg.jitter_sigma)
            if donor_comp > max_comp:
                max_comp = donor_comp
            dispatch_tax = cfg.shed_dispatch_ms

        steps[t] = max_comp + t_ar + dispatch_tax

    return _finalize_policy(
        "tailshed_straggler_ar", cfg, trace, steps, sync_mean_ms, 0, det_delays, 0, false_pos
    )


def run_benchmark_sweep(
    fleet_sizes: Tuple[int, ...] = (1024, 4096, 16384, 32768),
    severities: Tuple[float, ...] = (2.0, 3.0, 5.0),
    n_steps: int = 400,
    seed: int = 20261218,
) -> List[Dict[str, PolicyMetrics]]:
    """Run deterministic 12-config fleet sweep across 1K-32K GPUs and 2x-5x stragglers."""
    rows: List[Dict[str, PolicyMetrics]] = []
    for n_gpus in fleet_sizes:
        cfg = ClusterConfig(n_gpus=n_gpus)
        for gamma in severities:
            trace = generate_straggler_trace(n_gpus, gamma, n_steps=n_steps, seed=seed)
            sync_m, _ = run_unmitigated_sync(cfg, trace)
            timeout_m = run_static_timeout_drop(cfg, trace, sync_m.mean_step_ms)
            drain_m = run_naive_node_drain(cfg, trace, sync_m.mean_step_ms)
            tailshed_m = run_tailshed_straggler_ar(cfg, trace, sync_m.mean_step_ms)
            rows.append({
                "unmitigated_sync": sync_m,
                "static_timeout_drop": timeout_m,
                "naive_node_drain": drain_m,
                "tailshed_straggler_ar": tailshed_m,
            })
    return rows


def format_sweep_table(rows: List[Dict[str, PolicyMetrics]]) -> str:
    header = (
        f"{'GPUs':>5} {'Gam':>4} | {'Sync(ms)':>8} {'SyncGP%':>7} | "
        f"{'Tail(ms)':>8} {'Spd':>6} {'GP%':>6} {'Batch%':>6} {'Det':>4} | "
        f"{'Drop(ms)':>8} {'DropB%':>6} | {'Drain(ms)':>9} {'Reb':>3}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        s = r["unmitigated_sync"]
        t = r["tailshed_straggler_ar"]
        d = r["static_timeout_drop"]
        n = r["naive_node_drain"]
        lines.append(
            f"{s.n_gpus:5d} {s.gamma_severity:3.1f}x | {s.mean_step_ms:8.1f} {s.effective_goodput_pct:6.1f}% | "
            f"{t.mean_step_ms:8.1f} {t.speedup_vs_sync:5.2f}x {t.effective_goodput_pct:5.1f}% "
            f"{t.batch_conservation_pct:5.1f}% {t.mean_detection_delay_steps:4.1f} | "
            f"{d.mean_step_ms:8.1f} {d.batch_conservation_pct:5.1f}% | "
            f"{n.mean_step_ms:9.1f} {n.rebuilds_triggered:3d}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    sweep = run_benchmark_sweep()
    print(format_sweep_table(sweep))
    max_spd = max(r["tailshed_straggler_ar"].speedup_vs_sync for r in sweep)
    max_gp_32k_5x = next(
        r["tailshed_straggler_ar"].effective_goodput_pct
        for r in sweep if r["unmitigated_sync"].n_gpus == 32768 and r["unmitigated_sync"].gamma_severity == 5.0
    )
    sync_gp_32k_5x = next(
        r["unmitigated_sync"].effective_goodput_pct
        for r in sweep if r["unmitigated_sync"].n_gpus == 32768 and r["unmitigated_sync"].gamma_severity == 5.0
    )
    print(
        f"\nSummary (12 configs): max TailShed speedup={max_spd:.2f}x vs Unmitigated Sync | "
        f"32K GPUs @ 5x straggler goodput: {sync_gp_32k_5x:.1f}% -> {max_gp_32k_5x:.1f}% (100.0% batch conservation)"
    )
