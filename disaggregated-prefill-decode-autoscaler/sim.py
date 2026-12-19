"""Deterministic Queueing Simulator for Dynamic Prefill/Decode Pool Autoscaling (`DynPD-AutoScale`).

Compares 4 serving architectures on a 16-GPU cluster across a 600s multi-regime workload trace:
  - Phase 1 (0-180s):   RAG Long-Prefill burst (L_in ~ 8192, L_out ~ 128) -> Prefill-heavy
  - Phase 2 (180-320s): Balanced Chat (L_in ~ 1536, L_out ~ 384)          -> Balanced
  - Phase 3 (320-480s): Reasoning Long-Decode (L_in ~ 384, L_out ~ 2048)  -> Decode-heavy
  - Phase 4 (480-600s): Noisy Bursty Mixed (high arrival jitter)          -> Thrashing stress test

Policies compared:
  1. `DynPD-AutoScale`: EWMA demand estimator + hysteresis deadband (H=2 GPUs) +
     cooldown (40s) + KV-drain amortization gate.
  2. `Static 1:3 P/D`: Fixed 4 Prefill + 12 Decode GPUs (zero migration, starves on RAG prefill).
  3. `Colocated Serving`: All 16 GPUs run shared prefill+decode (suffers P/D interference on TPOT).
  4. `Naive Zero-Hysteresis`: Instantaneous 5s rebalance with deadband=0, cooldown=0 (thrashes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClusterConfig:
    """Physical cluster & SLO parameters."""

    n_gpus: int = 16
    prefill_tok_per_s_per_gpu: float = 48000.0   # FP8 compute-bound prefill tok/s per GPU
    decode_tok_per_s_per_gpu: float = 3200.0     # HBM-bound decode tok/s per GPU
    base_tpot_ms: float = 20.0                   # Unloaded decode TPOT (ms/tok)
    ttft_slo_ms: float = 500.0                   # Time-to-first-token SLO (ms)
    tpot_slo_ms: float = 35.0                    # Time-per-output-token SLO (ms)
    kv_drain_time_s: float = 12.0                # Effective GPU unavailability during KV migration (s)
    dt_s: float = 1.0                            # Simulation time step (s)
    control_interval_s: float = 5.0              # Autoscaler decision cadence (s)


@dataclass(frozen=True)
class TickWorkload:
    """Workload arrival characteristics for a single 1s simulation tick."""

    t_s: int
    phase: str
    arrival_rps: float
    prompt_len: float
    output_len: float

    @property
    def prefill_tok_demand(self) -> float:
        return self.arrival_rps * self.prompt_len

    @property
    def decode_tok_demand(self) -> float:
        return self.arrival_rps * self.output_len


@dataclass(frozen=True)
class PolicyMetrics:
    """Aggregate verification metrics for one serving policy over the 600s trace."""

    policy: str
    overall_slo_goodput_pct: float
    rag_slo_goodput_pct: float
    reasoning_slo_goodput_pct: float
    noisy_slo_goodput_pct: float
    p95_ttft_ms: float
    p95_tpot_ms: float
    num_rebalances: int
    total_gpus_migrated: int
    kv_drain_gpu_seconds: float
    mean_prefill_gpus: float


def generate_workload_trace(total_s: int = 600, seed: int = 42) -> list[TickWorkload]:
    """Generate deterministic 600s multi-regime trace with realistic bursty arrival jitter."""
    rng = np.random.default_rng(seed)
    trace: list[TickWorkload] = []

    for t in range(total_s):
        if t < 180:
            # Phase 1: RAG Long-Prefill (needs ~10 P : 6 D GPUs)
            phase = "rag_prefill"
            base_rps = 46.0
            jitter = rng.normal(0.0, 4.0)
            rps = max(15.0, base_rps + jitter)
            prompt_len = max(2048.0, 8192.0 + rng.normal(0.0, 600.0))
            output_len = max(64.0, 260.0 + rng.normal(0.0, 30.0))
        elif t < 320:
            # Phase 2: Balanced Chat (needs ~6 P : 10 D GPUs)
            phase = "balanced_chat"
            base_rps = 68.0
            rps = max(20.0, base_rps + rng.normal(0.0, 5.0))
            prompt_len = max(512.0, 2600.0 + rng.normal(0.0, 250.0))
            output_len = max(128.0, 380.0 + rng.normal(0.0, 40.0))
        elif t < 480:
            # Phase 3: Reasoning Long-Decode (needs ~2 P : 14 D GPUs)
            phase = "reasoning_decode"
            base_rps = 18.5
            rps = max(8.0, base_rps + rng.normal(0.0, 1.5))
            prompt_len = max(128.0, 512.0 + rng.normal(0.0, 80.0))
            output_len = max(1024.0, 2100.0 + rng.normal(0.0, 150.0))
        else:
            # Phase 4: Noisy Bursty Mixed (rapid alternating spikes around ~6P:10D)
            # Designed specifically to expose zero-hysteresis thrashing!
            phase = "noisy_mixed"
            osc = 1.0 if ((t // 5) % 2 == 0) else -1.0
            rps = max(20.0, 54.0 + rng.normal(0.0, 6.0))
            prompt_len = max(512.0, 3100.0 + 1700.0 * osc + rng.normal(0.0, 350.0))
            output_len = max(128.0, 460.0 - 140.0 * osc + rng.normal(0.0, 50.0))

        trace.append(
            TickWorkload(
                t_s=t,
                phase=phase,
                arrival_rps=float(rps),
                prompt_len=float(prompt_len),
                output_len=float(output_len),
            )
        )
    return trace


def compute_optimal_prefill_gpus(
    prefill_tok_s: float,
    decode_tok_s: float,
    cfg: ClusterConfig,
) -> int:
    """Compute ideal integer Prefill GPU count balancing prefill & decode utilization."""
    req_p = prefill_tok_s / cfg.prefill_tok_per_s_per_gpu
    req_d = decode_tok_s / cfg.decode_tok_per_s_per_gpu
    denom = req_p + req_d
    if denom <= 1e-9:
        return max(1, cfg.n_gpus // 4)
    ideal = int(round(cfg.n_gpus * (req_p / denom)))
    return max(1, min(cfg.n_gpus - 1, ideal))


def _simulate_disaggregated_policy(
    policy_name: str,
    trace: list[TickWorkload],
    cfg: ClusterConfig,
    init_p: int = 4,
    enable_autoscale: bool = True,
    hysteresis_band: int = 2,
    cooldown_s: float = 40.0,
    ewma_alpha: float = 0.25,
    amortize_horizon_s: float = 60.0,
    use_amortization_gate: bool = True,
) -> PolicyMetrics:
    """Simulate a disaggregated P/D pool with queueing dynamics and KV-drain downtime."""
    n_p = init_p
    n_d = cfg.n_gpus - init_p

    # Queued token backlogs (in tokens)
    q_prefill = 0.0
    q_decode = 0.0

    # Active draining GPUs: list of (remaining_drain_s, target_role)
    # While draining, a GPU contributes 0 prefill and 0 decode capacity
    draining: list[list] = []

    ema_p_demand = trace[0].prefill_tok_demand
    ema_d_demand = trace[0].decode_tok_demand
    last_rebalance_t = -1000.0

    num_rebalances = 0
    total_gpus_migrated = 0
    kv_drain_gpu_seconds = 0.0

    ttft_samples: list[float] = []
    tpot_samples: list[float] = []
    p_gpu_history: list[int] = []

    phase_good_reqs: dict[str, float] = {}
    phase_total_reqs: dict[str, float] = {}

    for tick in trace:
        # 1. Advance active KV-drain migrations
        still_draining: list[list] = []
        for item in draining:
            item[0] -= cfg.dt_s
            kv_drain_gpu_seconds += cfg.dt_s
            if item[0] <= 0.0:
                if item[1] == "P":
                    n_p += 1
                else:
                    n_d += 1
            else:
                still_draining.append(item)
        draining = still_draining

        # 2. Update EWMA demand estimate
        ema_p_demand = ewma_alpha * tick.prefill_tok_demand + (1.0 - ewma_alpha) * ema_p_demand
        ema_d_demand = ewma_alpha * tick.decode_tok_demand + (1.0 - ewma_alpha) * ema_d_demand

        # 3. Autoscaler decision at control interval
        if enable_autoscale and (tick.t_s % int(cfg.control_interval_s) == 0):
            # Effective committed counts including in-flight transitions
            inflight_to_p = sum(1 for d in draining if d[1] == "P")
            inflight_to_d = sum(1 for d in draining if d[1] == "D")
            eff_p = n_p + inflight_to_p
            eff_d = n_d + inflight_to_d

            est_p = ema_p_demand if ewma_alpha < 1.0 else tick.prefill_tok_demand
            est_d = ema_d_demand if ewma_alpha < 1.0 else tick.decode_tok_demand
            target_p = compute_optimal_prefill_gpus(est_p, est_d, cfg)
            delta = target_p - eff_p

            if abs(delta) >= hysteresis_band and (tick.t_s - last_rebalance_t) >= cooldown_s:
                k = abs(delta)
                # Ensure at least 1 active GPU remains in the donor pool
                if delta > 0:
                    k = min(k, max(0, n_d - 1))
                else:
                    k = min(k, max(0, n_p - 1))

                should_move = k > 0
                if should_move and use_amortization_gate:
                    # Estimate bottleneck goodput fraction before vs after move
                    cur_p_frac = min(1.0, (eff_p * cfg.prefill_tok_per_s_per_gpu) / max(1.0, est_p))
                    cur_d_frac = min(1.0, (eff_d * cfg.decode_tok_per_s_per_gpu) / max(1.0, est_d))
                    g_before = min(cur_p_frac, cur_d_frac)

                    new_p = eff_p + (k if delta > 0 else -k)
                    new_d = eff_d + (-k if delta > 0 else k)
                    new_p_frac = min(1.0, (new_p * cfg.prefill_tok_per_s_per_gpu) / max(1.0, est_p))
                    new_d_frac = min(1.0, (new_d * cfg.decode_tok_per_s_per_gpu) / max(1.0, est_d))
                    g_after = min(new_p_frac, new_d_frac)

                    # During drain, donor pool loses k GPUs for kv_drain_time_s
                    drain_p = eff_p - (k if delta < 0 else 0)
                    drain_d = eff_d - (k if delta > 0 else 0)
                    g_drain = min(
                        min(1.0, (drain_p * cfg.prefill_tok_per_s_per_gpu) / max(1.0, est_p)),
                        min(1.0, (drain_d * cfg.decode_tok_per_s_per_gpu) / max(1.0, est_d)),
                    )
                    net_gain = (
                        (g_after - g_before) * max(0.0, amortize_horizon_s - cfg.kv_drain_time_s)
                        - max(0.0, g_before - g_drain) * cfg.kv_drain_time_s
                    )
                    should_move = net_gain > 0.0

                if should_move:
                    if delta > 0:
                        n_d -= k
                        for _ in range(k):
                            draining.append([cfg.kv_drain_time_s, "P"])
                    else:
                        n_p -= k
                        for _ in range(k):
                            draining.append([cfg.kv_drain_time_s, "D"])
                    num_rebalances += 1
                    total_gpus_migrated += k
                    last_rebalance_t = float(tick.t_s)

        p_gpu_history.append(n_p)

        # 4. Step prefill & decode queues
        cap_p = max(1, n_p) * cfg.prefill_tok_per_s_per_gpu * cfg.dt_s
        cap_d = max(1, n_d) * cfg.decode_tok_per_s_per_gpu * cfg.dt_s

        q_prefill = min(q_prefill + tick.prefill_tok_demand * cfg.dt_s, cap_p * 8.0)
        served_p = min(q_prefill, cap_p)
        q_prefill -= served_p

        q_decode = min(q_decode + tick.decode_tok_demand * cfg.dt_s, cap_d * 8.0)
        served_d = min(q_decode, cap_d)
        q_decode -= served_d

        # 5. Compute TTFT and TPOT for this tick
        # TTFT = base compute time for 1 prompt + queueing wait
        base_ttft_ms = 1000.0 * (tick.prompt_len / cfg.prefill_tok_per_s_per_gpu)
        queue_wait_ms = 1000.0 * (q_prefill / max(1.0, cap_p))
        ttft_ms = base_ttft_ms + queue_wait_ms

        # TPOT increases smoothly with decode utilization & queue pressure
        d_util = (tick.decode_tok_demand + q_decode) / max(1.0, cap_d)
        if d_util <= 1.0:
            tpot_ms = cfg.base_tpot_ms * (1.0 + 0.55 * (d_util ** 2))
        else:
            tpot_ms = cfg.base_tpot_ms * (1.55 + 1.45 * (d_util - 1.0))

        ttft_samples.append(ttft_ms)
        tpot_samples.append(tpot_ms)

        # Fraction of arriving requests meeting BOTH TTFT and TPOT SLOs
        ttft_ok = 1.0 if ttft_ms <= cfg.ttft_slo_ms else max(0.0, cfg.ttft_slo_ms / ttft_ms - 0.35)
        tpot_ok = 1.0 if tpot_ms <= cfg.tpot_slo_ms else max(0.0, cfg.tpot_slo_ms / tpot_ms - 0.35)
        good_frac = min(1.0, ttft_ok * tpot_ok)

        phase_total_reqs[tick.phase] = phase_total_reqs.get(tick.phase, 0.0) + tick.arrival_rps
        phase_good_reqs[tick.phase] = phase_good_reqs.get(tick.phase, 0.0) + tick.arrival_rps * good_frac

    tot_reqs = sum(phase_total_reqs.values())
    tot_good = sum(phase_good_reqs.values())

    def _phase_pct(name: str) -> float:
        return 100.0 * phase_good_reqs.get(name, 0.0) / max(1e-9, phase_total_reqs.get(name, 1.0))

    return PolicyMetrics(
        policy=policy_name,
        overall_slo_goodput_pct=100.0 * tot_good / max(1e-9, tot_reqs),
        rag_slo_goodput_pct=_phase_pct("rag_prefill"),
        reasoning_slo_goodput_pct=_phase_pct("reasoning_decode"),
        noisy_slo_goodput_pct=_phase_pct("noisy_mixed"),
        p95_ttft_ms=float(np.percentile(ttft_samples, 95)),
        p95_tpot_ms=float(np.percentile(tpot_samples, 95)),
        num_rebalances=num_rebalances,
        total_gpus_migrated=total_gpus_migrated,
        kv_drain_gpu_seconds=kv_drain_gpu_seconds,
        mean_prefill_gpus=float(np.mean(p_gpu_history)),
    )


def _simulate_colocated_serving(
    trace: list[TickWorkload],
    cfg: ClusterConfig,
) -> PolicyMetrics:
    """Simulate colocated serving where all 16 GPUs run both prefill and decode.

    Avoids pool mismatch and KV migration, but long RAG prefills (8K tokens) inject
    prefill-decode compute interference that stalls in-flight decode TPOT past 35 ms.
    """
    q_total_gpu_s = 0.0
    ttft_samples: list[float] = []
    tpot_samples: list[float] = []
    phase_good_reqs: dict[str, float] = {}
    phase_total_reqs: dict[str, float] = {}

    for tick in trace:
        req_p_gpus = tick.prefill_tok_demand / cfg.prefill_tok_per_s_per_gpu
        req_d_gpus = tick.decode_tok_demand / cfg.decode_tok_per_s_per_gpu
        total_req_gpus = req_p_gpus + req_d_gpus

        q_total_gpu_s = min(q_total_gpu_s + total_req_gpus * cfg.dt_s, cfg.n_gpus * 6.0)
        served_gpu_s = min(q_total_gpu_s, float(cfg.n_gpus) * cfg.dt_s)
        q_total_gpu_s -= served_gpu_s

        util = (total_req_gpus + q_total_gpu_s) / float(cfg.n_gpus)
        prefill_share = req_p_gpus / max(1e-9, total_req_gpus)

        # TTFT benefits from all 16 GPUs available for prefill, slight queue wait
        base_ttft_ms = 1000.0 * (tick.prompt_len / cfg.prefill_tok_per_s_per_gpu)
        ttft_ms = base_ttft_ms * (1.0 + 0.4 * max(0.0, util - 0.7)) + 1000.0 * (q_total_gpu_s / cfg.n_gpus)

        # Prefill-Decode interference: long prompts stall decode iterations proportional to
        # prefill compute share and prompt length (chunked prefill cannot eliminate SM contention)
        interf_ms = 24.0 * prefill_share * min(1.5, tick.prompt_len / 4096.0)
        tpot_ms = cfg.base_tpot_ms * (1.0 + 0.45 * min(1.5, util) ** 2) + interf_ms

        ttft_samples.append(ttft_ms)
        tpot_samples.append(tpot_ms)

        ttft_ok = 1.0 if ttft_ms <= cfg.ttft_slo_ms else max(0.0, cfg.ttft_slo_ms / ttft_ms - 0.35)
        tpot_ok = 1.0 if tpot_ms <= cfg.tpot_slo_ms else max(0.0, cfg.tpot_slo_ms / tpot_ms - 0.35)
        good_frac = min(1.0, ttft_ok * tpot_ok)

        phase_total_reqs[tick.phase] = phase_total_reqs.get(tick.phase, 0.0) + tick.arrival_rps
        phase_good_reqs[tick.phase] = phase_good_reqs.get(tick.phase, 0.0) + tick.arrival_rps * good_frac

    tot_reqs = sum(phase_total_reqs.values())
    tot_good = sum(phase_good_reqs.values())

    def _phase_pct(name: str) -> float:
        return 100.0 * phase_good_reqs.get(name, 0.0) / max(1e-9, phase_total_reqs.get(name, 1.0))

    return PolicyMetrics(
        policy="colocated_serving",
        overall_slo_goodput_pct=100.0 * tot_good / max(1e-9, tot_reqs),
        rag_slo_goodput_pct=_phase_pct("rag_prefill"),
        reasoning_slo_goodput_pct=_phase_pct("reasoning_decode"),
        noisy_slo_goodput_pct=_phase_pct("noisy_mixed"),
        p95_ttft_ms=float(np.percentile(ttft_samples, 95)),
        p95_tpot_ms=float(np.percentile(tpot_samples, 95)),
        num_rebalances=0,
        total_gpus_migrated=0,
        kv_drain_gpu_seconds=0.0,
        mean_prefill_gpus=float(cfg.n_gpus),
    )


def run_all_policies(seed: int = 42, cfg: ClusterConfig | None = None) -> dict[str, PolicyMetrics]:
    """Run all 4 serving policies on the identical deterministic 600s multi-regime trace."""
    c = cfg or ClusterConfig()
    trace = generate_workload_trace(total_s=600, seed=seed)

    dynpd = _simulate_disaggregated_policy(
        policy_name="dynpd_autoscale",
        trace=trace,
        cfg=c,
        init_p=8,
        enable_autoscale=True,
        hysteresis_band=2,
        cooldown_s=40.0,
        ewma_alpha=0.25,
        amortize_horizon_s=60.0,
        use_amortization_gate=True,
    )
    static_1_3 = _simulate_disaggregated_policy(
        policy_name="static_1_3_pd",
        trace=trace,
        cfg=c,
        init_p=4,
        enable_autoscale=False,
    )
    colocated = _simulate_colocated_serving(trace=trace, cfg=c)
    zero_hyst = _simulate_disaggregated_policy(
        policy_name="naive_zero_hysteresis",
        trace=trace,
        cfg=c,
        init_p=8,
        enable_autoscale=True,
        hysteresis_band=1,
        cooldown_s=0.0,
        ewma_alpha=1.0,
        use_amortization_gate=False,
    )

    return {
        "dynpd_autoscale": dynpd,
        "static_1_3_pd": static_1_3,
        "colocated_serving": colocated,
        "naive_zero_hysteresis": zero_hyst,
    }


if __name__ == "__main__":
    results = run_all_policies(seed=42)
    header = (
        f"{'Policy':<24} {'Overall%':>8} {'RAG%':>7} {'Reas%':>7} {'Noisy%':>7} "
        f"{'p95TTFT':>8} {'p95TPOT':>8} {'Reb':>4} {'Mig':>4} {'Drain(s)':>9}"
    )
    print(header)
    print("-" * len(header))
    for m in results.values():
        print(
            f"{m.policy:<24} {m.overall_slo_goodput_pct:>7.1f}% {m.rag_slo_goodput_pct:>6.1f}% "
            f"{m.reasoning_slo_goodput_pct:>6.1f}% {m.noisy_slo_goodput_pct:>6.1f}% "
            f"{m.p95_ttft_ms:>7.1f}ms {m.p95_tpot_ms:>7.1f}ms "
            f"{m.num_rebalances:>4d} {m.total_gpus_migrated:>4d} {m.kv_drain_gpu_seconds:>8.1f}s"
        )
