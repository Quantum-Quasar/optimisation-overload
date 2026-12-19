"""Simulation harness and benchmark runner for moe-dynamic-capacity-elastic-ep."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from cluster_model import (
    ClusterConfig,
    ideal_uniform_step_ms,
    peak_hbm_gb,
    step_latency_ms,
)
from policies import (
    BaseEPPolicy,
    ElasticEPShadowMigPolicy,
    OverprovC2PadPolicy,
    StaticC1DropPolicy,
    StaticEPLBPolicy,
    make_unbounded_replica_policy,
    make_zero_hysteresis_policy,
)
from workloads import (
    WorkloadStep,
    generate_domain_shift_trace,
    generate_noisy_oscillation_trace,
    generate_zipf_burst_trace,
    generate_zipf_sweep_step,
)


@dataclass(frozen=True)
class SimulationResult:
    policy_name: str
    num_gpus: int
    num_steps: int
    conservation_error: int
    drop_rate: float
    fallback_rate: float
    mean_imbalance: float
    p99_imbalance: float
    peak_imbalance: float
    mean_step_ms: float
    p99_step_ms: float
    total_time_ms: float
    ideal_step_ms: float
    effective_mfu_pct: float
    quality_loss_delta: float
    total_migrations: int
    total_thrashing_events: int
    max_shadow_slots_gpu: int
    peak_hbm_gb: float
    hbm_oom: bool


def run_trace(cfg: ClusterConfig, policy: BaseEPPolicy, trace: list[WorkloadStep]) -> SimulationResult:
    """Execute a policy deterministically over a workload trace and aggregate metrics."""
    policy.reset()
    ideal_ms = ideal_uniform_step_ms(cfg)
    total_assign_per_step = cfg.total_token_assignments

    conservation_err = 0
    total_tokens = 0
    total_dropped = 0
    total_fallback = 0
    imbalances: list[float] = []
    latencies: list[float] = []
    total_migrations = 0
    total_thrash = 0
    max_shadow_slots = 0

    for wstep in trace:
        out = policy.step(wstep.step_idx, wstep.expert_loads)
        accounted = out.routed_primary + out.routed_shadow + out.routed_dense_fallback + out.dropped
        conservation_err += abs(accounted - total_assign_per_step)
        total_tokens += total_assign_per_step
        total_dropped += out.dropped
        total_fallback += out.routed_dense_fallback
        imbalances.append(out.gpu_imbalance)
        total_migrations += out.migrations_this_step
        total_thrash += out.thrashing_events_this_step
        if out.active_shadow_slots_max_gpu > max_shadow_slots:
            max_shadow_slots = out.active_shadow_slots_max_gpu

        lat = step_latency_ms(
            max_gpu_routed=out.max_gpu_routed,
            max_gpu_fallback=out.max_gpu_fallback,
            cfg=cfg,
            padded_capacity_factor=out.padded_capacity_factor,
            migration_overhead_ms=out.migration_overhead_ms,
        )
        latencies.append(lat)

    drop_rate = total_dropped / max(1, total_tokens)
    fallback_rate = total_fallback / max(1, total_tokens)
    mean_lat = float(np.mean(latencies))
    p99_lat = float(np.percentile(latencies, 99))
    total_lat = float(np.sum(latencies))
    # Effective MFU relative to ideal uniform H100 MoE step (~54% peak FP8 MFU)
    eff_mfu = 54.0 * (ideal_ms / mean_lat) * (1.0 - drop_rate)
    qual_delta = (
        cfg.drop_quality_penalty * drop_rate
        + cfg.dense_fallback_quality_penalty * fallback_rate
    )
    hbm_gb = peak_hbm_gb(max_shadow_slots, cfg)
    return SimulationResult(
        policy_name=policy.name,
        num_gpus=cfg.num_gpus,
        num_steps=len(trace),
        conservation_error=conservation_err,
        drop_rate=drop_rate,
        fallback_rate=fallback_rate,
        mean_imbalance=float(np.mean(imbalances)),
        p99_imbalance=float(np.percentile(imbalances, 99)),
        peak_imbalance=float(np.max(imbalances)),
        mean_step_ms=mean_lat,
        p99_step_ms=p99_lat,
        total_time_ms=total_lat,
        ideal_step_ms=ideal_ms,
        effective_mfu_pct=eff_mfu,
        quality_loss_delta=qual_delta,
        total_migrations=total_migrations,
        total_thrashing_events=total_thrash,
        max_shadow_slots_gpu=max_shadow_slots,
        peak_hbm_gb=hbm_gb,
        hbm_oom=hbm_gb > cfg.hbm_cap_gb,
    )


def run_benchmark_suite(seed: int = 42) -> dict[str, dict[str, SimulationResult]]:
    """Run the full 64-256 GPU benchmark matrix across all policies and graveyard stress tests."""
    results: dict[str, dict[str, SimulationResult]] = {}

    # 1. Domain Shift (Uniform -> Code -> Math -> Multilingual) across 64, 128, 256 GPUs
    for gpus in (64, 128, 256):
        cfg = ClusterConfig(num_gpus=gpus)
        trace = generate_domain_shift_trace(cfg, steps_per_phase=18, seed=seed)
        policies = [
            StaticC1DropPolicy(cfg),
            OverprovC2PadPolicy(cfg),
            StaticEPLBPolicy(cfg, rebalance_interval=25),
            ElasticEPShadowMigPolicy(cfg),
        ]
        results[f"domain_shift_{gpus}gpu"] = {p.name: run_trace(cfg, p, trace) for p in policies}

    # 2. Sudden Zipfian Burst (s=0.0 -> 1.6) on 64 GPUs (including Unbounded HBM OOM ablation)
    cfg64 = ClusterConfig(num_gpus=64)
    zipf_trace = generate_zipf_burst_trace(cfg64, s_start=0.0, s_burst=1.6, warmup_steps=10, burst_steps=30, seed=seed)
    zipf_policies = [
        StaticC1DropPolicy(cfg64),
        OverprovC2PadPolicy(cfg64),
        StaticEPLBPolicy(cfg64, rebalance_interval=25),
        ElasticEPShadowMigPolicy(cfg64),
        make_unbounded_replica_policy(cfg64),
    ]
    results["zipf_burst_64gpu"] = {p.name: run_trace(cfg64, p, zipf_trace) for p in zipf_policies}

    # 3. Noisy Oscillation Stress Test (Zero-Hysteresis Thrashing Graveyard)
    noisy_trace = generate_noisy_oscillation_trace(cfg64, num_steps=48, seed=seed)
    noisy_policies = [
        StaticEPLBPolicy(cfg64, rebalance_interval=25),
        ElasticEPShadowMigPolicy(cfg64),
        make_zero_hysteresis_policy(cfg64),
    ]
    results["noisy_oscillation_64gpu"] = {p.name: run_trace(cfg64, p, noisy_trace) for p in noisy_policies}

    # 4. Zipfian Sweep (s in 0.0, 0.8, 1.2, 1.6) to pinpoint Static C=1.0 drop cliff
    for s in (0.0, 0.8, 1.2, 1.6):
        sw_trace = generate_zipf_sweep_step(cfg64, s=s, seed=seed)
        sw_policies = [
            StaticC1DropPolicy(cfg64),
            OverprovC2PadPolicy(cfg64),
            ElasticEPShadowMigPolicy(cfg64),
        ]
        results[f"zipf_sweep_s{s:.1f}"] = {p.name: run_trace(cfg64, p, sw_trace) for p in sw_policies}

    return results
