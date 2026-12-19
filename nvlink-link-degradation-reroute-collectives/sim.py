"""Deterministic collective network simulator for `DegradeRoute-Coll`.

Compares four collective execution strategies under partial NVLink/IB lane degradation
(1 or 2 of 8 parallel rings/rails degraded to 50% capacity):
  1. Uniform Ring AllReduce: equal `M / R` chunks across all `R = 8` channels (straggler collapse).
  2. DegradeRoute-Coll: bandwidth-weighted multi-ring/multi-tree chunking (`f_i = BW_i / sum BW_j`)
     achieving max-flow min-cut fabric capacity without aborting the job.
  3. Naive Single-Bypass: zeros degraded channel(s) and shifts load onto 1 healthy neighbor.
  4. Abort-and-Restart: aborts training, swaps spare node, reloads checkpoint (`T_restart = 300s`).

Evaluated across both:
  - 8-GPU NVSwitch Node (`N = 8`, `R = 8` logical rings, `900 GB/s` nominal per GPU = `112.5 GB/s` per channel)
  - 512-GPU IB Pod (`N = 512`, `64` nodes × `8` GPUs/node, `R = 8` IB rails at `50 GB/s` per rail = `400 GB/s` node aggregate)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

DEFAULT_SEED = 20261218


@dataclass(frozen=True)
class FabricTopology:
    name: str
    num_gpus: int
    num_channels: int           # Parallel rings/rails R = 8
    bw_per_channel_gbps: float  # Healthy bandwidth per channel (GB/s)
    alpha_us: float             # Collective synchronization/latency floor (us)
    msg_mb: float               # AllReduce bucket size (MB)
    compute_step_ms: float      # Non-overlapping compute time per training step (ms)
    comm_buckets_per_step: int  # Number of AllReduce buckets per step
    restart_downtime_s: float   # Abort + spare swap + checkpoint reload time (s)

    @property
    def ring_factor(self) -> float:
        return 2.0 * (self.num_gpus - 1) / float(self.num_gpus)


NVSWITCH_8GPU = FabricTopology(
    name="8-GPU NVSwitch Node",
    num_gpus=8,
    num_channels=8,
    bw_per_channel_gbps=112.5,  # 8 * 112.5 = 900 GB/s total per GPU
    alpha_us=12.0,
    msg_mb=512.0,
    compute_step_ms=45.0,
    comm_buckets_per_step=4,
    restart_downtime_s=180.0,
)

IB_POD_512GPU = FabricTopology(
    name="512-GPU IB Pod",
    num_gpus=512,
    num_channels=8,
    bw_per_channel_gbps=50.0,   # 8 IB NDR rails * 50 GB/s = 400 GB/s per node
    alpha_us=120.0,
    msg_mb=512.0,
    compute_step_ms=140.0,
    comm_buckets_per_step=4,
    restart_downtime_s=300.0,
)


def _channel_bandwidths(topo: FabricTopology, n_degraded: int, degrade_ratio: float = 0.5) -> np.ndarray:
    bws = np.full(topo.num_channels, topo.bw_per_channel_gbps, dtype=np.float64)
    if n_degraded > 0:
        bws[:n_degraded] *= degrade_ratio
    return bws


def _allreduce_time_ms(topo: FabricTopology, chunk_fracs: np.ndarray, bws_gbps: np.ndarray) -> float:
    """Exact per-channel AllReduce time (ms), barrier-synchronized across all active channels."""
    assert abs(float(np.sum(chunk_fracs)) - 1.0) < 1e-12, "Chunk fractions must conserve traffic"
    total_bytes = topo.msg_mb * 1e6
    times_ms = []
    for f, bw in zip(chunk_fracs, bws_gbps):
        if f <= 0.0:
            continue
        vol_bytes = topo.ring_factor * total_bytes * float(f)
        t_ms = (vol_bytes / (float(bw) * 1e9)) * 1e3 + (topo.alpha_us * 1e-3)
        times_ms.append(t_ms)
    return float(max(times_ms))


def simulate_topology(
    topo: FabricTopology,
    n_degraded: int,
    degrade_ratio: float = 0.5,
    reroute_overhead_pct: float = 0.5,
) -> dict[str, Any]:
    """Simulate Healthy, Uniform Ring, DegradeRoute-Coll, Naive Single-Bypass, and Restart crossover."""
    r = topo.num_channels
    bws_healthy = _channel_bandwidths(topo, 0)
    bws_deg = _channel_bandwidths(topo, n_degraded, degrade_ratio)

    # 0. Healthy baseline
    f_unif = np.full(r, 1.0 / r, dtype=np.float64)
    t_healthy_ms = _allreduce_time_ms(topo, f_unif, bws_healthy)

    # 1. Uniform Ring AllReduce under degradation
    t_uniform_ms = _allreduce_time_ms(topo, f_unif, bws_deg)

    # 2. DegradeRoute-Coll (bandwidth-weighted proportional allocation + small control/gather overhead)
    f_weighted = bws_deg / np.sum(bws_deg)
    t_degraderoute_raw_ms = _allreduce_time_ms(topo, f_weighted, bws_deg)
    t_degraderoute_ms = t_degraderoute_raw_ms * (1.0 + reroute_overhead_pct / 100.0)

    # 3. Naive Single-Bypass (zeros degraded channels and dumps all their load onto channel `n_degraded`)
    f_bypass = np.full(r, 1.0 / r, dtype=np.float64)
    if n_degraded > 0:
        f_bypass[:n_degraded] = 0.0
        f_bypass[n_degraded] += n_degraded / float(r)
    t_bypass_ms = _allreduce_time_ms(topo, f_bypass, bws_deg)

    # Effective fabric throughput recovery (%) relative to healthy peak
    healthy_bw_total = float(np.sum(bws_healthy))
    mincut_bw_total = float(np.sum(bws_deg))
    theoretical_recovery_pct = 100.0 * mincut_bw_total / healthy_bw_total
    uniform_eff_pct = 100.0 * (t_healthy_ms / t_uniform_ms)
    degraderoute_eff_pct = 100.0 * (t_healthy_ms / t_degraderoute_ms)
    bypass_eff_pct = 100.0 * (t_healthy_ms / t_bypass_ms)

    # Step-level time & Abort-and-Restart crossover (steps until restart pays off)
    step_healthy_ms = topo.compute_step_ms + topo.comm_buckets_per_step * t_healthy_ms
    step_uniform_ms = topo.compute_step_ms + topo.comm_buckets_per_step * t_uniform_ms
    step_dr_ms = topo.compute_step_ms + topo.comm_buckets_per_step * t_degraderoute_ms

    delta_uniform_s = max(1e-9, (step_uniform_ms - step_healthy_ms) * 1e-3)
    delta_dr_s = max(1e-9, (step_dr_ms - step_healthy_ms) * 1e-3)
    crossover_steps_uniform = topo.restart_downtime_s / delta_uniform_s
    crossover_steps_dr = topo.restart_downtime_s / delta_dr_s

    return {
        "topology": topo.name,
        "num_gpus": topo.num_gpus,
        "n_degraded": n_degraded,
        "healthy_ms": t_healthy_ms,
        "uniform_ms": t_uniform_ms,
        "degraderoute_ms": t_degraderoute_ms,
        "naive_bypass_ms": t_bypass_ms,
        "theoretical_mincut_pct": theoretical_recovery_pct,
        "uniform_eff_pct": uniform_eff_pct,
        "degraderoute_eff_pct": degraderoute_eff_pct,
        "naive_bypass_eff_pct": bypass_eff_pct,
        "speedup_vs_uniform": t_uniform_ms / t_degraderoute_ms,
        "speedup_vs_bypass": t_bypass_ms / t_degraderoute_ms,
        "step_slowdown_uniform_pct": 100.0 * (step_uniform_ms / step_healthy_ms - 1.0),
        "step_slowdown_dr_pct": 100.0 * (step_dr_ms / step_healthy_ms - 1.0),
        "crossover_steps_uniform": crossover_steps_uniform,
        "crossover_steps_dr": crossover_steps_dr,
        "horizon_extension_x": crossover_steps_dr / crossover_steps_uniform,
    }


def run_all_scenarios() -> list[dict[str, Any]]:
    rows = []
    for topo in [NVSWITCH_8GPU, IB_POD_512GPU]:
        for d in [1, 2]:
            rows.append(simulate_topology(topo, n_degraded=d))
    return rows


def probe_graveyard_failures() -> dict[str, Any]:
    """Quantitatively measure all 4 graveyard failure modes."""
    nv_1 = simulate_topology(NVSWITCH_8GPU, n_degraded=1)
    ib_1 = simulate_topology(IB_POD_512GPU, n_degraded=1)
    ib_2 = simulate_topology(IB_POD_512GPU, n_degraded=2)

    # G3: Immediate Abort-and-Restart when only 500 steps remain before planned checkpoint
    rem_steps = 500
    restart_waste_s = IB_POD_512GPU.restart_downtime_s
    dr_500_penalty_s = rem_steps * (IB_POD_512GPU.restart_downtime_s / ib_1["crossover_steps_dr"])

    # G4: Ignoring severe multi-rail collapse (6 of 8 rails degraded to 10% -> should abort & restart!)
    ib_severe = simulate_topology(IB_POD_512GPU, n_degraded=6, degrade_ratio=0.1)

    return {
        "G1_uniform_ring_straggler_collapse": {
            "topology": IB_POD_512GPU.name,
            "n_degraded": 1,
            "uniform_eff_pct": ib_1["uniform_eff_pct"],
            "degraderoute_eff_pct": ib_1["degraderoute_eff_pct"],
            "speedup_dr_vs_uniform": ib_1["speedup_vs_uniform"],
            "nvswitch_speedup_dr_vs_uniform": nv_1["speedup_vs_uniform"],
        },
        "G2_naive_single_bypass_saturation": {
            "topology": IB_POD_512GPU.name,
            "d1_bypass_eff_pct": ib_1["naive_bypass_eff_pct"],
            "d2_bypass_eff_pct": ib_2["naive_bypass_eff_pct"],
            "d2_uniform_eff_pct": ib_2["uniform_eff_pct"],
            "d2_speedup_dr_vs_bypass": ib_2["speedup_vs_bypass"],
        },
        "G3_blind_abort_and_restart_short_horizon": {
            "topology": IB_POD_512GPU.name,
            "remaining_steps": rem_steps,
            "restart_downtime_s": restart_waste_s,
            "degraderoute_penalty_s": dr_500_penalty_s,
            "wasted_time_ratio_x": restart_waste_s / dr_500_penalty_s,
            "crossover_steps_dr": ib_1["crossover_steps_dr"],
        },
        "G4_degraded_continue_under_severe_collapse": {
            "topology": IB_POD_512GPU.name,
            "n_degraded": 6,
            "degrade_ratio": 0.1,
            "degraderoute_eff_pct": ib_severe["degraderoute_eff_pct"],
            "crossover_steps_dr": ib_severe["crossover_steps_dr"],
            "should_restart_for_50000_steps": ib_severe["crossover_steps_dr"] < 50000.0,
        },
    }


if __name__ == "__main__":
    rows = run_all_scenarios()
    print(f"{'Topology':<20} {'d':>2} {'Hlth(ms)':>9} {'Unif(ms)':>9} {'DR(ms)':>9} {'Byp(ms)':>9} {'DR-Eff%':>8} {'vsUnif':>7} {'CrossDR':>8}")
    for r in rows:
        print(
            f"{r['topology']:<20} {r['n_degraded']:2d} {r['healthy_ms']:9.3f} {r['uniform_ms']:9.3f} "
            f"{r['degraderoute_ms']:9.3f} {r['naive_bypass_ms']:9.3f} {r['degraderoute_eff_pct']:7.2f}% "
            f"{r['speedup_vs_uniform']:6.2f}x {r['crossover_steps_dr']:8.0f}"
        )
