"""Cloud Spot GPU pricing, Young-Daly/Weibull checkpoint intervals, and correlated
regional preemption storm generator for `spot-preemptible-elastic-train`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import math
import numpy as np


@dataclass(frozen=True)
class ClusterPricingConfig:
    """64-node (512x H100) LLM training cluster pricing & checkpointing geometry."""

    num_nodes: int = 64
    on_demand_node_hr_usd: float = 32.0   # 8xH100 node On-Demand ($/node-hr)
    spot_discount: float = 0.70           # 70% discount (within 60%-75% range)
    step_time_full_cluster_s: float = 12.0  # 12s per global step at N=64 -> 300 steps/hr
    grace_period_s: float = 30.0          # Cloud 30s Spot preemption warning window
    p2p_flush_time_s: float = 7.5         # Async RDMA/IB P2P flush to anchor pool (< 30s)
    s3_ckpt_dump_s: float = 48.0          # Cold S3/GCS checkpoint write (> 30s grace)
    s3_cold_reload_s: float = 180.0       # Cold object-store reload + NCCL init
    p2p_elastic_rejoin_s: float = 18.0    # Fast elastic rendezvous + P2P sync from anchors
    spot_replacement_s: float = 900.0     # Mean replacement time for evicted Spot nodes
    horizon_s: int = 86400                # 24-hour training trace (in seconds)
    tick_s: int = 60                      # 1-minute discrete-event resolution (1440 ticks)

    @property
    def spot_node_hr_usd(self) -> float:
        return self.on_demand_node_hr_usd * (1.0 - self.spot_discount)

    @property
    def on_demand_cluster_hr_usd(self) -> float:
        return self.num_nodes * self.on_demand_node_hr_usd

    def hybrid_cluster_hr_usd(self, num_anchors: int, alive_spot: int) -> float:
        """Exact instantaneous hourly burn rate ($/hr) for active anchors + active Spot."""
        return num_anchors * self.on_demand_node_hr_usd + alive_spot * self.spot_node_hr_usd


def young_daly_optimal_interval_s(mtbf_s: float, ckpt_dump_s: float) -> float:
    """Optimal Young-Daly checkpoint interval tau* = sqrt(2 * delta * MTBF) - delta."""
    if mtbf_s <= 0.0 or ckpt_dump_s <= 0.0:
        return 3600.0
    raw = math.sqrt(2.0 * ckpt_dump_s * mtbf_s) - ckpt_dump_s
    return max(2.0 * ckpt_dump_s, raw)


def weibull_optimal_interval_s(
    scale_s: float, shape_k: float, ckpt_dump_s: float
) -> float:
    """Weibull-adjusted checkpoint interval for bursty/correlated storms.

    For Weibull(scale, k), mean inter-failure time is scale * Gamma(1 + 1/k).
    Heavy-tailed/bursty storms (k < 1) shorten the effective optimal interval
    by factor k^(0.5) to protect against clustered follow-on evictions.
    """
    mean_ttf = scale_s * math.gamma(1.0 + 1.0 / max(0.25, shape_k))
    base = young_daly_optimal_interval_s(mean_ttf, ckpt_dump_s)
    burst_factor = min(1.0, math.sqrt(max(0.25, shape_k)))
    return max(2.0 * ckpt_dump_s, base * burst_factor)


@dataclass
class PreemptionStormTrace:
    """Deterministic 24-hour Spot preemption trace with correlated regional storms."""

    num_nodes: int
    num_ticks: int
    tick_s: int
    # alive_spot_mask[tick, node] == True if node is alive when run as Spot
    alive_spot_mask: np.ndarray        # bool [num_ticks, num_nodes]
    preempt_event_mask: np.ndarray     # bool [num_ticks, num_nodes] (newly preempted this tick)
    storm_ticks: np.ndarray            # bool [num_ticks] (correlated storm occurred)
    storm_evict_frac: np.ndarray       # float [num_ticks] (fraction of Spot evicted in storm)
    node_hazard_per_hr: float
    storm_rate_per_hr: float
    seed: int


def generate_preemption_trace(
    cfg: ClusterPricingConfig,
    node_hazard_per_hr: float = 0.055,
    storm_rate_per_hr: float = 0.25,
    storm_min_frac: float = 0.45,
    storm_max_frac: float = 1.00,
    guarantee_full_storm: bool = True,
    seed: int = 42,
) -> PreemptionStormTrace:
    """Generate a deterministic 24-hour Spot preemption trace.

    Combines:
    - Independent per-node Spot preemptions at Poisson hazard `node_hazard_per_hr`.
    - Correlated regional preemption storms arriving at `storm_rate_per_hr` (e.g. 6/day),
      each evicting `storm_min_frac..storm_max_frac` of the Spot pool simultaneously.
    - Replacement nodes rejoin after `spot_replacement_s` (4 ticks = 4 min).
    """
    rng = np.random.default_rng(seed + int(round(node_hazard_per_hr * 100000)))
    num_ticks = cfg.horizon_s // cfg.tick_s
    replace_ticks = max(1, int(round(cfg.spot_replacement_s / cfg.tick_s)))

    alive = np.ones((num_ticks, cfg.num_nodes), dtype=bool)
    preempted = np.zeros((num_ticks, cfg.num_nodes), dtype=bool)
    storm_ticks = np.zeros(num_ticks, dtype=bool)
    storm_fracs = np.zeros(num_ticks, dtype=np.float64)

    # Countdown ticks until each evicted node is replaced (0 = alive)
    down_rem = np.zeros(cfg.num_nodes, dtype=int)
    p_node_tick = 1.0 - math.exp(-node_hazard_per_hr * (cfg.tick_s / 3600.0))
    p_storm_tick = 1.0 - math.exp(-storm_rate_per_hr * (cfg.tick_s / 3600.0))

    # Deterministic full regional storm slot (hour 12) when guarantee_full_storm=True
    full_storm_tick = num_ticks // 2 if guarantee_full_storm and storm_max_frac >= 0.999 else -1

    for t in range(num_ticks):
        # Advance replacements from previous evictions
        down_rem = np.maximum(0, down_rem - 1)
        currently_up = down_rem == 0

        # 1. Independent per-node Spot preemptions
        indep_hits = currently_up & (rng.random(cfg.num_nodes) < p_node_tick)

        # 2. Correlated regional preemption storm
        storm_hits = np.zeros(cfg.num_nodes, dtype=bool)
        if t == full_storm_tick:
            storm_ticks[t] = True
            frac = 1.0
            storm_fracs[t] = frac
            storm_hits = currently_up.copy()
        elif storm_rate_per_hr > 0.0 and rng.random() < p_storm_tick:
            storm_ticks[t] = True
            frac = float(rng.uniform(storm_min_frac, storm_max_frac))
            storm_fracs[t] = frac
            up_idx = np.flatnonzero(currently_up)
            n_evict = int(round(len(up_idx) * frac))
            if n_evict > 0:
                chosen = rng.choice(up_idx, size=min(n_evict, len(up_idx)), replace=False)
                storm_hits[chosen] = True

        new_evicts = indep_hits | storm_hits
        preempted[t] = new_evicts
        down_rem[new_evicts] = replace_ticks
        alive[t] = down_rem == 0

    return PreemptionStormTrace(
        num_nodes=cfg.num_nodes,
        num_ticks=num_ticks,
        tick_s=cfg.tick_s,
        alive_spot_mask=alive,
        preempt_event_mask=preempted,
        storm_ticks=storm_ticks,
        storm_evict_frac=storm_fracs,
        node_hazard_per_hr=node_hazard_per_hr,
        storm_rate_per_hr=storm_rate_per_hr,
        seed=seed,
    )
