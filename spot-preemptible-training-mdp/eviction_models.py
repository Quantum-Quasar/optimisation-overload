"""Correlated cloud spot eviction models, checkpoint I/O physics, and analytical bounds.

Models realistic cloud spot/preemptible GPU clusters (64 nodes x 8 H100 = 512 GPUs):
  - Self-exciting Hawkes process for bursty eviction cascades per Availability Zone (AZ).
  - Correlated regional/AZ capacity reclamation waves (80% simultaneous AZ eviction with
    40-minute regional spot capacity drought).
  - 30s-120s cloud preemption warning window (GCP/Azure 30s, AWS 120s).
  - Synchronous PFS vs. 30s-notice Async Cross-AZ Peer-Drain (with exact receiver fan-in physics).
  - Analytical survival probabilities (elastic vs. static fixed-rank) and multi-AZ variance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass(frozen=True)
class ClusterConfig:
    """Hardware, pricing, and cloud preemption configuration (8xH100 cloud spot nodes)."""

    n_nodes: int = 64                   # 64 nodes x 8 GPUs = 512 H100 GPUs
    gpus_per_node: int = 8
    n_azs: int = 4                      # Availability Zones
    n_min_frac: float = 0.50            # Minimum elastic world-size fraction (32/64 nodes)
    p_ondemand_gpu_hr: float = 3.50     # $/GPU-hr On-Demand
    spot_discount: float = 0.70         # 70% cheaper => $1.05/GPU-hr (3.33x cheaper)
    notice_window_s: float = 30.0       # Cloud preemption notice (GCP/Azure = 30s)
    step_time_s: float = 4.0            # Training step wall time
    shard_gb_per_node: float = 160.0    # Deduplicated FSDP/ZeRO-3 AdamW shard/node (20GB/GPU x 8)
    pfs_agg_bw_gbps: float = 50.0       # Shared Lustre/FSx PFS aggregate write BW (GB/s)
    pcie_d2h_bw_gbps: float = 80.0      # Node aggregate PCIe Gen5 D2H staging BW (GB/s)
    rdma_drain_bw_gbps: float = 16.0    # Node aggregate cross-AZ EFA/RDMA drain BW (GB/s)
    commit_overhead_s: float = 1.5      # Metadata commit / barrier latency (s)
    elastic_rebind_s: float = 12.0      # In-situ NCCL communicator rebind latency (s)
    cold_restart_s: float = 300.0       # Static reprovision + cold NCCL init + PFS load (s)
    reprovision_delay_s: float = 480.0  # Mean isolated spot replacement time (8 min)
    wave_drought_s: float = 2400.0      # Regional AZ spot capacity drought after wave (40 min)
    target_useful_node_hrs: float = 120.0 * 64.0   # 7,680 useful node-hours (120h @ 64 nodes)
    deadline_hrs: float = 132.0         # 10% wall-clock slack SLA (132h deadline)

    @property
    def p_spot_gpu_hr(self) -> float:
        return self.p_ondemand_gpu_hr * (1.0 - self.spot_discount)

    @property
    def p_ondemand_node_hr(self) -> float:
        return self.p_ondemand_gpu_hr * self.gpus_per_node

    @property
    def p_spot_node_hr(self) -> float:
        return self.p_spot_gpu_hr * self.gpus_per_node

    @property
    def n_min_nodes(self) -> int:
        return max(1, int(math.ceil(self.n_nodes * self.n_min_frac)))


@dataclass(frozen=True)
class EvictionWaveParams:
    """Parameters for correlated Hawkes + Weibull AZ-wave preemption process."""

    # Per-AZ baseline Hawkes rate (events/hour)
    hawkes_mu_per_hr: float = 0.28
    # Hawkes self-excitation branching ratio eta in [0, 1)
    hawkes_branching_eta: float = 0.72
    # Hawkes exponential decay rate gamma (1/hour); 1/120s = 30/hr
    hawkes_decay_per_hr: float = 30.0
    # Correlated AZ capacity-reclamation wave arrival rate per AZ (waves/hour)
    az_wave_rate_per_hr: float = 0.10
    # Fraction of spot nodes in the struck AZ evicted simultaneously in a wave
    az_wave_evict_frac: float = 0.80
    # Cross-AZ spillover probability when a wave hits one AZ
    cross_az_corr: float = 0.05
    # Unannounced hard-failure rate (no 30s notice) per node-hour (50,000h GPU MTBF)
    unannounced_fail_per_node_hr: float = 8.0 / 50000.0
    # Weibull shape parameter for wave inter-arrival clustering (<1 bursty, 1 Poisson, >1 wearout)
    weibull_beta: float = 0.75


def sync_pfs_checkpoint_time_s(
    n_evicting_nodes: int,
    cfg: ClusterConfig,
) -> float:
    """Compute synchronous PFS dump latency under concurrent node flush contention.

    Shared PFS suffers log2 metadata/lock contention when >= 4 nodes flush simultaneously.
    """
    n_eff = max(1, n_evicting_nodes)
    total_gb = n_eff * cfg.shard_gb_per_node
    contention = 1.0 + 0.22 * max(0.0, math.log2(max(1.0, float(n_eff))) - 1.5)
    eff_bw = cfg.pfs_agg_bw_gbps / contention
    return (total_gb / eff_bw) + 3.5 * contention


def async_peer_drain_time_s(
    cfg: ClusterConfig,
    cross_az: bool = True,
    n_evicting: int = 1,
    n_surviving: int = 63,
) -> float:
    """Compute 30s-notice async peer-drain latency (D2H CoW + peer RDMA + commit).

    Models exact receiver NIC fan-in: if `n_evicting > n_surviving` (e.g., an 80%
    simultaneous single-AZ wave leaving only 20% surviving peers), each survivor
    must ingest `fan_in = n_evicting / max(1, n_surviving)` shards concurrently.
    With MultiAZ-CorrSpread (M >= 3 AZs), a single-AZ 80% wave has `fan_in <= 1`,
    keeping drain latency O(1) (~14.2s < 30s).
    """
    t_d2h = cfg.shard_gb_per_node / cfg.pcie_d2h_bw_gbps
    fan_in = max(1.0, float(n_evicting) / float(max(1, n_surviving)))
    rdma_bw = (cfg.rdma_drain_bw_gbps / (1.15 if cross_az else 1.0)) / fan_in
    t_rdma = cfg.shard_gb_per_node / rdma_bw
    # Double-buffered pipelining overlaps 40% of D2H with RDMA streaming
    pipelined_transfer = max(t_d2h, t_rdma) + 0.60 * min(t_d2h, t_rdma)
    return pipelined_transfer + cfg.commit_overhead_s


def young_daly_interval_s(delta_ckpt_s: float, cluster_fail_rate_per_s: float) -> float:
    """Classical Young-Daly first-order Poisson optimal checkpoint interval (seconds)."""
    if cluster_fail_rate_per_s <= 0.0:
        return 3600.0
    return math.sqrt(2.0 * delta_ckpt_s / cluster_fail_rate_per_s)


def static_vs_elastic_survival_prob(
    n_nodes: int,
    node_survival_p: float,
    n_min: int,
) -> Tuple[float, float]:
    """Exact binomial survival probability for static (all N) vs elastic (>= n_min)."""
    p = min(1.0, max(0.0, node_survival_p))
    q = 1.0 - p
    p_static = p ** n_nodes
    p_elastic = 0.0
    for k in range(n_min, n_nodes + 1):
        p_elastic += math.comb(n_nodes, k) * (p ** k) * (q ** (n_nodes - k))
    return p_static, min(1.0, p_elastic)


def multi_az_capacity_variance(
    weights: np.ndarray,
    single_az_var: float,
    cross_az_corr: float,
) -> float:
    """Exact variance of surviving cluster capacity fraction under correlated AZ waves."""
    w = np.asarray(weights, dtype=np.float64)
    m = len(w)
    cov = np.full((m, m), cross_az_corr * single_az_var, dtype=np.float64)
    np.fill_diagonal(cov, single_az_var)
    return float(w @ cov @ w)


def multi_az_variance_reduction_ratio(n_azs: int, cross_az_corr: float) -> float:
    """Exact variance reduction ratio Var(single-AZ) / Var(equal M-AZ)."""
    return float(n_azs) / (1.0 + (n_azs - 1.0) * cross_az_corr)


def cross_az_comm_overhead(n_azs: int) -> float:
    """Realistic hierarchical DP/FSDP AllReduce throughput penalty across M AZs."""
    if n_azs <= 1:
        return 0.0
    return 0.008 + 0.009 * (n_azs - 1) + 0.0004 * (n_azs - 1) ** 2


class HawkesIntensityFilter:
    """Online exact recursive Hawkes intensity estimator for eviction-wave detection."""

    def __init__(self, mu_per_hr: float, eta: float, gamma_per_hr: float):
        self.mu = mu_per_hr
        self.eta = eta
        self.gamma = gamma_per_hr
        self.r_state = 0.0
        self.last_t_hr = 0.0

    def advance(self, t_hr: float, n_events: int = 0) -> float:
        dt = max(0.0, t_hr - self.last_t_hr)
        self.r_state = self.r_state * math.exp(-self.gamma * dt) + float(n_events)
        self.last_t_hr = t_hr
        return self.intensity()

    def intensity(self) -> float:
        return self.mu + self.eta * self.gamma * self.r_state

    def regime(self) -> int:
        lam = self.intensity()
        if lam >= self.mu * 8.0:
            return 2  # Wave-Storm
        if lam >= self.mu * 2.5:
            return 1  # Elevated
        return 0      # Calm


@dataclass
class EvictionEvent:
    """A single discrete-time eviction or fault event in a cluster trace."""

    time_hr: float
    az_id: int
    evicted_nodes: List[int]
    has_notice: bool
    is_wave: bool


def generate_correlated_eviction_trace(
    cfg: ClusterConfig,
    params: EvictionWaveParams,
    horizon_hrs: float,
    seed: int,
    n_azs_override: int | None = None,
) -> List[EvictionEvent]:
    """Generate a deterministic correlated Hawkes + Weibull AZ-wave eviction trace."""
    rng = np.random.default_rng(seed)
    m = n_azs_override if n_azs_override is not None else cfg.n_azs
    az_nodes: List[List[int]] = [[] for _ in range(m)]
    for node_id in range(cfg.n_nodes):
        az_nodes[node_id % m].append(node_id)

    events: List[EvictionEvent] = []

    # 1. Correlated AZ eviction waves (Weibull inter-arrivals per AZ)
    if params.az_wave_rate_per_hr > 0.0 and params.az_wave_evict_frac > 0.0:
        beta = params.weibull_beta
        mean_inter_hr = 1.0 / params.az_wave_rate_per_hr
        scale = mean_inter_hr / math.gamma(1.0 + 1.0 / beta)
        for z in range(m):
            t = 0.0
            while True:
                dt = scale * (rng.weibull(beta))
                t += dt
                if t >= horizon_hrs:
                    break
                pool = az_nodes[z]
                k_evict = max(1, int(round(len(pool) * params.az_wave_evict_frac)))
                chosen = rng.choice(pool, size=min(len(pool), k_evict), replace=False).tolist()
                events.append(
                    EvictionEvent(
                        time_hr=float(t),
                        az_id=z,
                        evicted_nodes=chosen,
                        has_notice=True,
                        is_wave=True,
                    )
                )
                # Cross-AZ spillover with probability cross_az_corr
                for z2 in range(m):
                    if z2 == z:
                        continue
                    if rng.random() < params.cross_az_corr:
                        pool2 = az_nodes[z2]
                        k2 = max(1, int(round(len(pool2) * params.az_wave_evict_frac * 0.5)))
                        chosen2 = rng.choice(pool2, size=min(len(pool2), k2), replace=False).tolist()
                        events.append(
                            EvictionEvent(
                                time_hr=float(t + 1e-4),
                                az_id=z2,
                                evicted_nodes=chosen2,
                                has_notice=True,
                                is_wave=True,
                            )
                        )

    # 2. Self-exciting Hawkes spot evictions per AZ (Ogata thinning)
    alpha = params.hawkes_branching_eta * params.hawkes_decay_per_hr
    gamma = params.hawkes_decay_per_hr
    for z in range(m):
        pool = az_nodes[z]
        if not pool:
            continue
        t = 0.0
        lam_exc = 0.0
        while t < horizon_hrs:
            lam_bar = params.hawkes_mu_per_hr + lam_exc
            if lam_bar <= 0.0:
                break
            dt = rng.exponential(1.0 / lam_bar)
            t += dt
            if t >= horizon_hrs:
                break
            lam_exc *= math.exp(-gamma * dt)
            lam_t = params.hawkes_mu_per_hr + lam_exc
            if rng.random() * lam_bar <= lam_t:
                burst_size = min(len(pool), 1 + int(rng.poisson(0.8)))
                chosen = rng.choice(pool, size=burst_size, replace=False).tolist()
                events.append(
                    EvictionEvent(
                        time_hr=float(t),
                        az_id=z,
                        evicted_nodes=chosen,
                        has_notice=True,
                        is_wave=False,
                    )
                )
                lam_exc += alpha

    # 3. Unannounced hardware failures (Poisson across all nodes)
    total_hw_rate = cfg.n_nodes * params.unannounced_fail_per_node_hr
    if total_hw_rate > 0.0:
        t = 0.0
        while t < horizon_hrs:
            t += rng.exponential(1.0 / total_hw_rate)
            if t >= horizon_hrs:
                break
            node_id = int(rng.integers(0, cfg.n_nodes))
            events.append(
                EvictionEvent(
                    time_hr=float(t),
                    az_id=node_id % m,
                    evicted_nodes=[node_id],
                    has_notice=False,
                    is_wave=False,
                )
            )

    events.sort(key=lambda e: e.time_hr)
    return events
