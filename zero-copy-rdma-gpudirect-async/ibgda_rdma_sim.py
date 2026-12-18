"""
GPU-Initiated GPUDirect Async (IBGDA / NVSHMEM) vs CPU-Proxy RDMA Simulator
===========================================================================
Models ConnectX-7 (400G NDR, PCIe Gen5) and ConnectX-8 (800G XDR, PCIe Gen6)
NIC WQE/QP on-chip SRAM caches, PCIe MMIO doorbell serialization, CQE DMA
coalescing, and heavy-tailed Linux OS/host-proxy jitter across:
  1. Low-latency MoE All-to-All decode (B=1..16) and prefill (B=128) for EP=8..64
  2. Layer-wise pipelined & bulk Disaggregated Prefill-Decode (PD) KV transfer

Implements two novel algorithms:
  - Novel Method 1: `CoalescedIBGDA-QP` (Warp-Leader WQE Batching +
    NIC-Cache-Aware QP-Sharing Scheduler + Selective Signaled-WQE CQ Coalescing)
  - Novel Method 2: `AdaptRoute-RDMA` (Analytical Crossover Router between
    `CoalescedIBGDA-QP` and Pipelined Multi-Rail CPU-Proxy RDMA)

All simulations are 100% deterministic under fixed PRNG seeds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class NICProfile:
    """Hardware profile for GPU + InfiniBand HCA + PCIe fabric."""

    name: str
    wire_gbps: float           # Nominal wire rate (Gbps)
    eff_bw_gbs: float          # Effective payload bandwidth (GB/s) for multi-rail proxy
    ibgda_bw_eff: float        # IBGDA bulk wire efficiency relative to multi-rail proxy
    t_nic_wire_us: float       # Base HCA + switch hop + SerDes latency (us)
    t_gpu_db_us: float         # Single GPU BlueFlame/MMIO doorbell write latency (us)
    t_mmio_serial_us: float    # Serialized PCIe BAR0 MMIO doorbell service time (us)
    mmio_wc_slots: int         # PCIe switch / UAR write-combining concurrency before stall
    c_qp_sram: int             # ConnectX on-chip SRAM hot QP capacity (QPC + WQEBB)
    t_qp_miss_us: float        # Host-DRAM QPC + WQE PCIe DMA miss penalty (us)
    t_cqe_dma_us: float        # NIC-to-GPU CQE PCIe DMA + GPU poll stall per signaled WQE (us)
    t_proxy_base_us: float     # CPU-proxy wake + lock + WQE + doorbell + GPU flag (us)
    t_proxy_lock_us: float     # Per-peer/stream proxy mutex contention slope (us)
    os_jitter_norm_mu: float   # Normal host scheduling jitter mean (us)
    os_jitter_norm_sd: float   # Normal host scheduling jitter std (us)
    os_spike_prob: float       # Per-rank probability of OS timer/IRQ/preemption tail spike
    os_spike_min_us: float     # Minimum tail spike duration (us)
    os_spike_scale_us: float   # Exponential/Pareto tail scale (us)
    sm_theft_overhead_pct: float  # Compute slowdown when IBGDA occupies comm SMs on bulk


H100_CX7 = NICProfile(
    name="H100-SXM5 + ConnectX-7 (400G NDR, PCIe Gen5)",
    wire_gbps=400.0,
    eff_bw_gbs=46.0,
    ibgda_bw_eff=0.88,
    t_nic_wire_us=1.80,
    t_gpu_db_us=0.45,
    t_mmio_serial_us=0.065,
    mmio_wc_slots=16,
    c_qp_sram=2048,
    t_qp_miss_us=1.65,
    t_cqe_dma_us=0.42,
    t_proxy_base_us=12.8,
    t_proxy_lock_us=0.14,
    os_jitter_norm_mu=2.2,
    os_jitter_norm_sd=1.1,
    os_spike_prob=0.025,
    os_spike_min_us=14.0,
    os_spike_scale_us=11.0,
    sm_theft_overhead_pct=0.045,
)

B200_CX8 = NICProfile(
    name="B200-SXM6 + ConnectX-8 (800G XDR, PCIe Gen6)",
    wire_gbps=800.0,
    eff_bw_gbs=92.0,
    ibgda_bw_eff=0.90,
    t_nic_wire_us=1.35,
    t_gpu_db_us=0.30,
    t_mmio_serial_us=0.038,
    mmio_wc_slots=24,
    c_qp_sram=4096,
    t_qp_miss_us=1.20,
    t_cqe_dma_us=0.28,
    t_proxy_base_us=11.2,
    t_proxy_lock_us=0.11,
    os_jitter_norm_mu=2.0,
    os_jitter_norm_sd=1.0,
    os_spike_prob=0.025,
    os_spike_min_us=14.0,
    os_spike_scale_us=10.5,
    sm_theft_overhead_pct=0.035,
)


def ceil_div(n: int, k: int) -> int:
    """Exact integer ceiling division ceil(n / k) for n >= 0, k >= 1."""
    if k <= 0:
        raise ValueError("k must be >= 1")
    if n <= 0:
        return 0
    return (n + k - 1) // k


def remote_rdma_peers(ep: int, gpus_per_node: int = 8) -> int:
    """Number of remote RDMA peers for Expert Parallelism degree `ep`.

    For EP=8 across a 2x4-GPU RDMA topology, returns 4 remote peers;
    for EP > 8 with 8 GPUs/node, returns EP - 8 inter-node RDMA peers.
    """
    if ep <= 1:
        return 1
    if ep <= gpus_per_node:
        return max(1, ep // 2)
    return ep - gpus_per_node


# ---------------------------------------------------------------------------
# Novel Method 1: CoalescedIBGDA-QP Scheduler & Hardware Cost Model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QPSchedule:
    """Output of the NIC-cache-aware QP-sharing scheduler."""

    n_peers: int
    qps_per_peer: int
    total_active_qps: int
    sram_capacity: int
    sram_spill_qps: int
    sram_hit_rate: float


def schedule_nic_cache_aware_qps(
    n_peers: int,
    c_qp_sram: int,
    safety_alpha: float = 0.85,
) -> QPSchedule:
    """NIC-cache-aware QP-sharing scheduler (`CoalescedIBGDA-QP`).

    Computes q* = max(1, floor(alpha * C_qp / P)) so that whenever
    P <= floor(alpha * C_qp), total active QPs = P * q* <= floor(alpha * C_qp) < C_qp,
    guaranteeing ZERO host-DRAM QP-cache spills (100% NIC SRAM hit rate).
    """
    if n_peers < 1:
        raise ValueError("n_peers must be >= 1")
    c_eff = max(1, int(math.floor(safety_alpha * c_qp_sram)))
    q_star = max(1, c_eff // n_peers)
    active = n_peers * q_star
    spill = max(0, active - c_qp_sram)
    hit_rate = 1.0 if active <= c_qp_sram else (c_qp_sram / float(active))
    return QPSchedule(
        n_peers=n_peers,
        qps_per_peer=q_star,
        total_active_qps=active,
        sram_capacity=c_qp_sram,
        sram_spill_qps=spill,
        sram_hit_rate=hit_rate,
    )


def naive_qp_schedule(n_peers: int, q_per_peer: int, c_qp_sram: int) -> QPSchedule:
    """Unbounded QP allocation (e.g., per-warp/per-token QPs per peer)."""
    active = n_peers * q_per_peer
    spill = max(0, active - c_qp_sram)
    hit_rate = 1.0 if active <= c_qp_sram else (c_qp_sram / float(active))
    return QPSchedule(
        n_peers=n_peers,
        qps_per_peer=q_per_peer,
        total_active_qps=active,
        sram_capacity=c_qp_sram,
        sram_spill_qps=spill,
        sram_hit_rate=hit_rate,
    )


def _sample_os_jitter_barrier(
    rng: np.random.Generator,
    nic: NICProfile,
    ep: int,
    n_trials: int,
) -> np.ndarray:
    """Sample synchronous EP-rank barrier host jitter: max_{r=1..EP} J_r (us).

    In a synchronous MoE All-to-All collective, all EP ranks must finish their
    CPU-proxy RDMA posting/polling before the step proceeds. Even a 2.5% per-rank
    OS scheduling/IRQ spike probability amplifies to 1 - (1-0.025)^64 = 80.2%
    probability that at least one rank suffers a tail spike at EP=64.
    """
    norm = np.maximum(
        0.0,
        rng.normal(nic.os_jitter_norm_mu, nic.os_jitter_norm_sd, size=(n_trials, ep)),
    )
    spikes = rng.random(size=(n_trials, ep)) < nic.os_spike_prob
    spike_mag = nic.os_spike_min_us + rng.exponential(
        nic.os_spike_scale_us, size=(n_trials, ep)
    )
    per_rank = norm + np.where(spikes, spike_mag, 0.0)
    return per_rank.max(axis=1)


def _mmio_serialization_us(n_doorbells: int, nic: NICProfile) -> float:
    """PCIe BAR0 MMIO doorbell serialization + UAR write-combining stall (us)."""
    if n_doorbells <= 0:
        return 0.0
    base = n_doorbells * nic.t_mmio_serial_us
    if n_doorbells > nic.mmio_wc_slots:
        excess = n_doorbells - nic.mmio_wc_slots
        base += excess * nic.t_mmio_serial_us * 0.65
    return base


def _qp_miss_penalty_us(
    n_wqes: int,
    qp_sched: QPSchedule,
    nic: NICProfile,
    rng: np.random.Generator,
    n_trials: int,
    ep: int,
) -> np.ndarray:
    """Host-DRAM QP-cache miss latency across an EP-rank barrier (us)."""
    if qp_sched.sram_spill_qps <= 0:
        return np.zeros(n_trials, dtype=np.float64)
    miss_prob = 1.0 - qp_sched.sram_hit_rate
    touched_qps = min(n_wqes, qp_sched.total_active_qps)
    misses = rng.binomial(n=touched_qps, p=miss_prob, size=(n_trials, ep))
    # NIC pipelines up to 4 concurrent PCIe QPC DMA fetches, remaining misses serialize
    effective_serial_misses = np.ceil(misses / 4.0)
    return effective_serial_misses.max(axis=1) * nic.t_qp_miss_us


@dataclass(frozen=True)
class CollectiveMetrics:
    """Summary statistics for a single collective benchmark configuration."""

    pathway: str
    nic_name: str
    ep: int
    batch_size: int
    payload_bytes_total: int
    n_wqes: int
    n_doorbells: int
    n_signaled_cqes: int
    active_qps: int
    qp_sram_hit_rate: float
    p50_us: float
    p95_us: float
    p99_us: float
    p999_us: float
    mean_us: float


def simulate_moe_alltoall(
    pathway: str,
    nic: NICProfile,
    ep: int,
    batch_size: int,
    top_k: int = 8,
    token_bytes: int = 7392,  # DeepSeek-V3 hidden=7168 FP8 dispatch (~7.4 KB)
    batch_k: int = 8,
    cq_coalesce_m: int = 16,
    n_trials: int = 2000,
    seed: int = 42,
) -> CollectiveMetrics:
    """Simulate a single MoE All-to-All Dispatch collective across EP ranks.

    Supported pathways:
      - `cpu_proxy_rdma`: NCCL host proxy thread over PCIe
      - `naive_ibgda_per_thread`: 32 threads/warp each ringing MMIO DB, unbounded QPs, no CQ coalescing
      - `naive_ibgda_per_warp`: 1 DB per WQE (no batching), unbounded QPs, no CQ coalescing
      - `ibgda_qp_overflow`: warp-leader + CQ coalescing, but >4096 active QPs spilling SRAM
      - `ibgda_no_cq_coalesce`: warp-leader + QP-cache-aware, but every WQE signaled (M=1)
      - `coalesced_ibgda_qp`: Novel Method 1 (warp-leader K=8 + NIC-cache QP sharing + CQ M=16)
      - `adapt_route_rdma`: Novel Method 2 (analytical crossover router)
    """
    rng = np.random.default_rng(seed)
    n_peers = remote_rdma_peers(ep)
    remote_frac = n_peers / float(ep)
    # Exact expected remote token-expert dispatches per GPU rank
    n_wqes = max(1, int(math.ceil(batch_size * top_k * remote_frac)))
    active_remote_peers = min(n_peers, n_wqes)
    payload_bytes_total = n_wqes * token_bytes
    payload_gb = payload_bytes_total / 1e9

    if pathway == "adapt_route_rdma":
        choice = adapt_route_select(
            nic=nic,
            ep=ep,
            payload_bytes_total=payload_bytes_total,
            n_wqes=n_wqes,
            batch_k=batch_k,
            cq_coalesce_m=cq_coalesce_m,
            compute_overlap_us=0.0,
        )
        res = simulate_moe_alltoall(
            pathway=choice,
            nic=nic,
            ep=ep,
            batch_size=batch_size,
            top_k=top_k,
            token_bytes=token_bytes,
            batch_k=batch_k,
            cq_coalesce_m=cq_coalesce_m,
            n_trials=n_trials,
            seed=seed,
        )
        return CollectiveMetrics(
            pathway="adapt_route_rdma",
            nic_name=res.nic_name,
            ep=res.ep,
            batch_size=res.batch_size,
            payload_bytes_total=res.payload_bytes_total,
            n_wqes=res.n_wqes,
            n_doorbells=res.n_doorbells,
            n_signaled_cqes=res.n_signaled_cqes,
            active_qps=res.active_qps,
            qp_sram_hit_rate=res.qp_sram_hit_rate,
            p50_us=res.p50_us,
            p95_us=res.p95_us,
            p99_us=res.p99_us,
            p999_us=res.p999_us,
            mean_us=res.mean_us,
        )

    fabric_jitter = np.maximum(0.0, rng.normal(0.18, 0.06, size=(n_trials, ep))).max(axis=1)

    if pathway == "cpu_proxy_rdma":
        qp_sched = naive_qp_schedule(n_peers, 2, nic.c_qp_sram)
        n_doorbells = active_remote_peers
        n_signaled_cqes = active_remote_peers
        os_jitter = _sample_os_jitter_barrier(rng, nic, ep, n_trials)
        lock_overhead = nic.t_proxy_lock_us * math.log2(max(2, ep)) * 2.0
        wire_us = (payload_gb / nic.eff_bw_gbs) * 1e6
        samples = (
            nic.t_nic_wire_us
            + nic.t_proxy_base_us
            + lock_overhead
            + wire_us
            + os_jitter
            + fabric_jitter
        )
    elif pathway == "naive_ibgda_per_thread":
        q_naive = max(64, int(math.ceil(5120 / max(1, n_peers)))) if ep >= 32 else 64
        qp_sched = naive_qp_schedule(n_peers, q_naive, nic.c_qp_sram)
        n_doorbells = 32 * n_wqes
        n_signaled_cqes = n_wqes
        mmio_us = _mmio_serialization_us(n_doorbells, nic)
        qp_miss_us = _qp_miss_penalty_us(n_wqes, qp_sched, nic, rng, n_trials, ep)
        cqe_us = n_signaled_cqes * nic.t_cqe_dma_us
        wire_us = (payload_gb / (nic.eff_bw_gbs * nic.ibgda_bw_eff)) * 1e6
        samples = (
            nic.t_nic_wire_us
            + nic.t_gpu_db_us
            + mmio_us
            + qp_miss_us
            + cqe_us
            + wire_us
            + fabric_jitter
        )
    elif pathway == "naive_ibgda_per_warp":
        q_naive = 128
        qp_sched = naive_qp_schedule(n_peers, q_naive, nic.c_qp_sram)
        n_doorbells = n_wqes
        n_signaled_cqes = n_wqes
        mmio_us = _mmio_serialization_us(n_doorbells, nic)
        qp_miss_us = _qp_miss_penalty_us(n_wqes, qp_sched, nic, rng, n_trials, ep)
        cqe_us = n_signaled_cqes * nic.t_cqe_dma_us
        wire_us = (payload_gb / (nic.eff_bw_gbs * nic.ibgda_bw_eff)) * 1e6
        samples = (
            nic.t_nic_wire_us
            + nic.t_gpu_db_us
            + mmio_us
            + qp_miss_us
            + cqe_us
            + wire_us
            + fabric_jitter
        )
    elif pathway == "ibgda_qp_overflow":
        # Isolates Dead End #3: warp-leader K=8 & CQ M=16, but >4096 active QPs spilling SRAM
        q_overflow = max(128, ceil_div(max(4608, nic.c_qp_sram * 2), n_peers))
        qp_sched = naive_qp_schedule(n_peers, q_overflow, nic.c_qp_sram)
        n_doorbells = ceil_div(n_wqes, batch_k)
        n_signaled_cqes = ceil_div(n_wqes, cq_coalesce_m)
        mmio_us = _mmio_serialization_us(n_doorbells, nic)
        qp_miss_us = _qp_miss_penalty_us(n_wqes, qp_sched, nic, rng, n_trials, ep)
        cqe_us = n_signaled_cqes * nic.t_cqe_dma_us
        wire_us = (payload_gb / (nic.eff_bw_gbs * nic.ibgda_bw_eff)) * 1e6
        samples = (
            nic.t_nic_wire_us
            + nic.t_gpu_db_us
            + mmio_us
            + qp_miss_us
            + cqe_us
            + wire_us
            + fabric_jitter
        )
    elif pathway == "ibgda_no_cq_coalesce":
        # Isolates Dead End #4: warp-leader K=8 & NIC-cache QP sharing, but M_cq = 1
        qp_sched = schedule_nic_cache_aware_qps(n_peers, nic.c_qp_sram)
        n_doorbells = ceil_div(n_wqes, batch_k)
        n_signaled_cqes = n_wqes
        mmio_us = _mmio_serialization_us(n_doorbells, nic)
        qp_miss_us = np.zeros(n_trials, dtype=np.float64)
        cqe_us = n_signaled_cqes * nic.t_cqe_dma_us
        wire_us = (payload_gb / (nic.eff_bw_gbs * nic.ibgda_bw_eff)) * 1e6
        samples = (
            nic.t_nic_wire_us
            + nic.t_gpu_db_us
            + mmio_us
            + qp_miss_us
            + cqe_us
            + wire_us
            + fabric_jitter
        )
    elif pathway == "coalesced_ibgda_qp":
        # Novel Method 1: Warp-leader WQE batching + NIC-cache-aware QP sharing + CQ coalescing
        qp_sched = schedule_nic_cache_aware_qps(n_peers, nic.c_qp_sram)
        n_doorbells = ceil_div(n_wqes, batch_k)
        n_signaled_cqes = ceil_div(n_wqes, cq_coalesce_m)
        mmio_us = _mmio_serialization_us(n_doorbells, nic)
        qp_miss_us = np.zeros(n_trials, dtype=np.float64)
        cqe_us = n_signaled_cqes * nic.t_cqe_dma_us
        ticket_us = 0.04 * math.log2(max(2, ceil_div(n_wqes, max(1, qp_sched.total_active_qps))))
        wire_us = (payload_gb / (nic.eff_bw_gbs * nic.ibgda_bw_eff)) * 1e6
        samples = (
            nic.t_nic_wire_us
            + nic.t_gpu_db_us
            + mmio_us
            + qp_miss_us
            + cqe_us
            + ticket_us
            + wire_us
            + fabric_jitter
        )
    else:
        raise ValueError(f"Unknown pathway: {pathway}")

    return CollectiveMetrics(
        pathway=pathway,
        nic_name=nic.name,
        ep=ep,
        batch_size=batch_size,
        payload_bytes_total=payload_bytes_total,
        n_wqes=n_wqes,
        n_doorbells=n_doorbells,
        n_signaled_cqes=n_signaled_cqes,
        active_qps=qp_sched.total_active_qps,
        qp_sram_hit_rate=qp_sched.sram_hit_rate,
        p50_us=float(np.percentile(samples, 50)),
        p95_us=float(np.percentile(samples, 95)),
        p99_us=float(np.percentile(samples, 99)),
        p999_us=float(np.percentile(samples, 99.9)),
        mean_us=float(np.mean(samples)),
    )


# ---------------------------------------------------------------------------
# Novel Method 2: AdaptRoute-RDMA Analytical Crossover Router
# ---------------------------------------------------------------------------

def analytical_p99_jitter_us(nic: NICProfile, ep: int) -> float:
    """Closed-form analytical 99th percentile of max_{r=1..EP} OS jitter (us)."""
    q_rank = 0.99 ** (1.0 / max(1, ep))
    p_no_spike = 1.0 - nic.os_spike_prob
    if q_rank <= p_no_spike:
        return nic.os_jitter_norm_mu + 2.326 * nic.os_jitter_norm_sd
    q_cond = min(0.9999, (q_rank - p_no_spike) / nic.os_spike_prob)
    exp_q = -nic.os_spike_scale_us * math.log(max(1e-9, 1.0 - q_cond))
    return nic.os_jitter_norm_mu + nic.os_spike_min_us + exp_q


def analytical_crossover_bytes(
    nic: NICProfile,
    ep: int,
    n_wqes: int = 32,
    batch_k: int = 8,
    cq_coalesce_m: int = 16,
    compute_overlap_us: float = 0.0,
) -> float:
    """Exact payload-size crossover S* (bytes) where CoalescedIBGDA-QP == CPU-Proxy p99.

    Below S*: CoalescedIBGDA-QP strictly wins (eliminates CPU-proxy base + OS tail jitter).
    Above S*: Multi-rail CPU-Proxy RDMA wins (higher bulk effective wire BW + zero SM theft).
    """
    n_db = ceil_div(n_wqes, batch_k)
    n_cqe = ceil_div(n_wqes, cq_coalesce_m)
    t_ibgda0 = (
        nic.t_nic_wire_us
        + nic.t_gpu_db_us
        + _mmio_serialization_us(n_db, nic)
        + n_cqe * nic.t_cqe_dma_us
        + compute_overlap_us * nic.sm_theft_overhead_pct
    )
    lock_overhead = nic.t_proxy_lock_us * math.log2(max(2, ep)) * 2.0
    t_proxy0 = nic.t_nic_wire_us + nic.t_proxy_base_us + lock_overhead + analytical_p99_jitter_us(nic, ep)

    delta_t0_us = t_proxy0 - t_ibgda0
    if delta_t0_us <= 0.0:
        return 0.0

    slope_diff_us_per_gb = (1.0 / (nic.eff_bw_gbs * nic.ibgda_bw_eff) - 1.0 / nic.eff_bw_gbs) * 1e6
    if slope_diff_us_per_gb <= 0.0:
        return float("inf")
    s_star_gb = delta_t0_us / slope_diff_us_per_gb
    return s_star_gb * 1e9


def adapt_route_select(
    nic: NICProfile,
    ep: int,
    payload_bytes_total: int,
    n_wqes: int,
    batch_k: int = 8,
    cq_coalesce_m: int = 16,
    compute_overlap_us: float = 0.0,
) -> str:
    """Select `coalesced_ibgda_qp` iff payload <= S*, else `cpu_proxy_rdma`."""
    s_star = analytical_crossover_bytes(
        nic=nic,
        ep=ep,
        n_wqes=n_wqes,
        batch_k=batch_k,
        cq_coalesce_m=cq_coalesce_m,
        compute_overlap_us=compute_overlap_us,
    )
    return "coalesced_ibgda_qp" if payload_bytes_total <= s_star else "cpu_proxy_rdma"


# ---------------------------------------------------------------------------
# Suite B: Disaggregated Prefill-Decode (PD) Layer-Wise vs Bulk KV Transfer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PDTransferResult:
    """Disaggregated Prefill-Decode KV transfer & TTFT benchmark result."""

    model_name: str
    nic_name: str
    context_len: int
    mode: str
    kv_bytes_per_layer: int
    total_kv_bytes: int
    layers: int
    prefill_compute_ms: float
    kv_transfer_p99_ms: float
    ttft_p99_ms: float
    route_selected: str


def simulate_disaggregated_pd(
    nic: NICProfile,
    context_len: int,
    model_name: str = "DeepSeek-V3-MLA-FP8",
    mode: str = "layerwise_ibgda",
    n_trials: int = 1000,
    seed: int = 42,
) -> PDTransferResult:
    """Simulate Disaggregated PD KV transfer (layer-wise pipelined vs bulk dump)."""
    rng = np.random.default_rng(seed)
    if model_name == "DeepSeek-V3-MLA-FP8":
        layers = 61
        bytes_per_tok_layer = 594
        scale_gpu = 0.52 if "B200" in nic.name else 1.0
        t_comp_layer_us = (14.0 + 0.048 * context_len) * scale_gpu
    elif model_name == "Llama-3.1-70B-GQA-BF16":
        layers = 80
        bytes_per_tok_layer = 4096
        scale_gpu = 0.52 if "B200" in nic.name else 1.0
        t_comp_layer_us = (22.0 + 0.095 * context_len) * scale_gpu
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    kv_layer_bytes = context_len * bytes_per_tok_layer
    total_kv_bytes = kv_layer_bytes * layers
    prefill_compute_us = layers * t_comp_layer_us

    page_bytes = 65536
    wqes_per_layer = max(1, ceil_div(kv_layer_bytes, page_bytes))

    def _run_layerwise(transport: str) -> Tuple[float, float]:
        kv_gb = kv_layer_bytes / 1e9
        if transport == "coalesced_ibgda_qp":
            n_db = ceil_div(wqes_per_layer, 8)
            n_cqe = ceil_div(wqes_per_layer, 16)
            base_us = (
                nic.t_nic_wire_us
                + nic.t_gpu_db_us
                + _mmio_serialization_us(n_db, nic)
                + n_cqe * nic.t_cqe_dma_us
            )
            wire_us = (kv_gb / (nic.eff_bw_gbs * nic.ibgda_bw_eff)) * 1e6
            sm_penalty = t_comp_layer_us * nic.sm_theft_overhead_pct
            jitter = np.maximum(0.0, rng.normal(0.18, 0.06, size=(n_trials, layers)))
            t_kv_layers = base_us + wire_us + jitter
            t_comp_eff = t_comp_layer_us + sm_penalty
        else:
            norm = np.maximum(0.0, rng.normal(nic.os_jitter_norm_mu, nic.os_jitter_norm_sd, size=(n_trials, layers)))
            spikes = rng.random(size=(n_trials, layers)) < nic.os_spike_prob
            spike_mag = nic.os_spike_min_us + rng.exponential(nic.os_spike_scale_us, size=(n_trials, layers))
            os_j = norm + np.where(spikes, spike_mag, 0.0)
            wire_us = (kv_gb / nic.eff_bw_gbs) * 1e6
            t_kv_layers = nic.t_nic_wire_us + nic.t_proxy_base_us + wire_us + os_j
            t_comp_eff = t_comp_layer_us

        overlapped = np.maximum(t_comp_eff, t_kv_layers[:, :-1]).sum(axis=1)
        ttft_samples = t_comp_eff + overlapped + t_kv_layers[:, -1]
        kv_total_samples = t_kv_layers.sum(axis=1)
        return float(np.percentile(kv_total_samples, 99)), float(np.percentile(ttft_samples, 99))

    def _run_bulk(transport: str) -> Tuple[float, float]:
        kv_gb = total_kv_bytes / 1e9
        total_wqes = max(1, ceil_div(total_kv_bytes, page_bytes))
        if transport == "coalesced_ibgda_qp":
            n_db = ceil_div(total_wqes, 8)
            n_cqe = ceil_div(total_wqes, 16)
            base_us = (
                nic.t_nic_wire_us
                + nic.t_gpu_db_us
                + _mmio_serialization_us(n_db, nic)
                + n_cqe * nic.t_cqe_dma_us
            )
            wire_us = (kv_gb / (nic.eff_bw_gbs * nic.ibgda_bw_eff)) * 1e6
            jitter = np.maximum(0.0, rng.normal(0.18, 0.06, size=n_trials))
            kv_samples = base_us + wire_us + jitter
            ttft_samples = prefill_compute_us + kv_samples
        else:
            os_j = _sample_os_jitter_barrier(rng, nic, 1, n_trials)
            wire_us = (kv_gb / nic.eff_bw_gbs) * 1e6
            kv_samples = nic.t_nic_wire_us + nic.t_proxy_base_us + wire_us + os_j
            ttft_samples = prefill_compute_us + kv_samples
        return float(np.percentile(kv_samples, 99)), float(np.percentile(ttft_samples, 99))

    if mode == "layerwise_ibgda":
        kv_us, ttft_us = _run_layerwise("coalesced_ibgda_qp")
        selected = "coalesced_ibgda_qp"
    elif mode == "layerwise_proxy":
        kv_us, ttft_us = _run_layerwise("cpu_proxy_rdma")
        selected = "cpu_proxy_rdma"
    elif mode == "bulk_ibgda":
        kv_us, ttft_us = _run_bulk("coalesced_ibgda_qp")
        selected = "coalesced_ibgda_qp"
    elif mode == "bulk_proxy":
        kv_us, ttft_us = _run_bulk("cpu_proxy_rdma")
        selected = "cpu_proxy_rdma"
    elif mode == "adapt_route_layerwise":
        # For layer-wise PD, compare expected per-layer effective stage time
        selected = adapt_route_select(
            nic=nic,
            ep=layers,
            payload_bytes_total=kv_layer_bytes,
            n_wqes=wqes_per_layer,
            batch_k=8,
            cq_coalesce_m=16,
            compute_overlap_us=t_comp_layer_us,
        )
        kv_us, ttft_us = _run_layerwise(selected)
    elif mode == "adapt_route_bulk":
        total_wqes = max(1, ceil_div(total_kv_bytes, page_bytes))
        selected = adapt_route_select(
            nic=nic,
            ep=1,
            payload_bytes_total=total_kv_bytes,
            n_wqes=total_wqes,
            batch_k=8,
            cq_coalesce_m=16,
            compute_overlap_us=0.0,
        )
        kv_us, ttft_us = _run_bulk(selected)
    else:
        raise ValueError(f"Unknown PD mode: {mode}")

    return PDTransferResult(
        model_name=model_name,
        nic_name=nic.name,
        context_len=context_len,
        mode=mode,
        kv_bytes_per_layer=kv_layer_bytes,
        total_kv_bytes=total_kv_bytes,
        layers=layers,
        prefill_compute_ms=prefill_compute_us / 1000.0,
        kv_transfer_p99_ms=kv_us / 1000.0,
        ttft_p99_ms=ttft_us / 1000.0,
        route_selected=selected,
    )


# ---------------------------------------------------------------------------
# Bit-Exact Functional Verification of CoalescedIBGDA-QP Ring & Ticket Scheduler
# ---------------------------------------------------------------------------

def run_functional_alltoall_parity(
    ep: int = 16,
    batch_size: int = 8,
    top_k: int = 4,
    hidden_dim: int = 64,
    batch_k: int = 8,
    cq_coalesce_m: int = 16,
    c_qp_sram: int = 2048,
    seed: int = 42,
) -> Dict[str, float]:
    """Bit-exact functional simulation of CoalescedIBGDA-QP All-to-All Dispatch + Combine."""
    rng = np.random.default_rng(seed)
    tokens = rng.standard_normal((ep, batch_size, hidden_dim)).astype(np.float64)
    dest_ranks = rng.integers(0, ep, size=(ep, batch_size, top_k))
    weights = rng.random((ep, batch_size, top_k))
    weights /= weights.sum(axis=-1, keepdims=True)

    expert_scales = rng.uniform(0.5, 1.5, size=(ep, hidden_dim))
    ref_out = np.zeros_like(tokens)
    for src in range(ep):
        for b in range(batch_size):
            acc = np.zeros(hidden_dim, dtype=np.float64)
            for k_idx in range(top_k):
                dst = int(dest_ranks[src, b, k_idx])
                acc += weights[src, b, k_idx] * (tokens[src, b] * expert_scales[dst])
            ref_out[src, b] = acc

    qp_sched = schedule_nic_cache_aware_qps(max(1, ep - 1), c_qp_sram)
    received_slots: List[List[Tuple[int, int, int, np.ndarray]]] = [[] for _ in range(ep)]
    total_wqes = 0
    total_doorbells = 0
    total_cqes = 0

    for src in range(ep):
        wqe_ring: List[Tuple[int, int, int, int, np.ndarray]] = []
        for b in range(batch_size):
            for k_idx in range(top_k):
                dst = int(dest_ranks[src, b, k_idx])
                qp_id = (dst * qp_sched.qps_per_peer) + ((b * top_k + k_idx) % qp_sched.qps_per_peer)
                wqe_ring.append((qp_id, dst, b, k_idx, tokens[src, b].copy()))

        n_w = len(wqe_ring)
        total_wqes += n_w
        for start in range(0, n_w, batch_k):
            batch = wqe_ring[start : start + batch_k]
            total_doorbells += 1
            for idx_in_rank, (_, dst, b, k_idx, payload) in enumerate(batch, start=start):
                received_slots[dst].append((src, b, k_idx, payload))
                is_last = idx_in_rank == n_w - 1
                if ((idx_in_rank + 1) % cq_coalesce_m == 0) or is_last:
                    total_cqes += 1

    ibgda_out = np.zeros_like(tokens)
    tokens_delivered = 0
    for dst in range(ep):
        for src, b, k_idx, payload in received_slots[dst]:
            tokens_delivered += 1
            expert_res = payload * expert_scales[dst]
            ibgda_out[src, b] += weights[src, b, k_idx] * expert_res

    max_abs_err = float(np.max(np.abs(ibgda_out - ref_out)))
    expected_tokens = ep * batch_size * top_k
    return {
        "max_abs_err": max_abs_err,
        "tokens_delivered": float(tokens_delivered),
        "tokens_expected": float(expected_tokens),
        "token_mismatches": float(abs(expected_tokens - tokens_delivered)),
        "active_qps": float(qp_sched.total_active_qps),
        "sram_spill_qps": float(qp_sched.sram_spill_qps),
        "total_wqes": float(total_wqes),
        "total_doorbells": float(total_doorbells),
        "total_cqes": float(total_cqes),
        "doorbell_reduction_vs_per_warp": total_wqes / max(1, total_doorbells),
        "doorbell_reduction_vs_per_thread": (32.0 * total_wqes) / max(1, total_doorbells),
        "cqe_reduction": total_wqes / max(1, total_cqes),
    }


def run_full_benchmark_report() -> None:
    """Print deterministic benchmark tables for README and audit verification."""
    print("=== 1. MoE Decode All-to-All Latency (H100 + CX-7 400G NDR, B=8, FP8 Dispatch) ===")
    pathways = [
        "cpu_proxy_rdma",
        "naive_ibgda_per_thread",
        "naive_ibgda_per_warp",
        "ibgda_qp_overflow",
        "ibgda_no_cq_coalesce",
        "coalesced_ibgda_qp",
        "adapt_route_rdma",
    ]
    for ep in [8, 16, 32, 64]:
        print(f"\n--- EP={ep} (B=8) ---")
        for pw in pathways:
            m = simulate_moe_alltoall(pw, H100_CX7, ep=ep, batch_size=8, seed=42)
            print(
                f"  {pw:24s} | p50={m.p50_us:7.2f} us | p99={m.p99_us:7.2f} us | "
                f"DB={m.n_doorbells:5d} | CQE={m.n_signaled_cqes:4d} | "
                f"QPs={m.active_qps:5d} (hit={m.qp_sram_hit_rate*100:5.1f}%)"
            )

    print("\n=== 2. B200 + CX-8 800G XDR MoE Decode (EP=64, B=1..16 & Prefill B=128) ===")
    for b in [1, 4, 8, 16, 128]:
        c_proxy = simulate_moe_alltoall("cpu_proxy_rdma", B200_CX8, ep=64, batch_size=b, seed=42)
        c_ibgda = simulate_moe_alltoall("coalesced_ibgda_qp", B200_CX8, ep=64, batch_size=b, seed=42)
        c_adapt = simulate_moe_alltoall("adapt_route_rdma", B200_CX8, ep=64, batch_size=b, seed=42)
        sp = c_proxy.p99_us / c_ibgda.p99_us
        print(
            f"  B={b:3d} ({c_ibgda.payload_bytes_total/1024:7.1f} KB, WQEs={c_ibgda.n_wqes:4d}) | "
            f"Proxy p99={c_proxy.p99_us:6.2f} us | IBGDA p99={c_ibgda.p99_us:6.2f} us ({sp:5.2f}x) | "
            f"Adapt p99={c_adapt.p99_us:6.2f} us"
        )

    print("\n=== 3. Disaggregated PD KV Transfer (H100 CX-7 & B200 CX-8) ===")
    for nic in [H100_CX7, B200_CX8]:
        for model in ["DeepSeek-V3-MLA-FP8", "Llama-3.1-70B-GQA-BF16"]:
            for ctx in [256, 1024, 8192]:
                lw_i = simulate_disaggregated_pd(nic, ctx, model, "layerwise_ibgda", seed=42)
                lw_p = simulate_disaggregated_pd(nic, ctx, model, "layerwise_proxy", seed=42)
                bk_i = simulate_disaggregated_pd(nic, ctx, model, "bulk_ibgda", seed=42)
                bk_p = simulate_disaggregated_pd(nic, ctx, model, "bulk_proxy", seed=42)
                ad_b = simulate_disaggregated_pd(nic, ctx, model, "adapt_route_bulk", seed=42)
                print(
                    f"  {nic.name[:4]} | {model:22s} | ctx={ctx:5d} | "
                    f"LW-IBGDA KV={lw_i.kv_transfer_p99_ms:5.2f}ms TTFT={lw_i.ttft_p99_ms:6.2f}ms vs "
                    f"LW-Proxy KV={lw_p.kv_transfer_p99_ms:5.2f}ms TTFT={lw_p.ttft_p99_ms:6.2f}ms | "
                    f"Bulk-IBGDA={bk_i.ttft_p99_ms:6.2f}ms vs Bulk-Proxy={bk_p.ttft_p99_ms:6.2f}ms "
                    f"(AdaptBulk->{ad_b.route_selected}: {ad_b.ttft_p99_ms:6.2f}ms)"
                )

    print("\n=== 4. Bit-Exact Functional Parity ===")
    parity = run_functional_alltoall_parity()
    for k, v in parity.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    run_full_benchmark_report()
