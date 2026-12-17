"""
analytical_model.py — Exact communication-to-compute break-even bandwidth model
B*(N_params, H, FLOPs/step) and cluster wall-clock simulator across:
  - 10 Gbps WAN (geo-distributed, high RTT & jitter)
  - 100 Gbps RoCEv2 (commodity Ethernet, moderate tail jitter)
  - 400 Gbps InfiniBand NDR (monolithic cluster, 100% DDP overlap regime)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass(frozen=True)
class NetworkProfile:
    name: str
    bandwidth_gbps: float       # Link bandwidth per replica in Gbps
    latency_s: float            # One-way hop latency alpha (seconds)
    comm_jitter_sigma: float    # Log-normal sigma for network tail jitter
    comp_jitter_sigma: float    # Log-normal sigma for per-step island compute jitter

    @property
    def bandwidth_bytes_per_s(self) -> float:
        return self.bandwidth_gbps * 1e9 / 8.0


@dataclass(frozen=True)
class ClusterScale:
    name: str
    n_params: float             # Total model parameters N
    tokens_per_step_per_island: int   # Local tokens per step per island (D_local)
    island_tflops_sustained: float    # Sustained BF16 TFLOP/s per island (MFU-adjusted)
    bytes_per_param: float = 2.0      # BF16 = 2 bytes

    @property
    def flops_per_step(self) -> float:
        """Exact 6 * N * D_local training FLOPs per island per step."""
        return 6.0 * self.n_params * float(self.tokens_per_step_per_island)

    @property
    def step_compute_time_s(self) -> float:
        """Pure compute time per step per island (seconds)."""
        return self.flops_per_step / (self.island_tflops_sustained * 1e12)


NETWORK_PROFILES: Dict[str, NetworkProfile] = {
    "10g_wan": NetworkProfile(
        name="10 Gbps WAN (Geo-Distributed)",
        bandwidth_gbps=10.0,
        latency_s=40e-3,          # 80 ms RTT -> 40 ms one-way
        comm_jitter_sigma=0.25,
        comp_jitter_sigma=0.04,
    ),
    "100g_roce": NetworkProfile(
        name="100 Gbps RoCEv2 (Commodity Ethernet)",
        bandwidth_gbps=100.0,
        latency_s=20e-6,          # 20 us
        comm_jitter_sigma=0.12,
        comp_jitter_sigma=0.02,
    ),
    "400g_ib": NetworkProfile(
        name="400 Gbps InfiniBand NDR",
        bandwidth_gbps=400.0,
        latency_s=2e-6,           # 2 us
        comm_jitter_sigma=0.03,
        comp_jitter_sigma=0.01,
    ),
}

CLUSTER_SCALES: Dict[str, ClusterScale] = {
    # 1B LLM on 8x H100 per island (45% MFU -> ~3560 TFLOP/s), 131k tok/step/island
    "1b_8xh100": ClusterScale(
        name="1B LLM (8x H100/island)",
        n_params=1.0e9,
        tokens_per_step_per_island=131_072,
        island_tflops_sustained=3560.0,
        bytes_per_param=2.0,
    ),
    # 7B LLM on 32x H100 per island (45% MFU -> ~14240 TFLOP/s), 262k tok/step/island
    "7b_32xh100": ClusterScale(
        name="7B LLM (32x H100/island)",
        n_params=7.0e9,
        tokens_per_step_per_island=262_144,
        island_tflops_sustained=14240.0,
        bytes_per_param=2.0,
    ),
    # 70B LLM on 64x H100 per island (42% MFU -> ~26580 TFLOP/s), 524k tok/step/island
    "70b_64xh100": ClusterScale(
        name="70B LLM (64x H100/island)",
        n_params=70.0e9,
        tokens_per_step_per_island=524_288,
        island_tflops_sustained=26580.0,
        bytes_per_param=2.0,
    ),
}


def ring_allreduce_time_s(
    n_params: float,
    bytes_per_param: float,
    n_workers: int,
    bandwidth_bytes_per_s: float,
    latency_s: float,
    compression_ratio: float = 1.0,
) -> float:
    """Alpha-beta ring AllReduce latency + bandwidth time (seconds)."""
    if n_workers <= 1:
        return 0.0
    lat_term = 2.0 * (n_workers - 1) * latency_s
    bw_bytes = 2.0 * ((n_workers - 1.0) / float(n_workers)) * (n_params * bytes_per_param / compression_ratio)
    return lat_term + bw_bytes / bandwidth_bytes_per_s


def breakeven_bandwidth_gbps(
    n_params: float,
    H: int,
    flops_per_step: float,
    island_flops_per_s: float,
    n_workers: int = 4,
    bytes_per_param: float = 2.0,
    compression_ratio: float = 1.0,
    latency_s: float = 0.0,
    target_comm_fraction: float = 0.10,
) -> float:
    """
    Exact closed-form break-even bandwidth B* (in Gbps) such that amortized
    communication time per step equals `target_comm_fraction * t_comp`:

        t_comm / H = target_comm_fraction * t_comp
        (2(M-1)*alpha + 2((M-1)/M) * (N*b/c) / B*) / H = eps * (FLOPs_step / F_island)

    Returns math.inf if the latency floor alone exceeds eps * H * t_comp.
    """
    if n_workers <= 1:
        return 0.0
    t_comp = flops_per_step / island_flops_per_s
    budget_per_sync = target_comm_fraction * float(H) * t_comp
    lat_term = 2.0 * (n_workers - 1) * latency_s
    rem_budget = budget_per_sync - lat_term
    if rem_budget <= 0.0:
        return math.inf
    bw_bytes = 2.0 * ((n_workers - 1.0) / float(n_workers)) * (n_params * bytes_per_param / compression_ratio)
    bw_bytes_per_s = bw_bytes / rem_budget
    return bw_bytes_per_s * 8.0 / 1e9


@dataclass
class WallClockBreakdown:
    method: str
    network: str
    cluster: str
    steps: int
    total_wall_s: float
    compute_s: float
    exposed_comm_s: float
    codec_overhead_s: float
    straggler_overhead_s: float
    comm_fraction: float
    mfu_effective_ratio: float   # pure_compute / total_wall
    speedup_vs_ddp: float = 1.0


def simulate_wall_clock(
    method_name: str,
    steps: int,
    n_workers: int,
    H: int,
    compression_ratio: float,
    net: NetworkProfile,
    cluster: ClusterScale,
    overlap_fraction: float = 0.0,      # Fraction of H*t_comp available to hide comm
    codec_overhead_frac: float = 0.0,   # Extra compute fraction per step (DCT/QR/quant)
    n_mc_rounds: int = 200,
    seed: int = 42,
) -> WallClockBreakdown:
    """
    Deterministic Monte Carlo + alpha-beta wall-clock simulation capturing:
      1. Pure island compute (6*N*D_local / F_island)
      2. Codec overhead (DCT+TopK for DeMo, MatMul+QR for PowerSGD, Quant for DiLoCo-INT8)
      3. Straggler barrier wait across M islands (amortized by sqrt(H) over H local steps!)
      4. Exposed communication after subtracting overlapped compute window.
    """
    rng = np.random.default_rng(seed)
    t_comp_step = cluster.step_compute_time_s
    n_syncs = max(1, steps // H)
    rem_steps = steps - n_syncs * H

    # Base communication time per sync event
    base_comm_sync = ring_allreduce_time_s(
        n_params=cluster.n_params,
        bytes_per_param=cluster.bytes_per_param,
        n_workers=n_workers,
        bandwidth_bytes_per_s=net.bandwidth_bytes_per_s,
        latency_s=net.latency_s,
        compression_ratio=compression_ratio,
    )

    # Simulate per-sync-round straggler + network jitter (mean-normalized log-normal)
    # Note: Over H independent steps, sum of H log-normal step times has CV ~ sigma / sqrt(H)
    eff_comp_sigma = net.comp_jitter_sigma / math.sqrt(float(H))
    # Mean-1 log-normal: exp(mu + sigma*Z) with mu = -0.5*sigma^2
    comp_draws = np.exp(-0.5 * eff_comp_sigma**2 + eff_comp_sigma * rng.standard_normal((n_mc_rounds, n_workers)))
    # Slowest island determines barrier arrival
    max_comp_mult = float(np.mean(np.max(comp_draws, axis=1)))
    straggler_mult = max(0.0, max_comp_mult - 1.0)

    comm_draws = np.exp(-0.5 * net.comm_jitter_sigma**2 + net.comm_jitter_sigma * rng.standard_normal(n_mc_rounds))
    mean_comm_sync = base_comm_sync * float(np.mean(comm_draws))

    round_comp_s = float(H) * t_comp_step
    round_codec_s = round_comp_s * codec_overhead_frac
    round_straggler_s = round_comp_s * straggler_mult

    # Overlap window:
    # - For DDP / DeMo / PowerSGD (H=1): backward pass (~65% of step) can overlap comm
    # - For standard DiLoCo (H>1, overlap_fraction=0): sync is a blocking barrier
    # - For Streaming-DiLoCo (H>1, overlap_fraction=0.95): overlaps with next H steps
    overlap_window_s = round_comp_s * overlap_fraction
    exposed_comm_per_sync = max(0.0, mean_comm_sync - overlap_window_s)

    total_comp_s = float(steps) * t_comp_step
    total_codec_s = total_comp_s * codec_overhead_frac
    total_straggler_s = float(n_syncs) * round_straggler_s + float(rem_steps) * t_comp_step * straggler_mult
    total_exposed_comm_s = float(n_syncs) * exposed_comm_per_sync
    total_wall_s = total_comp_s + total_codec_s + total_straggler_s + total_exposed_comm_s

    return WallClockBreakdown(
        method=method_name,
        network=net.name,
        cluster=cluster.name,
        steps=steps,
        total_wall_s=total_wall_s,
        compute_s=total_comp_s,
        exposed_comm_s=total_exposed_comm_s,
        codec_overhead_s=total_codec_s,
        straggler_overhead_s=total_straggler_s,
        comm_fraction=total_exposed_comm_s / max(1e-12, total_wall_s),
        mfu_effective_ratio=total_comp_s / max(1e-12, total_wall_s),
    )


def compute_breakeven_table(cluster: ClusterScale, n_workers: int = 4, target_eps: float = 0.10) -> List[Dict[str, float]]:
    """Compute exact B* (Gbps) across H in {1, 50, 200, 500, 1000} and compression ratios."""
    rows = []
    configs = [
        ("Sync DDP (BF16)", 1, 1.0),
        ("PowerSGD (r=2, ~16x)", 1, 16.0),
        ("DeMo (top-k DCT, ~32x)", 1, 32.0),
        ("DiLoCo (H=50, BF16)", 50, 1.0),
        ("DiLoCo (H=200, BF16)", 200, 1.0),
        ("DiLoCo (H=500, BF16)", 500, 1.0),
        ("DiLoCo (H=1000, BF16)", 1000, 1.0),
        ("DiLoCo-INT8 (H=500, ~1.94x)", 500, 1.94),
        ("DiLoCo-DCT-TopK (H=500, ~10.7x)", 500, 10.67),
    ]
    for label, H, c in configs:
        b_bw_only = breakeven_bandwidth_gbps(
            n_params=cluster.n_params,
            H=H,
            flops_per_step=cluster.flops_per_step,
            island_flops_per_s=cluster.island_tflops_sustained * 1e12,
            n_workers=n_workers,
            bytes_per_param=cluster.bytes_per_param,
            compression_ratio=c,
            latency_s=0.0,
            target_comm_fraction=target_eps,
        )
        b_wan = breakeven_bandwidth_gbps(
            n_params=cluster.n_params,
            H=H,
            flops_per_step=cluster.flops_per_step,
            island_flops_per_s=cluster.island_tflops_sustained * 1e12,
            n_workers=n_workers,
            bytes_per_param=cluster.bytes_per_param,
            compression_ratio=c,
            latency_s=40e-3,
            target_comm_fraction=target_eps,
        )
        rows.append(
            {
                "config": label,
                "H": H,
                "compression": c,
                "total_comm_reduction": float(H) * c,
                "B_star_ideal_gbps": b_bw_only,
                "B_star_wan_40ms_gbps": b_wan,
            }
        )
    return rows
