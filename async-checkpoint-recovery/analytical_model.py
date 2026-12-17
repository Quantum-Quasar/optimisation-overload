"""Exact Analytical Reliability & Goodput Theory for Large-Scale LLM Training.

Covers:
1. Exact Renewal-Reward ETTR (Goodput) under Poisson failures (including nested
   failures during recovery) and closed-form Lambert-W optimal checkpoint
   interval tau*.
2. Young (1974) & Daly (2006) first-order approximations and their breakdown at
   16K-100K GPU scale.
3. Synchronous PFS checkpointing with cluster-scale NCCL restart & PFS
   contention scaling.
4. Asynchronous 2-stage D2H + background PFS flush (CheckFreq / TorchSnapshot)
   with exact host-RAM/PFS backpressure wall when tau < t_flush.
5. Two-tier In-Memory Peer-to-Peer Redundant Checkpointing (Gemini /
   ByteCheckpoint) + cold PFS tier for correlated rack/power failures.
6. Elastic Hot-Spare + In-Situ Communicator Rebinding + Straggler Eviction
   (MegaScale / ElasWave / AccelPact) with optimal spare fraction rho*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

from scipy.special import lambertw


@dataclass(frozen=True)
class ClusterConfig:
    """Hardware and model parameters for a large-scale frontier LLM training cluster."""

    n_gpus: int
    mtbf_gpu_hours: float = 50_000.0  # ~5.7 yr/GPU -> 3.125h cluster MTBF @ 16K GPUs (Llama 3 regime)
    gpus_per_node: int = 8
    nodes_per_rack: int = 8  # 64 GPUs per rack
    # Model & checkpoint state (frontier ~750B-1T LLM, deduplicated FSDP/ZeRO-3 AdamW)
    ckpt_total_gb: float = 12_000.0  # 12 TB unique model + AdamW optimizer state
    ckpt_per_gpu_gb: float = 40.0  # per-GPU local HBM state shard (GB)
    step_time_s: float = 4.0  # healthy synchronous training step duration (s)
    # Bandwidths
    pcie_d2h_gbps: float = 40.0  # effective PCIe Gen5 D2H per GPU (GB/s)
    rdma_p2p_gbps: float = 40.0  # effective 400G IB/RoCE RDMA per GPU (GB/s)
    pfs_base_bw_gbps: float = 80.0  # aggregate PFS write bandwidth (GB/s)
    pfs_read_factor: float = 1.25  # PFS read is slightly faster than write
    # Correlated fault & straggler fractions
    p_corr_rack: float = 0.03  # fraction of hard faults that are rack/power correlated
    p_rail_flap: float = 0.07  # fraction of hard faults that are rail-switch flaps (4 nodes)
    straggler_rate_mult: float = 0.65  # straggler events relative to hard-fault rate
    straggler_slowdown: float = 1.45  # step time multiplier during unmitigated straggler
    straggler_mean_duration_s: float = 1800.0  # 30 min if unmitigated

    @property
    def lambda_cluster(self) -> float:
        """Cluster hard-failure rate (events / second) under independent GPU model."""
        return self.n_gpus / (self.mtbf_gpu_hours * 3600.0)

    @property
    def cluster_mtbf_s(self) -> float:
        return 1.0 / self.lambda_cluster

    def pfs_effective_bw_gbps(self) -> float:
        """PFS aggregate bandwidth with metadata/lock contention at >8K GPUs."""
        scale_ratio = max(1.0, self.n_gpus / 8_192.0)
        return self.pfs_base_bw_gbps / (1.0 + 0.18 * math.log2(scale_ratio))

    def t_pfs_write_s(self) -> float:
        return self.ckpt_total_gb / self.pfs_effective_bw_gbps()

    def t_pfs_read_s(self) -> float:
        return self.ckpt_total_gb / (self.pfs_effective_bw_gbps() * self.pfs_read_factor)

    def t_d2h_raw_s(self) -> float:
        return self.ckpt_per_gpu_gb / self.pcie_d2h_gbps

    def t_rdma_p2p_s(self, replicas: int = 2) -> float:
        # Ring replication of k-1 remote copies over RDMA + metadata barrier
        return (replicas - 1) * (self.ckpt_per_gpu_gb / self.rdma_p2p_gbps) + 0.5

    def t_cold_nccl_restart_s(self) -> float:
        """Cold job teardown + Slurm/K8s reschedule + NCCL/IB init scaling with N_GPU."""
        # Empirically ~115s at 1K GPUs, ~250s at 16K, ~420s at 100K (O(log N) + linear tail)
        return 75.0 + 30.0 * math.log2(max(2, self.n_gpus / 256.0)) + 0.0014 * self.n_gpus

    def t_insitu_rebind_s(self) -> float:
        """AccelPact / ElasWave in-situ NCCL communicator rebind + hot-spare swap."""
        # Preserves torch.compile graphs and healthy ranks: ~6s at 1K, ~14s at 100K
        return 4.0 + 1.15 * math.log2(max(2, self.n_gpus / 256.0))


def ettr_exact(
    tau_s: float,
    delta_s: float,
    recovery_s: float,
    lam: float,
    nested_recovery_failures: bool = True,
) -> float:
    """Exact Renewal-Reward Effective Training Time Ratio (ETTR / Goodput).

    Under Poisson failure rate `lam` (1/s), useful compute interval `tau_s`,
    exposed checkpoint stall `delta_s`, and recovery time `recovery_s`:
      - With nested failures during recovery:
            ETTR = (lam * tau) / (exp(lam * R) * (exp(lam * (tau + delta)) - 1))
      - With non-failing deterministic recovery:
            ETTR = (lam * tau) / ((1 + lam * R) * (exp(lam * (tau + delta)) - 1))
    """
    if tau_s <= 0.0:
        return 0.0
    if lam <= 0.0:
        return tau_s / (tau_s + delta_s)
    x = lam * (tau_s + delta_s)
    if x > 700.0 or lam * recovery_s > 700.0:
        return 0.0
    rec_factor = math.exp(lam * recovery_s) if nested_recovery_failures else (1.0 + lam * recovery_s)
    denom = rec_factor * math.expm1(x)
    if denom <= 0.0:
        return 0.0
    return (lam * tau_s) / denom


def optimal_tau_lambert_w(delta_s: float, lam: float) -> float:
    """Exact optimal checkpoint interval tau* maximizing exact Renewal-Reward ETTR.

    Derived by setting d/dtau [ tau / (exp(lam*(tau+delta)) - 1) ] = 0:
        tau* = (1 / lam) * (1 + W_0(-exp(-(1 + lam * delta))))
    where W_0 is the principal branch of the Lambert W function.
    """
    if delta_s <= 0.0:
        return 0.0
    if lam <= 0.0:
        return float("inf")
    arg = -math.exp(-(1.0 + lam * delta_s))
    w0 = float(lambertw(arg, k=0).real)
    return max(0.0, (1.0 + w0) / lam)


def optimal_tau_young(delta_s: float, lam: float) -> float:
    """Young (1974) first-order optimal checkpoint interval: sqrt(2 * delta / lam)."""
    if delta_s <= 0.0 or lam <= 0.0:
        return 0.0
    return math.sqrt(2.0 * delta_s / lam)


def optimal_tau_daly(delta_s: float, lam: float) -> float:
    """Daly (2006) first-order optimal checkpoint interval: sqrt(2 * delta / lam) - delta."""
    if delta_s <= 0.0 or lam <= 0.0:
        return 0.0
    return max(1e-6, math.sqrt(2.0 * delta_s / lam) - delta_s)


def ettr_young_daly_approx(tau_s: float, delta_s: float, recovery_s: float, lam: float) -> float:
    """First-order Young-Daly Goodput approximation (ignores O(lam^2) & nested recovery)."""
    if tau_s <= 0.0:
        return 0.0
    cycle = tau_s + delta_s
    waste_ratio = (delta_s / tau_s) + lam * (cycle / 2.0 + recovery_s) * (cycle / tau_s)
    return 1.0 / (1.0 + waste_ratio)


def architecture_analytical_metrics(
    cfg: ClusterConfig,
    arch: str,
    tau_override_s: float | None = None,
    hot_spare_frac: float = 0.01,
    evict_stragglers: bool = True,
) -> Dict[str, float]:
    """Compute analytical ETTR and breakdown for each checkpoint/recovery architecture."""
    lam = cfg.lambda_cluster
    t_pfs_w = cfg.t_pfs_write_s()
    t_pfs_r = cfg.t_pfs_read_s()
    t_cold = cfg.t_cold_nccl_restart_s()
    t_insitu = cfg.t_insitu_rebind_s()
    t_p2p_load = cfg.t_rdma_p2p_s(replicas=2) + 1.0

    # Unmitigated straggler steady-state throughput multiplier
    lam_strag = lam * cfg.straggler_rate_mult
    p_strag_active = 1.0 - math.exp(-lam_strag * cfg.straggler_mean_duration_s)
    strag_eff_no_evict = 1.0 / (1.0 + p_strag_active * (cfg.straggler_slowdown - 1.0))

    if arch == "sync_pfs":
        delta = t_pfs_w
        rec = t_cold + t_pfs_r
        tau = tau_override_s if tau_override_s is not None else optimal_tau_lambert_w(delta, lam)
        tau = max(cfg.step_time_s, tau)
        raw_ettr = ettr_exact(tau, delta, rec, lam, nested_recovery_failures=True)
        eff_ettr = raw_ettr * strag_eff_no_evict
        return {
            "arch": arch,
            "n_gpus": cfg.n_gpus,
            "tau_s": tau,
            "delta_s": delta,
            "recovery_s": rec,
            "raw_ettr": raw_ettr,
            "straggler_factor": strag_eff_no_evict,
            "spare_factor": 1.0,
            "effective_ettr": eff_ettr,
            "backpressure_stall_s": 0.0,
        }

    elif arch == "async_2stage":
        t_snap = 0.25 * cfg.t_d2h_raw_s() + 0.5
        t_flush = t_pfs_w
        rec = t_cold + t_pfs_r
        if tau_override_s is not None:
            tau = max(cfg.step_time_s, tau_override_s)
        else:
            tau_ideal = optimal_tau_lambert_w(t_snap, lam)
            tau = max(t_flush, tau_ideal, cfg.step_time_s)
        backpressure = max(0.0, t_flush - tau)
        delta_eff = t_snap + backpressure
        p_inflight = min(1.0, t_flush / max(1e-6, tau + delta_eff))
        rec_eff = rec + p_inflight * tau
        raw_ettr = ettr_exact(tau, delta_eff, rec_eff, lam, nested_recovery_failures=True)
        eff_ettr = raw_ettr * strag_eff_no_evict
        return {
            "arch": arch,
            "n_gpus": cfg.n_gpus,
            "tau_s": tau,
            "delta_s": delta_eff,
            "recovery_s": rec_eff,
            "raw_ettr": raw_ettr,
            "straggler_factor": strag_eff_no_evict,
            "spare_factor": 1.0,
            "effective_ettr": eff_ettr,
            "backpressure_stall_s": backpressure,
        }

    elif arch == "inmem_p2p":
        t_snap = 0.20 * cfg.t_d2h_raw_s() + 0.3
        t_p2p = cfg.t_rdma_p2p_s(replicas=2)
        tau_fast = (
            max(cfg.step_time_s, tau_override_s)
            if tau_override_s is not None
            else max(t_p2p, optimal_tau_lambert_w(t_snap, lam), cfg.step_time_s)
        )
        backpressure = max(0.0, t_p2p - tau_fast)
        delta_eff = t_snap + backpressure
        tau_pfs = max(1800.0, 2.0 * t_pfs_w)
        rec_local = t_cold + t_p2p_load
        rec_corr = t_cold + t_pfs_r + 0.5 * tau_pfs
        rec_weighted = (1.0 - cfg.p_corr_rack) * rec_local + cfg.p_corr_rack * rec_corr
        raw_ettr = ettr_exact(tau_fast, delta_eff, rec_weighted, lam, nested_recovery_failures=True)
        eff_ettr = raw_ettr * strag_eff_no_evict
        return {
            "arch": arch,
            "n_gpus": cfg.n_gpus,
            "tau_s": tau_fast,
            "delta_s": delta_eff,
            "recovery_s": rec_weighted,
            "raw_ettr": raw_ettr,
            "straggler_factor": strag_eff_no_evict,
            "spare_factor": 1.0,
            "effective_ettr": eff_ettr,
            "backpressure_stall_s": backpressure,
        }

    elif arch == "elastic_hot_spare":
        t_snap = 0.20 * cfg.t_d2h_raw_s() + 0.3
        t_p2p = cfg.t_rdma_p2p_s(replicas=2)
        tau_fast = (
            max(cfg.step_time_s, tau_override_s)
            if tau_override_s is not None
            else max(t_p2p, optimal_tau_lambert_w(t_snap, lam), cfg.step_time_s)
        )
        backpressure = max(0.0, t_p2p - tau_fast)
        delta_eff = t_snap + backpressure

        # Spare pool demand includes:
        #   - single-node faults (1 node) + rail flaps (4 nodes)
        #   - evicted straggler nodes (1 node) while undergoing diagnostics/cooling
        # Mean node repair / re-qualification time: 6 hours
        spare_nodes = max(0, int(round(hot_spare_frac * cfg.n_gpus / cfg.gpus_per_node)))
        mean_node_repair_s = 6.0 * 3600.0
        avg_nodes_per_hard_fault = (1.0 - cfg.p_rail_flap) * 1.0 + cfg.p_rail_flap * 4.0
        node_drain_rate = lam * avg_nodes_per_hard_fault + (lam_strag if evict_stragglers else 0.0)
        expected_busy_spares = node_drain_rate * mean_node_repair_s

        if spare_nodes == 0:
            p_spare_exhausted = 1.0
        else:
            # Poisson upper-tail P(Pois(mu) >= spare_nodes)
            p_ok = 0.0
            term = math.exp(-expected_busy_spares)
            for k in range(spare_nodes):
                p_ok += term
                term *= expected_busy_spares / (k + 1)
            p_spare_exhausted = max(0.0, 1.0 - p_ok)

        tau_pfs = max(1800.0, 2.0 * t_pfs_w)
        rec_fast = t_insitu + t_p2p_load
        rec_cold = t_cold + t_pfs_r + 0.5 * tau_pfs
        p_fallback_cold = cfg.p_corr_rack + (1.0 - cfg.p_corr_rack) * p_spare_exhausted
        rec_weighted = (1.0 - p_fallback_cold) * rec_fast + p_fallback_cold * rec_cold

        if evict_stragglers and spare_nodes > 0:
            detect_s = 3.0 * cfg.step_time_s
            evict_s = t_insitu + t_p2p_load
            # If spares are exhausted, straggler is not evicted and incurs unmitigated slowdown
            strag_overhead_rate = (1.0 - p_spare_exhausted) * lam_strag * (
                detect_s * (cfg.straggler_slowdown - 1.0) + evict_s
            )
            strag_factor = (
                (1.0 - p_spare_exhausted) / (1.0 + strag_overhead_rate)
                + p_spare_exhausted * strag_eff_no_evict
            )
        else:
            strag_factor = strag_eff_no_evict

        raw_ettr = ettr_exact(tau_fast, delta_eff, rec_weighted, lam, nested_recovery_failures=True)
        spare_factor = 1.0 - hot_spare_frac
        eff_ettr = raw_ettr * strag_factor * spare_factor
        return {
            "arch": arch,
            "n_gpus": cfg.n_gpus,
            "tau_s": tau_fast,
            "delta_s": delta_eff,
            "recovery_s": rec_weighted,
            "raw_ettr": raw_ettr,
            "straggler_factor": strag_factor,
            "spare_factor": spare_factor,
            "p_spare_exhausted": p_spare_exhausted,
            "effective_ettr": eff_ettr,
            "backpressure_stall_s": backpressure,
        }

    else:
        raise ValueError(f"Unknown architecture: {arch}")


def optimal_hot_spare_fraction(cfg: ClusterConfig) -> Tuple[float, Dict[str, float]]:
    """Find the optimal hot-spare fraction rho* maximizing cluster-wide effective ETTR."""
    best_rho = 0.0
    best_res = architecture_analytical_metrics(cfg, "elastic_hot_spare", hot_spare_frac=0.0)
    # Sweep from 0.0% to 5.0% in 0.25% increments
    for bps in range(25, 501, 25):
        rho = bps / 10_000.0
        res = architecture_analytical_metrics(cfg, "elastic_hot_spare", hot_spare_frac=rho)
        if res["effective_ettr"] > best_res["effective_ettr"]:
            best_rho = rho
            best_res = res
    return best_rho, best_res
