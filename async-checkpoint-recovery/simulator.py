"""Discrete-Event Monte-Carlo Reliability Simulator & Failure-Mode Micro-Simulators.

Simulates 30-day (720-hour) large-scale LLM training runs (1K-100K GPUs) with:
  - Exponential (Poisson) and Weibull (infant mortality beta=0.7, wear-out beta=1.3)
    failure arrival processes.
  - Correlated failure taxonomy: HBM ECC / NVLink node faults, rail-switch flaps,
    rack/power outages, and soft thermal/ECC-retry stragglers.
  - All 4 checkpoint/recovery architectures + dead-end failure modes.
  - Weight-tearing micro-simulator (naive async D2H vs double-buffered CoW).
  - Elastic-shrink convergence micro-simulator (naive shrink vs exact-batch).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from analytical_model import ClusterConfig, optimal_tau_lambert_w


@dataclass
class SimResult:
    arch: str
    n_gpus: int
    duration_days: float
    weibull_beta: float
    useful_time_s: float
    ckpt_stall_s: float
    backpressure_stall_s: float
    rollback_loss_s: float
    recovery_time_s: float
    straggler_slowdown_s: float
    hot_spare_frac: float
    n_hard_faults: int
    n_corr_rack_faults: int
    n_rail_flaps: int
    n_stragglers: int
    n_checkpoints_committed: int
    n_catastrophic_resets: int

    @property
    def total_wall_s(self) -> float:
        return self.duration_days * 86_400.0

    @property
    def raw_ettr(self) -> float:
        return self.useful_time_s / self.total_wall_s

    @property
    def effective_ettr(self) -> float:
        """Cluster-wide Goodput accounting for reserved hot-spare GPUs."""
        return (1.0 - self.hot_spare_frac) * self.raw_ettr

    def to_dict(self) -> Dict[str, float]:
        return {
            "arch": self.arch,
            "n_gpus": self.n_gpus,
            "duration_days": self.duration_days,
            "weibull_beta": self.weibull_beta,
            "raw_ettr": self.raw_ettr,
            "effective_ettr": self.effective_ettr,
            "useful_frac": self.useful_time_s / self.total_wall_s,
            "ckpt_stall_frac": self.ckpt_stall_s / self.total_wall_s,
            "backpressure_frac": self.backpressure_stall_s / self.total_wall_s,
            "rollback_frac": self.rollback_loss_s / self.total_wall_s,
            "recovery_frac": self.recovery_time_s / self.total_wall_s,
            "straggler_frac": self.straggler_slowdown_s / self.total_wall_s,
            "hot_spare_frac": self.hot_spare_frac,
            "n_hard_faults": self.n_hard_faults,
            "n_corr_rack_faults": self.n_corr_rack_faults,
            "n_rail_flaps": self.n_rail_flaps,
            "n_stragglers": self.n_stragglers,
            "n_checkpoints_committed": self.n_checkpoints_committed,
            "n_catastrophic_resets": self.n_catastrophic_resets,
        }


def _sample_weibull_interarrival(rng: np.random.Generator, mean_s: float, beta: float) -> float:
    """Sample inter-arrival time with mean `mean_s` and Weibull shape `beta`."""
    if abs(beta - 1.0) < 1e-9:
        return float(rng.exponential(mean_s))
    eta = mean_s / math.gamma(1.0 + 1.0 / beta)
    return float(eta * rng.weibull(beta))


def simulate_training_run(
    cfg: ClusterConfig,
    arch: str,
    duration_days: float = 30.0,
    seed: int = 42,
    weibull_beta: float = 1.0,
    tau_override_s: Optional[float] = None,
    hot_spare_frac: float = 0.01,
    evict_stragglers: bool = True,
    rack_aware_p2p: bool = True,
    enable_cold_pfs_tier: bool = True,
    enable_stragglers: bool = True,
) -> SimResult:
    """Run a discrete-event Monte-Carlo simulation of a large-scale training job."""
    rng = np.random.default_rng(seed)
    horizon_s = duration_days * 86_400.0
    lam = cfg.lambda_cluster
    mtbf_s = 1.0 / lam

    t_pfs_w = cfg.t_pfs_write_s()
    t_pfs_r = cfg.t_pfs_read_s()
    t_cold = cfg.t_cold_nccl_restart_s()
    t_insitu = cfg.t_insitu_rebind_s()
    t_p2p = cfg.t_rdma_p2p_s(replicas=2)
    t_p2p_load = t_p2p + 1.0

    if arch == "sync_pfs":
        t_snap = t_pfs_w
        t_flush = 0.0
        tau_target = (
            tau_override_s if tau_override_s is not None else optimal_tau_lambert_w(t_snap, lam)
        )
        tau_target = max(cfg.step_time_s, tau_target)
        use_p2p = False
        use_elastic = False
        actual_spare_frac = 0.0
    elif arch == "async_2stage":
        t_snap = 0.25 * cfg.t_d2h_raw_s() + 0.5
        t_flush = t_pfs_w
        if tau_override_s is not None:
            tau_target = max(cfg.step_time_s, tau_override_s)
        else:
            tau_target = max(t_flush, optimal_tau_lambert_w(t_snap, lam), cfg.step_time_s)
        use_p2p = False
        use_elastic = False
        actual_spare_frac = 0.0
    elif arch == "every_step_pfs":
        t_snap = 0.25 * cfg.t_d2h_raw_s() + 0.5
        t_flush = t_pfs_w
        tau_target = cfg.step_time_s
        use_p2p = False
        use_elastic = False
        actual_spare_frac = 0.0
    elif arch == "inmem_p2p":
        t_snap = 0.20 * cfg.t_d2h_raw_s() + 0.3
        t_flush = t_p2p
        if tau_override_s is not None:
            tau_target = max(cfg.step_time_s, tau_override_s)
        else:
            tau_target = max(t_p2p, optimal_tau_lambert_w(t_snap, lam), cfg.step_time_s)
        use_p2p = True
        use_elastic = False
        actual_spare_frac = 0.0
    elif arch == "elastic_hot_spare":
        t_snap = 0.20 * cfg.t_d2h_raw_s() + 0.3
        t_flush = t_p2p
        if tau_override_s is not None:
            tau_target = max(cfg.step_time_s, tau_override_s)
        else:
            tau_target = max(t_p2p, optimal_tau_lambert_w(t_snap, lam), cfg.step_time_s)
        use_p2p = True
        use_elastic = True
        actual_spare_frac = hot_spare_frac
    else:
        raise ValueError(f"Unknown arch: {arch}")

    tau_pfs_cold = max(1800.0, 2.0 * t_pfs_w)

    total_spare_nodes = (
        max(0, int(round(actual_spare_frac * cfg.n_gpus / cfg.gpus_per_node)))
        if use_elastic
        else 0
    )
    repair_done_times: List[float] = []
    mean_node_repair_s = 6.0 * 3600.0

    lam_strag = lam * cfg.straggler_rate_mult if enable_stragglers else 0.0
    next_strag_start = (
        float(rng.exponential(1.0 / lam_strag)) if lam_strag > 0.0 else float("inf")
    )
    strag_end = -1.0

    now = 0.0
    useful_committed_s = 0.0
    uncommitted_work_s = 0.0
    work_since_cold_pfs_s = 0.0
    flush_done_at = 0.0
    inflight_work_s = 0.0

    ckpt_stall_s = 0.0
    backpressure_stall_s = 0.0
    rollback_loss_s = 0.0
    recovery_time_s = 0.0
    straggler_slowdown_s = 0.0

    n_hard_faults = 0
    n_corr_rack_faults = 0
    n_rail_flaps = 0
    n_stragglers = 0
    n_checkpoints_committed = 0
    n_catastrophic_resets = 0

    next_fault_at = _sample_weibull_interarrival(rng, mtbf_s, weibull_beta)

    while now < horizon_s:
        if repair_done_times:
            repair_done_times = [t for t in repair_done_times if t > now]

        if inflight_work_s > 0.0 and now >= flush_done_at:
            useful_committed_s += inflight_work_s
            work_since_cold_pfs_s += inflight_work_s
            inflight_work_s = 0.0
            n_checkpoints_committed += 1
            if use_p2p and enable_cold_pfs_tier and work_since_cold_pfs_s >= tau_pfs_cold:
                work_since_cold_pfs_s = 0.0

        if now >= next_strag_start:
            n_stragglers += 1
            if use_elastic and evict_stragglers and len(repair_done_times) < total_spare_nodes:
                detect_extra = 3.0 * cfg.step_time_s * (cfg.straggler_slowdown - 1.0)
                evict_cost = t_insitu + t_p2p_load
                dt_evict = min(horizon_s - now, detect_extra + evict_cost)
                straggler_slowdown_s += dt_evict
                now += dt_evict
                repair_done_times.append(now + float(rng.exponential(mean_node_repair_s)))
                next_strag_start = now + float(rng.exponential(1.0 / lam_strag))
                continue
            else:
                dur = float(rng.exponential(cfg.straggler_mean_duration_s))
                strag_end = max(strag_end, now + dur)
                next_strag_start = now + float(rng.exponential(1.0 / lam_strag))

        in_straggler = now < strag_end
        speed_factor = (1.0 / cfg.straggler_slowdown) if in_straggler else 1.0

        work_rem = max(0.0, tau_target - uncommitted_work_s)
        wall_to_ckpt = work_rem / speed_factor

        t_ckpt_trigger = now + wall_to_ckpt
        next_event = min(horizon_s, next_fault_at, t_ckpt_trigger, next_strag_start)
        if in_straggler:
            next_event = min(next_event, strag_end)

        dt = max(0.0, next_event - now)
        if dt > 0.0:
            useful_done = dt * speed_factor
            uncommitted_work_s += useful_done
            straggler_slowdown_s += dt - useful_done
            now = next_event

        if now >= horizon_s:
            break

        if inflight_work_s > 0.0 and now >= flush_done_at:
            useful_committed_s += inflight_work_s
            work_since_cold_pfs_s += inflight_work_s
            inflight_work_s = 0.0
            n_checkpoints_committed += 1
            if use_p2p and enable_cold_pfs_tier and work_since_cold_pfs_s >= tau_pfs_cold:
                work_since_cold_pfs_s = 0.0

        if abs(now - next_fault_at) <= 1e-9 or now >= next_fault_at:
            n_hard_faults += 1
            u = float(rng.random())
            is_corr_rack = u < cfg.p_corr_rack
            is_rail_flap = (not is_corr_rack) and (u < cfg.p_corr_rack + cfg.p_rail_flap)
            if is_corr_rack:
                n_corr_rack_faults += 1
            elif is_rail_flap:
                n_rail_flaps += 1

            lost_s = uncommitted_work_s + inflight_work_s
            uncommitted_work_s = 0.0
            inflight_work_s = 0.0
            flush_done_at = now

            if not use_p2p:
                rec_s = t_cold + t_pfs_r
            else:
                if is_corr_rack or (not rack_aware_p2p and is_rail_flap):
                    if enable_cold_pfs_tier:
                        lost_s += work_since_cold_pfs_s
                        useful_committed_s = max(0.0, useful_committed_s - work_since_cold_pfs_s)
                        work_since_cold_pfs_s = 0.0
                        rec_s = t_cold + t_pfs_r
                    else:
                        n_catastrophic_resets += 1
                        lost_s += useful_committed_s
                        useful_committed_s = 0.0
                        work_since_cold_pfs_s = 0.0
                        rec_s = t_cold + t_pfs_r
                else:
                    if use_elastic:
                        nodes_needed = 4 if is_rail_flap else 1
                        avail_spares = total_spare_nodes - len(repair_done_times)
                        if avail_spares >= nodes_needed:
                            rec_s = t_insitu + t_p2p_load
                            for _ in range(nodes_needed):
                                repair_done_times.append(
                                    now + float(rng.exponential(mean_node_repair_s))
                                )
                        else:
                            rec_s = t_cold + t_p2p_load
                    else:
                        rec_s = t_cold + t_p2p_load

            rollback_loss_s += lost_s

            next_fault_at = now + _sample_weibull_interarrival(rng, mtbf_s, weibull_beta)
            while now < horizon_s:
                rec_end = now + rec_s
                if next_fault_at < rec_end and next_fault_at < horizon_s:
                    recovery_time_s += next_fault_at - now
                    now = next_fault_at
                    n_hard_faults += 1
                    next_fault_at = now + _sample_weibull_interarrival(rng, mtbf_s, weibull_beta)
                else:
                    dt_rec = min(horizon_s - now, rec_s)
                    recovery_time_s += dt_rec
                    now += dt_rec
                    break
            continue

        if uncommitted_work_s >= tau_target - 1e-6:
            if inflight_work_s > 0.0 and flush_done_at > now:
                bp_wait = flush_done_at - now
                if now + bp_wait >= next_fault_at:
                    dt_bp = min(horizon_s - now, next_fault_at - now)
                    backpressure_stall_s += dt_bp
                    now += dt_bp
                    continue
                dt_bp = min(horizon_s - now, bp_wait)
                backpressure_stall_s += dt_bp
                now += dt_bp
                if now >= horizon_s:
                    break
                useful_committed_s += inflight_work_s
                work_since_cold_pfs_s += inflight_work_s
                inflight_work_s = 0.0
                n_checkpoints_committed += 1
                if use_p2p and enable_cold_pfs_tier and work_since_cold_pfs_s >= tau_pfs_cold:
                    work_since_cold_pfs_s = 0.0

            if now + t_snap >= next_fault_at:
                dt_st = min(horizon_s - now, next_fault_at - now)
                ckpt_stall_s += dt_st
                now += dt_st
                continue

            dt_st = min(horizon_s - now, t_snap)
            ckpt_stall_s += dt_st
            now += dt_st
            if now >= horizon_s:
                break

            if t_flush <= 0.0:
                useful_committed_s += uncommitted_work_s
                uncommitted_work_s = 0.0
                n_checkpoints_committed += 1
            else:
                inflight_work_s = uncommitted_work_s
                uncommitted_work_s = 0.0
                flush_done_at = now + t_flush

    return SimResult(
        arch=arch,
        n_gpus=cfg.n_gpus,
        duration_days=duration_days,
        weibull_beta=weibull_beta,
        useful_time_s=useful_committed_s,
        ckpt_stall_s=ckpt_stall_s,
        backpressure_stall_s=backpressure_stall_s,
        rollback_loss_s=rollback_loss_s,
        recovery_time_s=recovery_time_s,
        straggler_slowdown_s=straggler_slowdown_s,
        hot_spare_frac=actual_spare_frac,
        n_hard_faults=n_hard_faults,
        n_corr_rack_faults=n_corr_rack_faults,
        n_rail_flaps=n_rail_flaps,
        n_stragglers=n_stragglers,
        n_checkpoints_committed=n_checkpoints_committed,
        n_catastrophic_resets=n_catastrophic_resets,
    )


def simulate_weight_tearing(
    n_layers: int = 32,
    params_per_layer: int = 128,
    d2h_chunks_per_step: int = 8,
    seed: int = 7,
) -> Dict[str, float]:
    """Deterministic micro-simulator of naive async D2H weight tearing vs double-buffered CoW."""
    rng = np.random.default_rng(seed)
    dim = n_layers * params_per_layer
    w_true = rng.normal(0.0, 1.0, size=dim)
    w_t = w_true + rng.normal(0.0, 0.2, size=dim)
    step_delta = rng.normal(0.0, 0.05, size=dim)

    cow_snapshot = w_t.copy()

    w_live = w_t.copy()
    naive_snapshot = np.empty_like(w_t)
    layer_idx = 0
    step_num = 0
    while layer_idx < n_layers:
        end_layer = min(n_layers, layer_idx + d2h_chunks_per_step)
        s0 = layer_idx * params_per_layer
        s1 = end_layer * params_per_layer
        naive_snapshot[s0:s1] = w_live[s0:s1]
        step_num += 1
        w_live = w_live - 0.15 * (w_live - w_true) + step_delta * (0.5 ** step_num)
        layer_idx = end_layer

    cow_err_vs_t = float(np.max(np.abs(cow_snapshot - w_t)))
    naive_err_vs_t = float(np.max(np.abs(naive_snapshot - w_t)))
    naive_err_vs_final = float(np.max(np.abs(naive_snapshot - w_live)))
    corrupted_layers = int(
        sum(
            1
            for l in range(n_layers)
            if np.max(
                np.abs(
                    naive_snapshot[l * params_per_layer : (l + 1) * params_per_layer]
                    - w_t[l * params_per_layer : (l + 1) * params_per_layer]
                )
            )
            > 1e-12
        )
    )

    def _boundary_energy(w: np.ndarray) -> float:
        e = 0.0
        for l in range(n_layers - 1):
            a = w[l * params_per_layer : (l + 1) * params_per_layer]
            b = w[(l + 1) * params_per_layer : (l + 2) * params_per_layer]
            at = w_true[l * params_per_layer : (l + 1) * params_per_layer]
            bt = w_true[(l + 1) * params_per_layer : (l + 2) * params_per_layer]
            e += float(np.mean((b - a - (bt - at)) ** 2))
        return e / (n_layers - 1)

    return {
        "n_layers": n_layers,
        "cow_max_abs_err": cow_err_vs_t,
        "naive_max_abs_err_vs_step_t": naive_err_vs_t,
        "naive_max_abs_err_vs_final": naive_err_vs_final,
        "naive_corrupted_layers": corrupted_layers,
        "naive_corrupted_frac": corrupted_layers / n_layers,
        "cow_boundary_energy": _boundary_energy(cow_snapshot),
        "naive_boundary_energy": _boundary_energy(naive_snapshot),
    }


def simulate_elastic_shrink_convergence(
    steps: int = 800,
    dim: int = 64,
    base_dp_replicas: int = 16,
    base_lr: float = 0.12,
    grad_noise_std: float = 2.0,
    seed: int = 123,
) -> Dict[str, float]:
    """Compare convergence under constant-LR plateau + final cooldown:
      1. Exact global batch (hot-spare swap or ElasWave microbatch resizing): DP=16 constant.
      2. Zero hot-spare naive elastic shrinking without LR/batch rescaling: DP drops
         16 -> 10 -> 6 during outages while keeping fixed `base_lr`, causing 2.5x+ excess
         steady-state stochastic risk (and effective throughput loss).
      3. Elastic shrinking WITH proportional LR rescaling (salvage baseline).
    """
    rng = np.random.default_rng(seed)
    eigvals = np.geomspace(1.0, 12.0, dim)
    w_init = rng.normal(0.0, 1.0, size=dim)
    unit_noise = rng.normal(0.0, 1.0, size=(steps, dim))

    # Outage schedule: active DP shrinks from 16 -> 10 (steps 150..450) -> 6 (450..800)
    dp_schedule = np.full(steps, base_dp_replicas, dtype=int)
    dp_schedule[150:450] = 10
    dp_schedule[450:800] = 6

    def _run(mode: str) -> float:
        w = w_init.copy()
        losses = []
        for t in range(steps):
            # Constant-LR plateau (typical WSD LLM schedule before cooldown)
            lr_sched = base_lr if t < int(0.85 * steps) else base_lr * (
                0.35 + 0.65 * (steps - t) / (0.15 * steps)
            )
            d_active = base_dp_replicas if mode == "exact_batch" else int(dp_schedule[t])
            noise = unit_noise[t] * (grad_noise_std / math.sqrt(d_active))
            grad = eigvals * w + noise
            if mode == "naive_shrink":
                lr = lr_sched
            elif mode == "rescaled_shrink":
                lr = lr_sched * (d_active / base_dp_replicas)
            else:
                lr = lr_sched
            w = w - lr * grad
            if t >= steps - 100:
                losses.append(float(0.5 * np.mean(eigvals * (w ** 2))))
        return float(np.mean(losses))

    loss_exact = _run("exact_batch")
    loss_naive = _run("naive_shrink")
    loss_rescaled = _run("rescaled_shrink")
    avg_dp_ratio = float(np.mean(dp_schedule) / base_dp_replicas)

    return {
        "loss_exact_batch": loss_exact,
        "loss_naive_shrink": loss_naive,
        "loss_rescaled_shrink": loss_rescaled,
        "naive_loss_ratio": loss_naive / max(1e-12, loss_exact),
        "rescaled_loss_ratio": loss_rescaled / max(1e-12, loss_exact),
        "naive_excess_loss": loss_naive - loss_exact,
        "avg_active_dp_ratio": avg_dp_ratio,
    }
