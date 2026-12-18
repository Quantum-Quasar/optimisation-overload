"""Discrete-event Monte Carlo simulator for Correlated Spot/Preemptible GPU Training.

Evaluates 7 policies head-to-head on identical correlated Hawkes + Weibull AZ-wave traces:
  1. `pure_ondemand`: Strong expensive baseline (0% preemption, 99.8% goodput, 1.00x OD price).
  2. `correlated_spot_mdp_elastic`: Novel Algorithm 1 + Algorithm 2 (`CorrelatedSpot-MDP-Elastic`
     + `MultiAZ-CorrSpread`, auto-selecting Pareto-optimal M* AZs, 30s-notice async cross-AZ
     peer-drain, Bellman OD fallback).
  3. `heuristic_threshold_spot`: Strong non-MDP elastic spot baseline (default M=4 AZs, 30s
     async drain, reactive fixed-threshold OD fallback, static 20-min periodic checkpointing).
  4. `dead_end_young_daly_poisson`: Dead End 1 — Young-Daly Poisson checkpoint interval ignoring
     30s notice drain and Hawkes burst clustering.
  5. `dead_end_static_fixed_rank`: Dead End 2 — Static fixed-world-size (N_req = N) spot training
     that stalls the entire cluster whenever any 1 of N nodes is preempted (periodic PFS only).
  6. `dead_end_sync_pfs_30s_notice`: Dead End 3 — Synchronous PFS emergency checkpointing on the
     30s cloud preemption notice window (SIGKILLed mid-write under wave contention).
  7. `dead_end_single_az_spot`: Dead End 4 — Placing 100% of spot nodes in a single AZ (M=1)
     suffering 80% simultaneous eviction waves (receiver fan-in saturation + 40-min wave droughts).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from eviction_models import (
    ClusterConfig,
    EvictionEvent,
    EvictionWaveParams,
    HawkesIntensityFilter,
    async_peer_drain_time_s,
    cross_az_comm_overhead,
    generate_correlated_eviction_trace,
    sync_pfs_checkpoint_time_s,
    young_daly_interval_s,
)
from mdp_solver import (
    BellmanPolicy,
    optimize_multi_az_corr_spread,
    solve_correlated_spot_mdp,
)


@dataclass
class SimulationMetrics:
    policy_name: str
    completed: bool
    deadline_met: bool
    wall_time_hrs: float
    useful_node_hrs: float
    total_cost_usd: float
    cost_per_useful_gpu_hr: float
    goodput_pct: float
    od_fallback_frac_pct: float
    emergency_drain_success_pct: float
    rollback_loss_node_hrs: float
    stall_hrs: float
    n_eviction_events: int
    n_sigkill_corrupted_ckpts: int


def simulate_policy_once(
    policy_name: str,
    cfg: ClusterConfig,
    params: EvictionWaveParams,
    events: List[EvictionEvent],
    bellman_policy: Optional[BellmanPolicy] = None,
    n_azs_override: Optional[int] = None,
) -> SimulationMetrics:
    """Run a single deterministic discrete-event simulation for one policy on one trace."""
    m_az = n_azs_override if n_azs_override is not None else cfg.n_azs
    max_sim_hrs = cfg.deadline_hrs * 3.0

    is_pure_od = policy_name == "pure_ondemand"
    is_mdp = policy_name == "correlated_spot_mdp_elastic"
    is_heuristic = policy_name == "heuristic_threshold_spot"
    is_young_daly = policy_name == "dead_end_young_daly_poisson"
    is_static_rank = policy_name == "dead_end_static_fixed_rank"
    is_sync_pfs_notice = policy_name == "dead_end_sync_pfs_30s_notice"
    is_single_az = policy_name == "dead_end_single_az_spot"

    if is_single_az:
        m_az = 1

    comm_eff = 1.0 if is_pure_od else (1.0 - cross_az_comm_overhead(m_az))
    n_min = cfg.n_nodes if is_static_rank else cfg.n_min_nodes

    if is_young_daly:
        mean_hawkes_rate_per_hr = (
            m_az * params.hawkes_mu_per_hr / max(0.05, 1.0 - params.hawkes_branching_eta)
            + m_az * params.az_wave_rate_per_hr
            + cfg.n_nodes * params.unannounced_fail_per_node_hr
        )
        delta_yd_s = sync_pfs_checkpoint_time_s(cfg.n_nodes // 4, cfg)
        tau_ckpt_s = young_daly_interval_s(delta_yd_s, mean_hawkes_rate_per_hr / 3600.0)
        exposed_periodic_stall_s = delta_yd_s
    elif is_sync_pfs_notice or is_static_rank:
        tau_ckpt_s = 1800.0
        exposed_periodic_stall_s = sync_pfs_checkpoint_time_s(cfg.n_nodes // 4, cfg)
    elif is_pure_od:
        tau_ckpt_s = 1800.0
        exposed_periodic_stall_s = 4.0
    else:
        tau_ckpt_s = 1200.0
        exposed_periodic_stall_s = 4.0

    reprov_ready_hr = np.zeros(cfg.n_nodes, dtype=np.float64)
    ev_idx = 0
    n_events = len(events)

    hawkes_filter = HawkesIntensityFilter(
        mu_per_hr=params.hawkes_mu_per_hr * m_az,
        eta=params.hawkes_branching_eta,
        gamma_per_hr=params.hawkes_decay_per_hr,
    )

    t_hr = 0.0
    dt_hr = 1.0 / 12.0  # 5-minute control tick
    useful_work = 0.0
    work_since_ckpt = 0.0
    time_since_ckpt_s = 0.0
    total_cost_usd = 0.0
    spot_node_hrs_billed = 0.0
    od_node_hrs_billed = 0.0
    rollback_loss = 0.0
    stall_hrs = 0.0
    n_noticed = 0
    n_drain_ok = 0
    n_sigkill_corrupt = 0
    ev_count = 0
    cluster_stall_until_hr = 0.0

    while useful_work < cfg.target_useful_node_hrs - 1e-6 and t_hr < max_sim_hrs:
        t_next = min(t_hr + dt_hr, max_sim_hrs)
        step_dt = t_next - t_hr

        avail_spot = 0 if is_pure_od else int(np.sum(reprov_ready_hr <= t_hr))
        hawkes_filter.advance(t_hr, 0)
        h_regime = hawkes_filter.regime()

        rem_work = max(0.0, cfg.target_useful_node_hrs - useful_work)
        rem_time = max(1e-6, cfg.deadline_hrs - t_hr)

        if is_pure_od:
            k_od = cfg.n_nodes
        elif is_static_rank:
            k_od = 0
        elif is_mdp and bellman_policy is not None:
            k_od = bellman_policy.query_od_nodes(
                rem_work, rem_time, h_regime, avail_spot, cfg, n_azs_override=m_az
            )
            tau_ckpt_s = bellman_policy.ckpt_interval_by_regime_s[h_regime]
        elif is_heuristic or is_young_daly or is_sync_pfs_notice or is_single_az:
            req_rate = rem_work / rem_time
            if req_rate >= cfg.n_nodes * 0.88:
                k_od = cfg.n_nodes - avail_spot
            elif avail_spot < n_min:
                k_od = n_min - avail_spot
            else:
                k_od = 0
        else:
            k_od = 0

        active_nodes = min(cfg.n_nodes, avail_spot + k_od)

        tick_events: List[EvictionEvent] = []
        if not is_pure_od:
            while ev_idx < n_events and events[ev_idx].time_hr < t_next:
                tick_events.append(events[ev_idx])
                ev_idx += 1

        if active_nodes < n_min or t_hr < cluster_stall_until_hr:
            stalled_dur = step_dt if active_nodes < n_min else min(step_dt, cluster_stall_until_hr - t_hr)
            stall_hrs += stalled_dur
            productive_dur = max(0.0, step_dt - stalled_dur)
        else:
            productive_dur = step_dt

        if productive_dur > 0.0 and active_nodes >= n_min:
            prod_s = productive_dur * 3600.0
            time_since_ckpt_s += prod_s
            n_periodic = int(time_since_ckpt_s // tau_ckpt_s)
            if n_periodic > 0:
                ckpt_stall_s = min(prod_s, n_periodic * exposed_periodic_stall_s)
                prod_s = max(0.0, prod_s - ckpt_stall_s)
                stall_hrs += ckpt_stall_s / 3600.0
                time_since_ckpt_s = time_since_ckpt_s % tau_ckpt_s
                work_since_ckpt = 0.0
            gained = (prod_s / 3600.0) * active_nodes * comm_eff
            if useful_work + gained >= cfg.target_useful_node_hrs:
                frac_used = (cfg.target_useful_node_hrs - useful_work) / max(1e-12, gained)
                actual_dt = step_dt * frac_used
                useful_work = cfg.target_useful_node_hrs
                work_since_ckpt += gained * frac_used
                spot_node_hrs_billed += avail_spot * actual_dt
                od_node_hrs_billed += k_od * actual_dt
                total_cost_usd += (
                    avail_spot * cfg.p_spot_node_hr + k_od * cfg.p_ondemand_node_hr
                ) * actual_dt
                t_hr += actual_dt
                break
            useful_work += gained
            work_since_ckpt += gained

        spot_node_hrs_billed += avail_spot * step_dt
        od_node_hrs_billed += k_od * step_dt
        total_cost_usd += (
            avail_spot * cfg.p_spot_node_hr + k_od * cfg.p_ondemand_node_hr
        ) * step_dt

        for ev in tick_events:
            hit_nodes = [n for n in ev.evicted_nodes if reprov_ready_hr[n] <= ev.time_hr]
            if not hit_nodes:
                continue
            ev_count += 1
            hawkes_filter.advance(ev.time_hr, len(hit_nodes))

            alive_before = int(np.sum(reprov_ready_hr <= ev.time_hr))
            surviving_after = max(0, alive_before - len(hit_nodes))

            down_hr = (cfg.wave_drought_s if ev.is_wave else cfg.reprovision_delay_s) / 3600.0
            for n in hit_nodes:
                reprov_ready_hr[n] = max(reprov_ready_hr[n], ev.time_hr + down_hr)

            if ev.has_notice:
                n_noticed += 1
                if is_young_daly or is_static_rank:
                    drain_ok = False
                elif is_sync_pfs_notice:
                    t_pfs_s = sync_pfs_checkpoint_time_s(len(hit_nodes), cfg)
                    drain_ok = t_pfs_s <= cfg.notice_window_s
                    if not drain_ok:
                        n_sigkill_corrupt += 1
                else:
                    t_drain_s = async_peer_drain_time_s(
                        cfg,
                        cross_az=(m_az > 1),
                        n_evicting=len(hit_nodes),
                        n_surviving=surviving_after + k_od,
                    )
                    drain_ok = t_drain_s <= cfg.notice_window_s
                    if not drain_ok:
                        n_sigkill_corrupt += 1
            else:
                drain_ok = False

            if drain_ok:
                n_drain_ok += 1
                lost = min(work_since_ckpt, (cfg.step_time_s / 3600.0) * active_nodes * comm_eff)
                useful_work = max(0.0, useful_work - lost)
                rollback_loss += lost
                work_since_ckpt = 0.0
                time_since_ckpt_s = 0.0
            else:
                lost = work_since_ckpt
                useful_work = max(0.0, useful_work - lost)
                rollback_loss += lost
                work_since_ckpt = 0.0
                time_since_ckpt_s = 0.0

            if is_static_rank:
                restart_hr = (cfg.cold_restart_s / 3600.0) + down_hr
                cluster_stall_until_hr = max(cluster_stall_until_hr, ev.time_hr + restart_hr)
            else:
                rebind_hr = cfg.elastic_rebind_s / 3600.0
                cluster_stall_until_hr = max(cluster_stall_until_hr, ev.time_hr + rebind_hr)

        t_hr = t_next

    completed = useful_work >= cfg.target_useful_node_hrs - 1e-4
    deadline_met = completed and (t_hr <= cfg.deadline_hrs + 1e-6)
    total_gpu_hrs_useful = max(1e-9, useful_work * cfg.gpus_per_node)
    cost_per_useful_gpu_hr = total_cost_usd / total_gpu_hrs_useful
    goodput_pct = 100.0 * useful_work / max(1e-9, t_hr * cfg.n_nodes)
    total_billed = max(1e-9, spot_node_hrs_billed + od_node_hrs_billed)
    od_frac_pct = 100.0 * od_node_hrs_billed / total_billed
    drain_succ_pct = 100.0 * (n_drain_ok / n_noticed) if n_noticed > 0 else 100.0

    return SimulationMetrics(
        policy_name=policy_name,
        completed=completed,
        deadline_met=deadline_met,
        wall_time_hrs=t_hr,
        useful_node_hrs=useful_work,
        total_cost_usd=total_cost_usd,
        cost_per_useful_gpu_hr=cost_per_useful_gpu_hr,
        goodput_pct=goodput_pct,
        od_fallback_frac_pct=od_frac_pct,
        emergency_drain_success_pct=drain_succ_pct,
        rollback_loss_node_hrs=rollback_loss,
        stall_hrs=stall_hrs,
        n_eviction_events=ev_count,
        n_sigkill_corrupted_ckpts=n_sigkill_corrupt,
    )


def run_benchmark_suite(
    cfg: ClusterConfig = ClusterConfig(),
    params: EvictionWaveParams = EvictionWaveParams(),
    n_seeds: int = 16,
    base_seed: int = 20261218,
) -> Dict[str, Dict[str, float]]:
    """Run all 7 policies across `n_seeds` correlated eviction traces and aggregate metrics."""
    maz_opt = optimize_multi_az_corr_spread(cfg, params)
    m_star = maz_opt.optimal_n_azs
    bellman_policy = solve_correlated_spot_mdp(cfg, params, n_azs_override=m_star)

    policy_names = [
        "pure_ondemand",
        "correlated_spot_mdp_elastic",
        "heuristic_threshold_spot",
        "dead_end_young_daly_poisson",
        "dead_end_static_fixed_rank",
        "dead_end_sync_pfs_30s_notice",
        "dead_end_single_az_spot",
    ]
    accum: Dict[str, List[SimulationMetrics]] = {p: [] for p in policy_names}

    for s in range(n_seeds):
        seed = base_seed + s * 97
        trace_mstar = generate_correlated_eviction_trace(
            cfg, params, horizon_hrs=cfg.deadline_hrs * 3.0, seed=seed, n_azs_override=m_star
        )
        trace_default = generate_correlated_eviction_trace(
            cfg, params, horizon_hrs=cfg.deadline_hrs * 3.0, seed=seed, n_azs_override=cfg.n_azs
        )
        params_1az = EvictionWaveParams(
            hawkes_mu_per_hr=params.hawkes_mu_per_hr * cfg.n_azs,
            hawkes_branching_eta=params.hawkes_branching_eta,
            hawkes_decay_per_hr=params.hawkes_decay_per_hr,
            az_wave_rate_per_hr=params.az_wave_rate_per_hr * 2.0,
            az_wave_evict_frac=params.az_wave_evict_frac,
            cross_az_corr=0.0,
            unannounced_fail_per_node_hr=params.unannounced_fail_per_node_hr,
            weibull_beta=params.weibull_beta,
        )
        trace_1az = generate_correlated_eviction_trace(
            cfg, params_1az, horizon_hrs=cfg.deadline_hrs * 3.0, seed=seed, n_azs_override=1
        )

        for pname in policy_names:
            if pname == "correlated_spot_mdp_elastic":
                m = simulate_policy_once(
                    pname, cfg, params, trace_mstar,
                    bellman_policy=bellman_policy, n_azs_override=m_star
                )
            elif pname == "dead_end_single_az_spot":
                m = simulate_policy_once(pname, cfg, params, trace_1az, n_azs_override=1)
            else:
                m = simulate_policy_once(pname, cfg, params, trace_default)
            accum[pname].append(m)

    summary: Dict[str, Dict[str, float]] = {}
    od_cost_per_gpu_hr = float(
        np.mean([r.cost_per_useful_gpu_hr for r in accum["pure_ondemand"]])
    )
    for pname in policy_names:
        runs = accum[pname]
        mean_cost_gpu_hr = float(np.mean([r.cost_per_useful_gpu_hr for r in runs]))
        summary[pname] = {
            "mean_cost_per_useful_gpu_hr": mean_cost_gpu_hr,
            "cost_ratio_vs_od": mean_cost_gpu_hr / max(1e-9, od_cost_per_gpu_hr),
            "savings_vs_od_pct": 100.0 * (1.0 - mean_cost_gpu_hr / max(1e-9, od_cost_per_gpu_hr)),
            "mean_total_cost_usd": float(np.mean([r.total_cost_usd for r in runs])),
            "mean_goodput_pct": float(np.mean([r.goodput_pct for r in runs])),
            "mean_wall_time_hrs": float(np.mean([r.wall_time_hrs for r in runs])),
            "deadline_met_pct": 100.0 * float(np.mean([1.0 if r.deadline_met else 0.0 for r in runs])),
            "mean_od_fallback_pct": float(np.mean([r.od_fallback_frac_pct for r in runs])),
            "mean_drain_success_pct": float(np.mean([r.emergency_drain_success_pct for r in runs])),
            "mean_rollback_node_hrs": float(np.mean([r.rollback_loss_node_hrs for r in runs])),
            "mean_stall_hrs": float(np.mean([r.stall_hrs for r in runs])),
            "mean_sigkill_corrupt": float(np.mean([r.n_sigkill_corrupted_ckpts for r in runs])),
        }
    return summary
