"""Unit and numerical-parity tests for `spot-preemptible-training-mdp`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from eviction_models import (
    ClusterConfig,
    EvictionWaveParams,
    HawkesIntensityFilter,
    async_peer_drain_time_s,
    generate_correlated_eviction_trace,
    multi_az_capacity_variance,
    multi_az_variance_reduction_ratio,
    static_vs_elastic_survival_prob,
    sync_pfs_checkpoint_time_s,
    young_daly_interval_s,
)
from mdp_solver import optimize_multi_az_corr_spread, solve_correlated_spot_mdp
from simulator import simulate_policy_once


def test_async_peer_drain_vs_sync_pfs_notice_window() -> None:
    cfg = ClusterConfig()
    # Multi-AZ 80% 1-AZ wave: 13 evicting -> 51 surviving => fan-in <= 1
    t_multi = async_peer_drain_time_s(cfg, cross_az=True, n_evicting=13, n_surviving=51)
    assert t_multi < cfg.notice_window_s
    # Single-AZ 80% wave: 51 evicting -> 13 surviving => fan-in ~ 3.92x > 30s
    t_single = async_peer_drain_time_s(cfg, cross_az=False, n_evicting=51, n_surviving=13)
    assert t_single > cfg.notice_window_s
    # Sync PFS exceeds 30s notice window as soon as >= 8 nodes flush simultaneously
    assert sync_pfs_checkpoint_time_s(8, cfg) > cfg.notice_window_s
    assert sync_pfs_checkpoint_time_s(16, cfg) > 2.5 * cfg.notice_window_s


def test_static_vs_elastic_survival_dominance() -> None:
    for n_nodes in [16, 32, 64, 128]:
        p_st, p_el = static_vs_elastic_survival_prob(n_nodes, 0.98, n_nodes // 2)
        assert p_el > p_st
    # Strict monotone decay in world size for static fixed-rank
    p16, _ = static_vs_elastic_survival_prob(16, 0.98, 8)
    p64, _ = static_vs_elastic_survival_prob(64, 0.98, 32)
    assert p64 < p16


def test_multi_az_variance_reduction_exact_parity() -> None:
    rho = 0.05
    sig2 = 0.20
    var1 = multi_az_capacity_variance(np.array([1.0]), sig2, rho)
    for m in [2, 3, 4, 6]:
        w = np.full(m, 1.0 / m)
        varm = multi_az_capacity_variance(w, sig2, rho)
        assert np.isclose(var1 / varm, multi_az_variance_reduction_ratio(m, rho), rtol=1e-12, atol=1e-12)
        # Equal weights strictly beat concentrated weights (e.g., 70% in AZ0)
        w_skew = np.full(m, 0.30 / (m - 1))
        w_skew[0] = 0.70
        assert varm < multi_az_capacity_variance(w_skew, sig2, rho)


def test_hawkes_intensity_filter_regimes() -> None:
    hf = HawkesIntensityFilter(mu_per_hr=1.0, eta=0.72, gamma_per_hr=30.0)
    assert hf.regime() == 0
    # Inject a burst of 2 events -> intensity jumps into Wave-Storm
    lam = hf.advance(0.01, n_events=2)
    assert lam > 40.0 and hf.regime() == 2
    # After 1 hour of quiet (30 decay constants), decays back to Calm
    lam_calm = hf.advance(1.01, n_events=0)
    assert np.isclose(lam_calm, 1.0, atol=1e-6) and hf.regime() == 0


def test_bellman_mdp_exact_residual_and_deadline_guard() -> None:
    cfg = ClusterConfig()
    params = EvictionWaveParams()
    pol = solve_correlated_spot_mdp(cfg, params, n_azs_override=2)
    assert pol.max_bellman_residual < 1e-9
    # When remaining work == 0, OD nodes == 0
    assert pol.query_od_nodes(0.0, 10.0, 2, 32, cfg, n_azs_override=2) == 0
    # When 1 hour remains and 60 node-hrs of work remain with only 32 spot nodes, must top up
    k_od = pol.query_od_nodes(60.0, 1.0, 2, 32, cfg, n_azs_override=2)
    assert 32 + k_od >= 60


def test_multi_az_corr_spread_buddy_ring_and_zero_wave_limit() -> None:
    cfg = ClusterConfig()
    params = EvictionWaveParams()
    maz = optimize_multi_az_corr_spread(cfg, params)
    assert maz.optimal_n_azs >= 2
    assert len(maz.buddy_ring) == cfg.n_nodes
    assert len(set(maz.buddy_ring.values())) == cfg.n_nodes
    for node_id, buddy_id in maz.buddy_ring.items():
        assert (node_id % maz.optimal_n_azs) != (buddy_id % maz.optimal_n_azs)

    # Degenerate zero-wave regime: M*=1 wins (avoids cross-AZ comm overhead)
    params_zero = EvictionWaveParams(az_wave_rate_per_hr=0.0, az_wave_evict_frac=0.0)
    maz_zero = optimize_multi_az_corr_spread(cfg, params_zero)
    assert maz_zero.optimal_n_azs == 1


def test_deterministic_trace_and_single_run_parity() -> None:
    cfg = ClusterConfig()
    params = EvictionWaveParams()
    tr1 = generate_correlated_eviction_trace(cfg, params, horizon_hrs=200.0, seed=42, n_azs_override=2)
    tr2 = generate_correlated_eviction_trace(cfg, params, horizon_hrs=200.0, seed=42, n_azs_override=2)
    assert len(tr1) == len(tr2) and len(tr1) > 50
    assert all(e1.time_hr == e2.time_hr and e1.evicted_nodes == e2.evicted_nodes for e1, e2 in zip(tr1, tr2))

    pol = solve_correlated_spot_mdp(cfg, params, n_azs_override=2)
    m_mdp = simulate_policy_once("correlated_spot_mdp_elastic", cfg, params, tr1, bellman_policy=pol, n_azs_override=2)
    m_od = simulate_policy_once("pure_ondemand", cfg, params, tr1)
    assert m_mdp.deadline_met and m_od.deadline_met
    assert m_mdp.cost_per_useful_gpu_hr < m_od.cost_per_useful_gpu_hr * 0.36
    assert m_mdp.n_sigkill_corrupted_ckpts == 0


def test_young_daly_interval_formula() -> None:
    assert np.isclose(young_daly_interval_s(100.0, 1.0 / 3600.0), np.sqrt(2.0 * 100.0 * 3600.0), rtol=1e-12)
