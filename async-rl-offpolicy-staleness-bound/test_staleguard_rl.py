"""Pytest test suite for `async-rl-offpolicy-staleness-bound` (9 thorough tests)."""

from __future__ import annotations

import os
import sys

import pytest

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from sim import (  # noqa: E402
    RLClusterConfig,
    compute_optimal_cadence_k,
    run_gpu_scale_sweep,
    simulate_rl_run,
)


@pytest.mark.parametrize("gpus", [64, 128, 256, 512])
def test_staleguard_bounds_kl_and_is_variance(gpus: int):
    """StaleGuard-AsyncRL must strictly enforce tau <= tau_max, max_kl <= kl_safe_budget, and Var <= c_bar^2."""
    cfg = RLClusterConfig(total_gpus=gpus)
    res = simulate_rl_run(cfg, "staleguard_async")

    assert res.max_staleness_tau <= cfg.tau_max + 1e-12
    assert res.max_kl_drift <= cfg.kl_safe_budget
    assert res.is_variance <= cfg.c_bar ** 2
    assert res.final_reward >= 0.95
    assert res.converged


@pytest.mark.parametrize("gpus", [64, 128, 256, 512])
def test_staleguard_eliminates_sync_bubbles(gpus: int):
    """StaleGuard-AsyncRL must achieve >=2.8x speedup and >=80% GPU utilization vs Synchronous PPO/GRPO."""
    cfg = RLClusterConfig(total_gpus=gpus)
    sync_m = simulate_rl_run(cfg, "sync_ppo_grpo")
    sg_m = simulate_rl_run(cfg, "staleguard_async")

    assert sync_m.mean_staleness_tau == 0.0
    assert sync_m.gpu_utilization < 0.32
    assert sg_m.gpu_utilization > 0.80
    assert sync_m.step_time_ms / sg_m.step_time_ms >= 2.85
    assert abs(sg_m.final_reward - sync_m.final_reward) < 0.02


def test_unbounded_async_triggers_kl_collapse():
    """Unbounded Async RL (no staleness cap) must breach KL safe budget and fail to converge."""
    for gpus in (64, 256, 512):
        cfg = RLClusterConfig(total_gpus=gpus)
        unb = simulate_rl_run(cfg, "unbounded_async")
        assert unb.max_kl_drift > cfg.kl_safe_budget * 10.0
        assert unb.final_reward < 0.10
        assert not unb.converged


def test_naive_unclipped_is_variance_explosion():
    """Unclipped sequence-level IS must blow up variance past c_bar^2 and fail convergence."""
    for gpus in (64, 128, 256, 512):
        cfg = RLClusterConfig(total_gpus=gpus)
        unclip = simulate_rl_run(cfg, "naive_unclipped_is")
        sg = simulate_rl_run(cfg, "staleguard_async")
        assert unclip.is_variance > cfg.c_bar ** 2
        assert unclip.is_variance > sg.is_variance * 100.0
        assert not unclip.converged


def test_optimal_cadence_k_star_tradeoff():
    """Optimal cadence K* beats overly frequent K=1 at high sync overhead and overly stale K=16."""
    cfg = RLClusterConfig(total_gpus=512, base_sync_ms=80.0, stale_cost_lambda_ms=14.0)
    k_star = compute_optimal_cadence_k(cfg)
    assert k_star >= 2

    m_k1 = simulate_rl_run(cfg, "staleguard_async", cadence_override=1)
    m_kstar = simulate_rl_run(cfg, "staleguard_async", cadence_override=k_star)
    assert m_kstar.step_time_ms < m_k1.step_time_ms
    assert m_kstar.converged

    # Overly lazy cadence K=16 without cap (unbounded) collapses KL
    m_lazy = simulate_rl_run(cfg, "unbounded_async", cadence_override=16)
    assert m_lazy.max_kl_drift > cfg.kl_safe_budget * 20.0
    assert not m_lazy.converged


def test_scale_sweep_monotonic_speedup_with_gpus():
    """As cluster scales from 64 to 512 GPUs, straggler bubbles worsen so StaleGuard speedup grows monotonically."""
    rows = run_gpu_scale_sweep()
    speedups = [r["speedup_vs_sync"] for r in rows]
    assert len(rows) == 4
    assert speedups[0] < speedups[1] < speedups[2] < speedups[3]
    assert speedups[0] >= 2.90
    assert speedups[-1] >= 3.60


def test_determinism_across_repeated_runs():
    """Repeated simulation calls with identical seed must produce bit-identical metrics."""
    cfg = RLClusterConfig(total_gpus=256)
    r1 = simulate_rl_run(cfg, "staleguard_async", seed=2026)
    r2 = simulate_rl_run(cfg, "staleguard_async", seed=2026)
    assert r1 == r2
