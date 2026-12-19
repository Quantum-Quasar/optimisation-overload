"""Unit and invariant tests for moe-dynamic-capacity-elastic-ep."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from cluster_model import (  # noqa: E402
    ClusterConfig,
    ideal_uniform_step_ms,
    migration_breakeven_rounds,
    peak_hbm_gb,
)
from policies import (  # noqa: E402
    ElasticEPShadowMigPolicy,
    OverprovC2PadPolicy,
    StaticC1DropPolicy,
    StaticEPLBPolicy,
    make_unbounded_replica_policy,
    make_zero_hysteresis_policy,
)
from simulator import run_benchmark_suite, run_trace  # noqa: E402
from workloads import (  # noqa: E402
    generate_domain_shift_trace,
    generate_noisy_oscillation_trace,
    generate_zipf_burst_trace,
)


def test_cluster_config_hbm_and_breakeven() -> None:
    cfg = ClusterConfig(num_gpus=64)
    assert cfg.primary_experts_per_gpu == 4
    assert peak_hbm_gb(cfg.max_shadow_slots_per_gpu, cfg) <= cfg.hbm_cap_gb
    assert peak_hbm_gb(cfg.max_shadow_slots_per_gpu + 1, cfg) > cfg.hbm_cap_gb
    assert migration_breakeven_rounds(56.0, 20.0) == 3
    assert ideal_uniform_step_ms(cfg) > 0.0


def test_workloads_exact_token_conservation_and_determinism() -> None:
    cfg = ClusterConfig(num_gpus=64)
    t1 = generate_domain_shift_trace(cfg, steps_per_phase=10, seed=42)
    t2 = generate_domain_shift_trace(cfg, steps_per_phase=10, seed=42)
    assert len(t1) == len(t2)
    for s1, s2 in zip(t1, t2):
        assert int(s1.expert_loads.sum()) == cfg.total_token_assignments
        assert np.array_equal(s1.expert_loads, s2.expert_loads)


@pytest.mark.parametrize("num_gpus", [64, 128, 256])
def test_elastic_ep_zero_drop_and_hbm_bound_across_scales(num_gpus: int) -> None:
    cfg = ClusterConfig(num_gpus=num_gpus)
    trace = generate_domain_shift_trace(cfg, steps_per_phase=12, seed=42)
    el = run_trace(cfg, ElasticEPShadowMigPolicy(cfg), trace)
    ep = run_trace(cfg, StaticEPLBPolicy(cfg, rebalance_interval=25), trace)
    c1 = run_trace(cfg, StaticC1DropPolicy(cfg), trace)

    assert el.conservation_error == 0
    assert el.drop_rate == 0.0
    assert not el.hbm_oom
    assert el.peak_hbm_gb <= cfg.hbm_cap_gb
    assert el.mean_step_ms < ep.mean_step_ms / 8.0
    assert el.quality_loss_delta < c1.quality_loss_delta / 10.0


def test_graveyard_hard_c1_drop_spike() -> None:
    cfg = ClusterConfig(num_gpus=64)
    trace = generate_zipf_burst_trace(cfg, s_start=0.0, s_burst=1.6, warmup_steps=4, burst_steps=16, seed=42)
    c1 = run_trace(cfg, StaticC1DropPolicy(cfg), trace)
    c2 = run_trace(cfg, OverprovC2PadPolicy(cfg), trace)
    el = run_trace(cfg, ElasticEPShadowMigPolicy(cfg), trace)

    assert c1.conservation_error == 0
    assert c2.conservation_error == 0
    assert c1.drop_rate > 0.60
    assert c2.drop_rate > 0.50
    assert el.drop_rate == 0.0


def test_graveyard_zero_hysteresis_thrashing() -> None:
    cfg = ClusterConfig(num_gpus=64)
    trace = generate_noisy_oscillation_trace(cfg, num_steps=32, seed=42)
    el = run_trace(cfg, ElasticEPShadowMigPolicy(cfg), trace)
    zh = run_trace(cfg, make_zero_hysteresis_policy(cfg), trace)

    assert el.total_migrations == 0
    assert el.total_thrashing_events == 0
    assert zh.total_thrashing_events > 200
    assert zh.mean_step_ms > el.mean_step_ms * 1.5


def test_graveyard_unbounded_replica_hbm_oom() -> None:
    cfg = ClusterConfig(num_gpus=64)
    trace = generate_zipf_burst_trace(cfg, s_start=0.0, s_burst=1.6, warmup_steps=6, burst_steps=20, seed=42)
    unb = run_trace(cfg, make_unbounded_replica_policy(cfg), trace)
    assert unb.hbm_oom
    assert unb.peak_hbm_gb > cfg.hbm_cap_gb


def test_benchmark_suite_deterministic() -> None:
    r1 = run_benchmark_suite(seed=42)
    r2 = run_benchmark_suite(seed=42)
    assert r1.keys() == r2.keys()
    for k in r1:
        for p in r1[k]:
            assert r1[k][p] == r2[k][p]
