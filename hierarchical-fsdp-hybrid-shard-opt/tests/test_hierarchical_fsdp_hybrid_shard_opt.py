"""Unit and numerical-parity tests for `hierarchical-fsdp-hybrid-shard-opt/`."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulator import (
    HSDPClusterConfig,
    evaluate_hsdp_factorization,
    exact_hsdp_gradient_parity_fp64,
    optimize_exact_hsdp,
)


def test_exact_fp64_hsdp_gradient_parity():
    for s in [2, 4, 8]:
        rel_l2 = exact_hsdp_gradient_parity_fp64(num_gpus=16, shard_size=s, param_dim=256, seed=99)
        assert rel_l2 < 1e-13


def test_exact_optimizer_selects_rack_aligned_s64():
    cfg = HSDPClusterConfig()
    s_opt, best, _ = optimize_exact_hsdp(cfg, overlapped_buckets=1)
    assert s_opt == 64
    assert int(best["replica_count"]) == 16
    assert best["feasible"] == 1.0


def test_flat_fsdp_hits_wan_cliff_falsified():
    cfg = HSDPClusterConfig()
    f1 = evaluate_hsdp_factorization(1024, cfg)
    c1 = evaluate_hsdp_factorization(64, cfg)
    assert f1["wan_gb_per_gpu"] / c1["wan_gb_per_gpu"] > 100.0
    assert f1["step_ms"] / c1["step_ms"] > 6.4


def test_ddp_and_node_only_oom_on_70b():
    cfg = HSDPClusterConfig()
    f2_ddp = evaluate_hsdp_factorization(1, cfg)
    f2_node = evaluate_hsdp_factorization(8, cfg)
    assert f2_ddp["feasible"] == 0.0
    assert f2_node["feasible"] == 0.0


def test_bucketed_hsdp_hides_wan_allreduce():
    cfg = HSDPClusterConfig()
    c1 = evaluate_hsdp_factorization(64, cfg, overlapped_buckets=1)
    c2 = evaluate_hsdp_factorization(64, cfg, overlapped_buckets=16)
    assert c2["exposed_comm_ms"] == pytest.approx(c1["exposed_comm_ms"] / 16.0, rel=1e-3)
    assert c2["step_ms"] < c1["step_ms"]


def test_small_model_regime_prefers_smaller_shard_if_no_cliff():
    # Regime check: for a 1000B model, S=64 OOMs (250 GB > 56 GB), forcing S >= 256 across WAN
    cfg_1t = HSDPClusterConfig(model_params_b=1000.0)
    s_opt, best, _ = optimize_exact_hsdp(cfg_1t)
    assert s_opt >= 512
    assert best["feasible"] == 1.0
