"""Unit and numerical-parity tests for `nvlink-c2c-grace-blackwell-offload/`."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulator import (
    GraceBlackwellConfig,
    exact_adamw_and_moe_parity_fp32,
    simulate_c2c_async_adamw,
    simulate_c2c_zipf_hotcold_moe,
    simulate_demand_paged_c2c_noprefetch,
    simulate_pcie5_naive_offload,
    zipf_hot_fraction,
)


def test_exact_adamw_and_moe_parity():
    rel_adamw, rel_moe = exact_adamw_and_moe_parity_fp32(seed=77)
    assert rel_adamw < 1e-13
    assert rel_moe < 1e-13


def test_c2c_hotcold_moe_beats_demand_paged_f2():
    cfg = GraceBlackwellConfig(expert_params_m=32.0, tokens_per_step=65_536, hot_experts_pinned=32, num_experts=128)
    c1 = simulate_c2c_zipf_hotcold_moe(cfg)
    f2 = simulate_demand_paged_c2c_noprefetch(cfg)
    assert f2["total_moe_ms"] / c1["total_moe_ms"] > 1.70
    assert c1["hbm_savings_x"] == pytest.approx(4.0)


def test_c2c_async_adamw_beats_pcie5_f1():
    cfg = GraceBlackwellConfig()
    c2 = simulate_c2c_async_adamw(cfg)
    f1 = simulate_pcie5_naive_offload(cfg)
    assert f1["opt_step_ms"] / c2["opt_step_ms"] > 2.05
    assert c2["opt_hbm_gb"] == 0.0
    assert c2["opt_grace_lpddr_gb"] == 216.0


def test_zipf_routing_concentrates_hot_experts():
    frac_zipf = zipf_hot_fraction(128, 32, alpha=1.2)
    frac_unif = zipf_hot_fraction(128, 32, alpha=0.0)
    assert frac_zipf > 0.80
    assert frac_unif == pytest.approx(0.25)


def test_uniform_routing_breaks_at_hotcold_overlap():
    # Regime boundary: uniform routing (alpha=0.0) lowers hot token compute fraction to 25%,
    # exposing C2C cold-expert prefetch latency instead of hiding it behind hot compute.
    cfg_unif = GraceBlackwellConfig(
        expert_params_m=32.0, tokens_per_step=65_536, hot_experts_pinned=32, num_experts=128, zipf_alpha=0.0
    )
    c1_unif = simulate_c2c_zipf_hotcold_moe(cfg_unif)
    assert c1_unif["hot_token_fraction"] == pytest.approx(0.25)
    assert c1_unif["t_c2c_prefetch_ms"] > c1_unif["t_hot_comp_ms"]
