"""Thorough pytest suite for `gpu-thermal-throttling-clock-governor` (`SyncGov-ThermalDVFS`)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    RackConfig,
    analytical_edp_opt_freq_ghz,
    power_active_w,
    run_benchmark_scenarios,
    simulate_fleet,
)


def test_cubic_power_scaling_exact() -> None:
    cfg = RackConfig()
    f = np.array([1.0, 2.0])
    p = power_active_w(f, cfg)
    dyn1 = p[0] - cfg.p_stat_w
    dyn2 = p[1] - cfg.p_stat_w
    assert math.isclose(dyn2 / dyn1, 8.0, rel_tol=1e-12)


def test_analytical_edp_optimum_is_global_min() -> None:
    cfg = RackConfig()
    f_star = analytical_edp_opt_freq_ghz(cfg)
    edp_star = (cfg.k_dyn_w_per_ghz3 * f_star**3 + cfg.p_stat_w) / (f_star**2)
    for f in np.linspace(0.8, 2.4, 81):
        edp_f = (cfg.k_dyn_w_per_ghz3 * f**3 + cfg.p_stat_w) / (f**2)
        assert edp_star <= edp_f + 1e-12


@pytest.mark.parametrize("num_gpus", [16, 32, 64])
def test_syncgov_zero_throttling_and_zero_barrier_jitter(num_gpus: int) -> None:
    cfg = RackConfig(name=f"{num_gpus}gpu", num_gpus=num_gpus)
    sg = simulate_fleet("syncgov_thermal_dvfs", cfg)
    assert sg.throttle_events == 0
    assert math.isclose(sg.barrier_jitter_pct, 0.0, abs_tol=1e-9)
    assert math.isclose(sg.mean_barrier_jitter_ms, 0.0, abs_tol=1e-9)
    assert sg.max_junction_temp_c <= cfg.t_target_c + 0.05


def test_syncgov_dominates_edp_across_all_scenarios() -> None:
    for name, rmap in run_benchmark_scenarios():
        sg = rmap["syncgov_thermal_dvfs"]
        for other_name in ("uncapped_boost", "static_conservative", "per_gpu_dvfs"):
            other = rmap[other_name]
            assert sg.edp_j_s_per_mtok < other.edp_j_s_per_mtok, (
                f"{name}: SyncGov EDP {sg.edp_j_s_per_mtok:.3f} not < {other_name} {other.edp_j_s_per_mtok:.3f}"
            )


def test_syncgov_beats_uncapped_boost_on_both_throughput_and_energy() -> None:
    for name, rmap in run_benchmark_scenarios():
        ub = rmap["uncapped_boost"]
        sg = rmap["syncgov_thermal_dvfs"]
        assert sg.effective_throughput_tok_s > 1.13 * ub.effective_throughput_tok_s
        assert sg.joules_per_token < 0.76 * ub.joules_per_token
        assert ub.throttle_events >= 30


def test_per_gpu_dvfs_suffers_persistent_barrier_jitter_and_energy_waste() -> None:
    for name, rmap in run_benchmark_scenarios():
        pg = rmap["per_gpu_dvfs"]
        sg = rmap["syncgov_thermal_dvfs"]
        assert pg.barrier_jitter_pct >= 15.0
        assert pg.joules_per_token > 1.22 * sg.joules_per_token


def test_static_conservative_loses_significant_throughput() -> None:
    cfg = RackConfig(name="64gpu_standard", num_gpus=64)
    sc = simulate_fleet("static_conservative", cfg)
    sg = simulate_fleet("syncgov_thermal_dvfs", cfg)
    assert sc.throttle_events == 0
    assert sc.effective_throughput_tok_s < 0.80 * sg.effective_throughput_tok_s


def test_graveyard_aggressive_open_loop_lock_triggers_sawtooth() -> None:
    cfg = RackConfig(name="64gpu_standard", num_gpus=64)
    aggr = simulate_fleet("syncgov_thermal_dvfs", cfg, aggressive_lock_ghz=1.85)
    assert aggr.throttle_events >= 15
    assert aggr.barrier_jitter_pct >= 10.0


def test_deterministic_reproducibility() -> None:
    cfg = RackConfig(name="64gpu_standard", num_gpus=64)
    r1 = simulate_fleet("syncgov_thermal_dvfs", cfg)
    r2 = simulate_fleet("syncgov_thermal_dvfs", cfg)
    assert r1 == r2
