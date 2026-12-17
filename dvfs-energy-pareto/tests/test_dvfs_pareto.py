"""
Deterministic unit, physics-invariant, and verification tests for `dvfs-energy-pareto/`.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

PKG_DIR = Path(__file__).resolve().parent.parent


def _load_pkg():
    pkg_name = "dvfs_energy_pareto"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(PKG_DIR)]
        sys.modules[pkg_name] = pkg
    out = {}
    for name in ("gpu_power_model", "dvfs_simulator", "specdec_energy"):
        full = f"{pkg_name}.{name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, PKG_DIR / f"{name}.py")
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)
        out[name] = sys.modules[full]
    return out["gpu_power_model"], out["dvfs_simulator"], out["specdec_energy"]


gpm, sim, sd = _load_pkg()


# ----------------------------------------------------------------------
# 1. GPU Physics & Calibration Invariants
# ----------------------------------------------------------------------
@pytest.mark.parametrize("gpu", [gpm.H100_SXM, gpm.B200_SXM])
def test_gpu_tdp_calibration_and_vf_monotonicity(gpu):
    p_tot, p_dyn, p_stat, p_hbm = gpu.power_breakdown(gpu.f_max_mhz, u_sm=1.0, u_mem=0.65)
    assert math.isclose(p_tot, gpu.tdp_w, rel_tol=1e-6), f"TDP mismatch: {p_tot} vs {gpu.tdp_w}"
    assert p_dyn > 0 and p_stat > 0 and p_hbm > 0

    freqs = np.linspace(gpu.f_min_mhz, gpu.f_max_mhz, 25)
    volts = [gpu.voltage(float(f)) for f in freqs]
    powers = [gpu.total_power(float(f), u_sm=0.5, u_mem=0.5) for f in freqs]
    assert all(volts[i] <= volts[i + 1] + 1e-12 for i in range(len(volts) - 1))
    assert all(powers[i] < powers[i + 1] for i in range(len(powers) - 1))


def test_decode_zero_latency_dvfs_headroom():
    # Memory-bound decode (B=8, Llama-3-70B-FP8) achieves >35% energy cut at 0% latency overhead
    for gpu, min_sav in [(gpm.H100_SXM, 38.0), (gpm.B200_SXM, 35.0)]:
        max_m = gpm.evaluate_llm_step(gpu, gpm.LLAMA3_70B_FP8, gpu.f_max_mhz, batch_size=8, avg_kv_len=1024, phase="decode")
        opt_m = gpm.find_energy_optimal_frequency(gpu, gpm.LLAMA3_70B_FP8, batch_size=8, avg_kv_len=1024, phase="decode")
        assert max_m.regime == "memory_bound"
        assert opt_m.regime == "memory_bound"
        assert math.isclose(opt_m.t_step_ms, max_m.t_step_ms, rel_tol=1e-9)
        sav_pct = 100.0 * (1.0 - opt_m.energy_per_token_j / max_m.energy_per_token_j)
        assert sav_pct > min_sav


def test_underclock_past_roofline_ridge_inverts_energy():
    # Dead End #2: underclocking SM below f_ridge (~419 MHz at B=64) flips into compute-bound
    # and INCREASES both latency AND Joules/token!
    at_ridge = gpm.evaluate_llm_step(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, 420.0, batch_size=64, avg_kv_len=1024, phase="decode")
    below_ridge = gpm.evaluate_llm_step(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, 345.0, batch_size=64, avg_kv_len=1024, phase="decode")
    assert at_ridge.regime == "memory_bound"
    assert below_ridge.regime == "compute_bound"
    assert below_ridge.t_step_ms > at_ridge.t_step_ms * 1.15
    assert below_ridge.energy_per_token_j > at_ridge.energy_per_token_j * 1.05


# ----------------------------------------------------------------------
# 2. SLO-Aware DVFS & Queueing Simulator Verification
# ----------------------------------------------------------------------
def test_h100_dvfs_beats_static_power_cap_and_pareto_dominates():
    wcfg = sim.WorkloadConfig(
        n_requests=180,
        base_arrival_rps=2.0,
        burst_arrival_rps=6.5,
        burst_prob=0.25,
        prompt_mean_tokens=640,
        prompt_max_tokens=2048,
        output_mean_tokens=64,
        output_max_tokens=192,
        prefill_chunk_tokens=256,
        max_batch_size=32,
        slo_ttft_ms=420.0,
        slo_tpot_ms=65.0,
        seed=42,
    )
    r_max = sim.run_simulation(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, wcfg, sim.ControllerConfig(policy="max_clock", label="max_clock"))
    r_pl350 = sim.run_simulation(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, wcfg, sim.ControllerConfig(policy="static_power_cap", label="pl_350W", power_cap_w=350.0))
    r_phase = sim.run_simulation(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, wcfg, sim.ControllerConfig(policy="phase_aware_dvfs", label="phase_dvfs", switch_latency_ms=0.75))
    r_slo = sim.run_simulation(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, wcfg, sim.ControllerConfig(policy="slo_aware_dvfs", label="slo_dvfs", switch_latency_ms=0.05))

    # Phase-aware & SLO-aware save >24% energy with ~0% SLO degradation
    assert r_phase.joules_per_output_token < r_max.joules_per_output_token * 0.76
    assert r_slo.joules_per_output_token < r_max.joules_per_output_token * 0.73
    assert r_phase.joint_slo_attainment_pct >= r_max.joint_slo_attainment_pct - 1.0
    assert r_slo.joint_slo_attainment_pct >= r_max.joint_slo_attainment_pct - 1.0

    # Dead End #1: static_pl_350W burns MORE energy than phase/slo DVFS yet collapses SLO < 15%!
    assert r_pl350.joules_per_output_token > r_phase.joules_per_output_token
    assert r_pl350.p99_ttft_ms > r_max.p99_ttft_ms * 1.35
    assert r_pl350.joint_slo_attainment_pct < 15.0
    # Static power cap throttles the wrong phase (prefill < decode frequency!)
    assert r_pl350.avg_prefill_freq_mhz < r_pl350.avg_decode_freq_mhz

    # Static power cap is strictly Pareto-dominated on both TTFT and TPOT frontiers
    runs = [r_max, r_pl350, r_phase, r_slo]
    assert "pl_350W" not in [s.label for s in sim.compute_pareto_frontier(runs, "p99_ttft_ms")]
    assert "pl_350W" not in [s.label for s in sim.compute_pareto_frontier(runs, "p99_tpot_ms")]


def test_b200_slo_aware_dvfs_savings_and_slo():
    wcfg = sim.WorkloadConfig(
        n_requests=180,
        base_arrival_rps=4.8,
        burst_arrival_rps=15.0,
        burst_prob=0.25,
        prompt_mean_tokens=640,
        prompt_max_tokens=2048,
        output_mean_tokens=64,
        output_max_tokens=192,
        prefill_chunk_tokens=512,
        max_batch_size=32,
        slo_ttft_ms=220.0,
        slo_tpot_ms=40.0,
        seed=42,
    )
    r_max = sim.run_simulation(gpm.B200_SXM, gpm.LLAMA3_70B_FP8, wcfg, sim.ControllerConfig(policy="max_clock", label="max"))
    r_slo = sim.run_simulation(gpm.B200_SXM, gpm.LLAMA3_70B_FP8, wcfg, sim.ControllerConfig(policy="slo_aware_dvfs", label="slo"))
    r_pl500 = sim.run_simulation(gpm.B200_SXM, gpm.LLAMA3_70B_FP8, wcfg, sim.ControllerConfig(policy="static_power_cap", label="pl500", power_cap_w=500.0))

    assert r_max.joint_slo_attainment_pct == 100.0
    assert r_slo.joint_slo_attainment_pct >= 99.0
    assert r_slo.joules_per_output_token < r_max.joules_per_output_token * 0.72
    assert r_pl500.joint_slo_attainment_pct < 25.0


# ----------------------------------------------------------------------
# 3. Speculative-Decoding "Only Accepted Tokens Count" Energy Accounting
# ----------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 4, 6, 8])
@pytest.mark.parametrize("ratio", [1.05, 1.5, 2.2, 3.8])
def test_exact_polynomial_inversion_root_precision(k, ratio):
    alpha_star = sd.solve_inversion_alpha(ratio, k)
    if ratio >= k + 1:
        assert alpha_star is None
    else:
        assert alpha_star is not None
        assert 0.0 <= alpha_star <= 1.0
        assert math.isclose(sd.expected_accepted_tokens(alpha_star, k), ratio, rel_tol=1e-12, abs_tol=1e-12)


def test_expected_accepted_tokens_monte_carlo_parity():
    rng = np.random.default_rng(12345)
    alpha, k = 0.72, 5
    n_trials = 200_000
    # Draw K independent Bernoulli(alpha) accepts; accepted run stops at first rejection + 1 bonus token
    u = rng.random((n_trials, k))
    accepts = u < alpha
    # First False index gives number of accepted draft tokens; if all True, K draft tokens accepted
    all_true = np.all(accepts, axis=1)
    first_false = np.argmax(~accepts, axis=1)
    tau_samples = np.where(all_true, k, first_false) + 1
    mc_mean = float(np.mean(tau_samples))
    exact_mean = sd.expected_accepted_tokens(alpha, k)
    assert abs(mc_mean - exact_mean) < 0.015


def test_speedup_without_energy_savings_dead_zone_and_dvfs_upward_shift():
    # At B=32, K=5 (70B-FP8/8B-FP8, H100), alpha*_energy > alpha*_latency strictly
    ev_mid = sd.evaluate_specdec_point(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, gpm.LLAMA3_8B_FP8, batch_size=32, k=5, alpha=0.48, dvfs_mode="none")
    assert ev_mid.alpha_star_energy is not None and ev_mid.alpha_star_latency is not None
    assert ev_mid.alpha_star_energy > ev_mid.alpha_star_latency + 0.10
    assert ev_mid.in_speedup_without_energy_zone is True
    assert ev_mid.speedup > 1.0
    assert ev_mid.energy_savings_pct < 0.0

    # At B=64, K=4 and B=64, K=8, comparing against DVFS-optimized AR shifts alpha*_energy UPWARD
    for k in (4, 8):
        ev_none = sd.evaluate_specdec_point(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, gpm.LLAMA3_8B_FP8, batch_size=64, k=k, alpha=0.75, dvfs_mode="none")
        ev_both = sd.evaluate_specdec_point(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, gpm.LLAMA3_8B_FP8, batch_size=64, k=k, alpha=0.75, dvfs_mode="both_dvfs")
        assert ev_none.alpha_star_energy is not None and ev_both.alpha_star_energy is not None
        assert ev_both.alpha_star_energy > ev_none.alpha_star_energy + 0.04


def test_deterministic_reproducibility():
    wcfg = sim.WorkloadConfig(n_requests=60, seed=99)
    ccfg = sim.ControllerConfig(policy="slo_aware_dvfs", label="slo")
    r1 = sim.run_simulation(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, wcfg, ccfg)
    r2 = sim.run_simulation(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, wcfg, ccfg)
    assert r1 == r2
