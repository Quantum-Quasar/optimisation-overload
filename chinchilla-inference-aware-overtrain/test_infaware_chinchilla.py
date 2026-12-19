"""Pytest suite for InfAware-Chinchilla (Wave 30)."""

from __future__ import annotations

import pathlib
import re
import subprocess

import pytest

from sim import (
    DEFAULT_L_TARGET,
    DEFAULT_PARAMS,
    SERVING_DEMANDS,
    ScalingLawParams,
    breakeven_serving_volume,
    cross_check_direct_minimizer,
    d_for_loss,
    kkt_residual,
    lifecycle_compute,
    loss,
    n_min_for_loss,
    run_benchmark_sweep,
    run_graveyard_experiments,
    solve_classic_chinchilla,
    solve_fixed_ratio,
    solve_infaware_chinchilla,
    solve_naive_smallest,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


def test_chinchilla_exact_recovery_at_zero_demand() -> None:
    opt = solve_infaware_chinchilla(DEFAULT_L_TARGET, 0.0, DEFAULT_PARAMS)
    chin = solve_classic_chinchilla(DEFAULT_L_TARGET, 0.0, DEFAULT_PARAMS)
    assert opt.N == pytest.approx(chin.N, rel=1e-13)
    assert opt.D == pytest.approx(chin.D, rel=1e-13)
    assert opt.C_tot == pytest.approx(chin.C_tot, rel=1e-13)
    assert opt.C_inf == 0.0
    assert 20.0 <= opt.ratio_D_over_N <= 20.5


@pytest.mark.parametrize("d_inf", SERVING_DEMANDS)
def test_isoloss_and_kkt_optimality_across_demands(d_inf: float) -> None:
    opt = solve_infaware_chinchilla(DEFAULT_L_TARGET, d_inf, DEFAULT_PARAMS)
    assert abs(opt.loss_achieved - DEFAULT_L_TARGET) < 1e-12
    assert abs(opt.kkt_residual) < 1e-12
    assert opt.N > n_min_for_loss(DEFAULT_L_TARGET, DEFAULT_PARAMS)
    if d_inf > 0.0:
        n_dir, c_dir = cross_check_direct_minimizer(DEFAULT_L_TARGET, d_inf, DEFAULT_PARAMS)
        assert opt.N == pytest.approx(n_dir, rel=1e-5)
        assert opt.C_tot == pytest.approx(c_dir, rel=1e-10)


def test_strict_monotonic_N_reduction_and_ratio_growth() -> None:
    sols = [solve_infaware_chinchilla(DEFAULT_L_TARGET, d, DEFAULT_PARAMS) for d in SERVING_DEMANDS]
    for a, b in zip(sols, sols[1:]):
        assert b.N < a.N
        assert b.D > a.D
        assert b.ratio_D_over_N > a.ratio_D_over_N
        assert b.C_tot > a.C_tot


def test_breakeven_serving_volume_exact_crossover() -> None:
    chin = solve_classic_chinchilla(DEFAULT_L_TARGET, 0.0, DEFAULT_PARAMS)
    f100 = solve_fixed_ratio(DEFAULT_L_TARGET, 0.0, 100.0, DEFAULT_PARAMS)
    d_be = breakeven_serving_volume(chin.N, chin.D, f100.N, f100.D, DEFAULT_PARAMS)
    assert d_be > 0.0

    _, _, c_ch_eq = lifecycle_compute(chin.N, chin.D, d_be, DEFAULT_PARAMS)
    _, _, c_100_eq = lifecycle_compute(f100.N, f100.D, d_be, DEFAULT_PARAMS)
    assert c_ch_eq == pytest.approx(c_100_eq, rel=1e-13)

    _, _, c_ch_lo = lifecycle_compute(chin.N, chin.D, 0.5 * d_be, DEFAULT_PARAMS)
    _, _, c_100_lo = lifecycle_compute(f100.N, f100.D, 0.5 * d_be, DEFAULT_PARAMS)
    assert c_100_lo > c_ch_lo

    _, _, c_ch_hi = lifecycle_compute(chin.N, chin.D, 2.0 * d_be, DEFAULT_PARAMS)
    _, _, c_100_hi = lifecycle_compute(f100.N, f100.D, 2.0 * d_be, DEFAULT_PARAMS)
    assert c_100_hi < c_ch_hi


def test_universal_dominance_over_all_baselines() -> None:
    rows = run_benchmark_sweep(DEFAULT_L_TARGET, SERVING_DEMANDS, DEFAULT_PARAMS)
    for row in rows:
        opt = row["infaware"]
        for key, baseline in row.items():
            if key == "infaware":
                continue
            assert abs(baseline.loss_achieved - DEFAULT_L_TARGET) < 1e-12
            if opt.D_inf == 0.0:
                assert opt.C_tot <= baseline.C_tot * (1.0 + 1e-14)
            else:
                assert opt.C_tot < baseline.C_tot


def test_local_perturbation_confirms_strict_global_minimum() -> None:
    for d_inf in (1e11, 1e12, 1e13, 1e14):
        opt = solve_infaware_chinchilla(DEFAULT_L_TARGET, d_inf, DEFAULT_PARAMS)
        for mult in (0.98, 0.999, 1.001, 1.02):
            n_p = opt.N * mult
            if n_p <= n_min_for_loss(DEFAULT_L_TARGET, DEFAULT_PARAMS):
                continue
            d_p = d_for_loss(n_p, DEFAULT_L_TARGET, DEFAULT_PARAMS)
            _, _, c_p = lifecycle_compute(n_p, d_p, d_inf, DEFAULT_PARAMS)
            assert c_p > opt.C_tot


def test_graveyard_failure_modes_quantified() -> None:
    gy = run_graveyard_experiments(DEFAULT_L_TARGET, DEFAULT_PARAMS)
    assert gy["naive_smallest_model"]["overhead_vs_opt_at_1e10_x"] > 1000.0
    assert gy["naive_smallest_model"]["overhead_vs_opt_at_1e14_x"] > 30.0
    assert gy["fixed_100_overtrain"]["overhead_vs_opt_at_1e10_pct"] > 20.0
    assert gy["fixed_100_overtrain"]["overhead_vs_opt_at_1e14_pct"] > 80.0
    assert gy["mispriced_1to1_flops"]["overhead_vs_opt_at_1e12_pct"] > 5.0
    assert gy["mispriced_1to1_flops"]["overhead_vs_opt_at_1e13_pct"] > 5.0


def test_input_validation_and_edge_cases() -> None:
    with pytest.raises(ValueError):
        n_min_for_loss(DEFAULT_PARAMS.E, DEFAULT_PARAMS)
    with pytest.raises(ValueError):
        d_for_loss(n_min_for_loss(DEFAULT_L_TARGET, DEFAULT_PARAMS) * 0.99, DEFAULT_L_TARGET, DEFAULT_PARAMS)
    with pytest.raises(ValueError):
        solve_infaware_chinchilla(DEFAULT_L_TARGET, -1.0, DEFAULT_PARAMS)
    with pytest.raises(ValueError):
        loss(0.0, 1e10, DEFAULT_PARAMS)

    # Custom scaling law parameters (Hoffmann Approach 3 rounded) also solve cleanly
    hoffmann = ScalingLawParams(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28)
    opt_h = solve_infaware_chinchilla(2.05, 1e13, hoffmann)
    assert abs(opt_h.kkt_residual) < 1e-12
    assert abs(opt_h.loss_achieved - 2.05) < 1e-12


def test_lean_proofs_pure_core_and_compile() -> None:
    src = PROOFS_PATH.read_text(encoding="utf-8")
    code = re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", src, flags=re.DOTALL))
    assert not re.search(r"\bimport\s+Mathlib\b", code)
    assert not re.search(r"\bsorry\b", code)
    assert not re.search(r"\baxiom\b", code)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) == 10

    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    proc = subprocess.run([lean_exe, str(PROOFS_PATH)], cwd=str(LAB_DIR), capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean compile failed:\n{proc.stdout}\n{proc.stderr}"
