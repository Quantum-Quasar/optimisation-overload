"""Unit and drift-parity tests for rram-pcm-inmemory-drift-comp."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    CrossbarParams,
    algo2_coopt_refresh_period,
    build_differential_tile,
    drift_exponent,
    drifted_conductance,
    eval_mvm_rel_error,
    run_benchmark,
    sample_inputs,
)


def test_drift_exponent_monotone_in_conductance() -> None:
    p = CrossbarParams()
    assert drift_exponent(p.g_min_us, p) > drift_exponent(p.g_max_us, p)
    assert drifted_conductance(10.0, 100.0, p) < drifted_conductance(10.0, 10.0, p)


def test_algo1_beats_global_scalar_and_uncompensated() -> None:
    res = run_benchmark()
    assert res["err_banded_24h"] < 0.025
    assert res["err_global_24h"] > 5.0 * res["err_banded_24h"]
    assert res["err_uncomp_24h"] > 20.0 * res["err_banded_24h"]


def test_f1_uncompensated_fails_accuracy() -> None:
    res = run_benchmark()
    assert res["err_uncomp_24h"] > 0.35


def test_f2_global_scalar_fails_state_dependent_drift() -> None:
    res = run_benchmark()
    assert res["err_global_24h"] > 0.04


def test_algo2_endurance_and_accuracy_satisfied() -> None:
    res = run_benchmark()
    plan = res["plan_algo2"]
    assert plan.meets_accuracy
    assert plan.meets_endurance
    assert plan.lifetime_years >= 5.0 - 1e-9
    assert plan.refresh_energy_overhead_pct < 0.01


def test_f3_aggressive_refresh_exhausts_endurance() -> None:
    res = run_benchmark()
    f3 = res["plan_f3"]
    assert not f3.meets_endurance
    assert f3.lifetime_years < 0.5


def test_more_bands_improves_or_maintains_accuracy() -> None:
    p = CrossbarParams()
    w, gp, gn = build_differential_tile(seed=42, params=p)
    xs = sample_inputs(num_vecs=12, dim=p.tile_dim, seed=101)
    e2 = eval_mvm_rel_error(w, gp, gn, xs, 86400.0, mode="banded_affine", params=p, num_bands=2)
    e4 = eval_mvm_rel_error(w, gp, gn, xs, 86400.0, mode="banded_affine", params=p, num_bands=4)
    assert e4 <= e2 + 1e-3
