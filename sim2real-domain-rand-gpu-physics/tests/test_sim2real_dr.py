"""Unit and parity tests for `sim2real-domain-rand-gpu-physics/`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

import simulator as sim


def test_batched_xpbd_exact_fp64_parity() -> None:
    p = sim.verify_batched_xpbd_parity(n_envs=256, seed=123)
    assert p["pos_max_abs_diff"] < 1e-13
    assert p["vel_max_abs_diff"] < 1e-13


def test_batched_soa_throughput_beats_aos_sync_34x() -> None:
    t_soa = sim.model_gpu_physics_throughput_msteps_s(n_envs=10000, batched_soa=True, host_sync_per_step=False)
    t_aos = sim.model_gpu_physics_throughput_msteps_s(n_envs=10000, batched_soa=False, host_sync_per_step=True)
    assert t_soa / t_aos > 34.0


def test_regret_dr_curriculum_beats_naive_udr_on_ood_and_cvar() -> None:
    res = sim.run_all_policies(n_rounds=40, seed=7)
    a2 = res["algo2_regret_dr_curriculum"]
    f1 = res["f1_naive_wide_udr"]
    assert a2.ood_sim2real_success > f1.ood_sim2real_success + 0.20
    assert a2.worst_decile_success / f1.worst_decile_success > 2.0
    assert a2.grad_variance < f1.grad_variance * 0.70


def test_zero_dr_nominal_collapses_on_ood_shift() -> None:
    res = sim.run_all_policies(n_rounds=40, seed=7)
    f2 = res["f2_zero_dr_nominal"]
    assert f2.nominal_success > 0.90
    assert f2.ood_sim2real_success < 0.20


def test_unbatched_aos_sync_starves_training_budget() -> None:
    res = sim.run_all_policies(n_rounds=40, seed=7)
    f3 = res["f3_unbatched_aos_sync"]
    a2 = res["algo2_regret_dr_curriculum"]
    assert f3.ood_sim2real_success < 0.25
    assert a2.throughput_msteps_s / f3.throughput_msteps_s > 34.0


def test_xpbd_handles_rigid_and_soft_compliance_safely() -> None:
    z_rigid, _, _ = sim.xpbd_step_scalar_ref(-0.01, -0.5, 1.0, 0.0, 0.8)
    z_soft, _, _ = sim.xpbd_step_scalar_ref(-0.01, -0.5, 1.0, 1e-3, 0.8)
    assert z_rigid >= -1e-9
    assert z_soft > -0.02
