"""Unit and numerical-parity tests for `saturated-subspace-continual-lora/`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from saturated_lora_sim import (
    CircuitRoutedSparseLoRABank,
    ContinualCircuitBenchmark,
    circuit_guard_localize,
    dgks_orthonormalize,
    project_nullspace_right,
    run_blind_fixed_rank1,
    run_dense_ortho_gs_saturated,
    run_dense_orthomoe_baseline,
    run_naive_linear_avg,
    run_single_matrix_spectral_reclaim,
    run_unprotected_circuit_merge,
    svd_energy_truncate,
)


def test_dgks_and_nullspace_fp64_parity() -> None:
    rng = np.random.default_rng(7)
    Q1 = dgks_orthonormalize(rng.standard_normal((64, 10)))
    Q2 = dgks_orthonormalize(rng.standard_normal((64, 10)), existing_Q=Q1)
    assert Q1.shape == (64, 10)
    assert Q2.shape == (64, 10)
    assert np.max(np.abs(Q1.T @ Q1 - np.eye(10))) < 1e-13
    assert np.max(np.abs(Q2.T @ Q2 - np.eye(10))) < 1e-13
    assert np.max(np.abs(Q1.T @ Q2)) < 1e-13

    W = rng.standard_normal((32, 64))
    W_perp = project_nullspace_right(W, Q1)
    assert np.max(np.abs(W_perp @ Q1)) < 1e-13


def test_disjoint_circuit_zero_interference() -> None:
    bench = ContinualCircuitBenchmark(seed=42)
    tasks = bench.generate_tasks(8)
    # Task 0 uses group (0, 1), Task 1 uses group (2, 3) -> disjoint circuit supports
    c0, coords0, W0 = circuit_guard_localize(
        tasks[0].delta_W, bench.num_circuits, bench.circuits_per_task, bench.Q_base
    )
    c1, coords1, _ = circuit_guard_localize(
        tasks[1].delta_W, bench.num_circuits, bench.circuits_per_task, bench.Q_base
    )
    assert set(c0).isdisjoint(set(c1))
    assert set(coords0.tolist()).isdisjoint(set(coords1.tolist()))
    # Applying W0 on coords0 to task 1's inputs (supported strictly on coords1) is identically 0
    out_cross = tasks[1].X_eval[:, coords0] @ W0.T
    assert float(np.max(np.abs(out_cross))) == 0.0


def test_svd_spectral_reclaim_energy_bound() -> None:
    rng = np.random.default_rng(99)
    U = dgks_orthonormalize(rng.standard_normal((64, 8)))
    V = dgks_orthonormalize(rng.standard_normal((32, 8)))
    sigmas = np.array([3.0, 2.8, 2.5, 2.2, 0.05, 0.05, 0.05, 0.05])
    W = (U * sigmas) @ V.T
    W_tr, V_kept, r_eff, energy_ret = svd_energy_truncate(W, eps_spec=0.02, max_rank=8)
    assert r_eff == 4
    assert V_kept.shape == (32, 4)
    assert energy_ret >= 0.98
    err_sq = float(np.linalg.norm(W - W_tr, "fro") ** 2)
    tot_sq = float(np.linalg.norm(W, "fro") ** 2)
    assert err_sq <= 0.02 * tot_sq + 1e-12


def test_single_matrix_spectral_reclaim_doubles_capacity() -> None:
    bench = ContinualCircuitBenchmark(seed=42)
    tasks = bench.generate_tasks(28)
    r_sr = run_single_matrix_spectral_reclaim(bench, tasks)
    r_gs = run_dense_ortho_gs_saturated(bench, tasks)
    assert r_sr.saturated_tasks == 0
    assert r_gs.saturated_tasks >= 12
    assert r_sr.avg_acc > r_gs.avg_acc + 0.25
    assert r_sr.base_max_abs_drift < 1e-13
    assert r_sr.prior_max_abs_drift < 1e-13


def test_k100_novel_algorithms_beat_strong_and_dead_end_baselines() -> None:
    bench = ContinualCircuitBenchmark(seed=42)
    tasks = bench.generate_tasks(100)

    r_cr = CircuitRoutedSparseLoRABank(bench, use_spectral_reclaim=False).evaluate(
        tasks, "Alg1"
    )
    r_cr_sr = CircuitRoutedSparseLoRABank(bench, use_spectral_reclaim=True).evaluate(
        tasks, "Alg1+2"
    )
    r_dense_moe = run_dense_orthomoe_baseline(bench, tasks)
    r_gs_sat = run_dense_ortho_gs_saturated(bench, tasks)
    r_lin = run_naive_linear_avg(bench, tasks)
    r_r1 = run_blind_fixed_rank1(bench, tasks)
    r_unp = run_unprotected_circuit_merge(bench, tasks)

    # Zero forgetting & exact base invariance for both novel algorithms
    for r in (r_cr, r_cr_sr):
        assert r.avg_acc >= 0.995
        assert r.base_acc == 1.0
        assert r.max_forgetting == 0.0
        assert r.base_max_abs_drift < 1e-13
        assert r.prior_max_abs_drift < 1e-13
        assert r.router_acc == 1.0
        assert r.active_flops_per_token * 4 == r_dense_moe.active_flops_per_token

    # Composed Alg 1+2 cuts memory nearly in half vs Dense-OrthoMoE
    assert r_cr_sr.param_floats < r_dense_moe.param_floats * 0.60
    assert r_cr_sr.avg_effective_rank == 4.0

    # All 4 dead ends falsified
    assert r_gs_sat.avg_acc < 0.45 and r_gs_sat.saturated_tasks >= 84
    assert r_lin.avg_acc < 0.50 and r_lin.max_forgetting >= 0.80
    assert r_r1.avg_acc < 0.55
    assert r_unp.base_acc == 0.0 and r_unp.base_max_abs_drift > 2.0


def test_isotropic_spectrum_graceful_fallback() -> None:
    bench_iso = ContinualCircuitBenchmark(seed=42, isotropic_spectrum=True)
    tasks_iso = bench_iso.generate_tasks(32)
    r_iso = CircuitRoutedSparseLoRABank(bench_iso, use_spectral_reclaim=True).evaluate(
        tasks_iso, "Iso"
    )
    assert r_iso.avg_effective_rank == 8.0
    assert r_iso.avg_acc >= 0.995
    assert r_iso.base_acc == 1.0
    assert r_iso.base_max_abs_drift < 1e-13
