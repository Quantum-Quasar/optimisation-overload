"""Unit, analytical-parity, and falsification tests for long-horizon-agent-memory-gc."""

from __future__ import annotations

import math
import os
import sys

import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB_DIR)

from benchmark import run_all_benchmarks, run_epoch_sweep
from memory_models import (
    AdaptiveDecayHazardGC,
    AppendOnlyMemory,
    CostModel,
    EpochGCTriTierMem,
    PerTurnCompactionMemory,
    RollingFIFOMemory,
    UnversionedVectorRAG,
    WorkloadSpec,
    compute_optimal_epoch,
    generate_trajectory,
    theoretical_epoch_metrics,
)


def test_eoq_optimal_epoch_formula_and_guardrail() -> None:
    e_cont, e_int = compute_optimal_epoch(c_gc=15_000.0, alpha=0.10, w_mean=1200.0, r_star=5.19)
    assert math.isclose(e_cont, math.sqrt(250.0), rel_tol=1e-12)
    assert e_int == 16

    # Guardrail test: if tiny c_gc yields E* < R*, integer epoch must clamp to ceil(R*) = 6
    e_small, e_clamped = compute_optimal_epoch(c_gc=500.0, alpha=0.10, w_mean=1200.0, r_star=5.19)
    assert e_small < 5.19
    assert e_clamped == 6

    with pytest.raises(ValueError):
        compute_optimal_epoch(c_gc=0.0, alpha=0.10, w_mean=1200.0)


def test_theoretical_linear_vs_quadratic_separation() -> None:
    th = theoretical_epoch_metrics(
        horizon=1000,
        epoch_len=16,
        l_pin=1400,
        l_ret=600,
        w_mean=1200,
        alpha=0.10,
        c_gc=15_000.0,
    )
    assert th["raw_token_reduction_x"] > 45.0
    assert th["prefix_hit_rate"] > 0.85


def test_determinism_same_seed_exact_parity() -> None:
    spec = WorkloadSpec(name="det_test", horizon=200, seed=12345)
    cm = CostModel()
    t1 = generate_trajectory(spec)
    t2 = generate_trajectory(spec)
    r1 = EpochGCTriTierMem(epoch_len=16).run(t1, cm, "det_test")
    r2 = EpochGCTriTierMem(epoch_len=16).run(t2, cm, "det_test")
    assert r1 == r2


def test_epoch_sweep_minimum_at_e16() -> None:
    sweep = run_epoch_sweep(CostModel())
    best = min(sweep, key=lambda row: row["sim_eff_tokens"])
    assert int(best["E"]) == 16
    for row in sweep:
        assert abs(row["sim_hit_rate"] - row["theory_hit_rate"]) < 0.02


def test_pinned_invariants_and_tombstones_on_clean_1000t() -> None:
    cm = CostModel()
    spec = WorkloadSpec(name="clean_1000t", horizon=1000, alias_noise_prob=0.0, seed=20261218)
    traj = generate_trajectory(spec)
    res = EpochGCTriTierMem(epoch_len=16).run(traj, cm, spec.name)
    assert res.constraint_recall == 1.0
    assert res.stale_fact_rate == 0.0
    assert res.fact_accuracy == 1.0
    assert res.prefix_hit_rate >= 0.83
    assert res.oom_turn is None


def test_adaptive_decay_beats_static_under_aliasing_and_bursts() -> None:
    all_res = run_all_benchmarks(CostModel())
    w2 = {r.policy_name: r for r in all_res["W2_BugHunt_HighChurn_Aliased"]}
    w3 = {r.policy_name: r for r in all_res["W3_BurstyLogs_VariablePhase"]}

    # W2: aliasing noise
    assert w2["Adaptive-Decay-HazardGC"].stale_fact_rate < w2["EpochGC-TriTierMem"].stale_fact_rate * 0.25
    assert w2["Adaptive-Decay-HazardGC"].constraint_recall == 1.0

    # W3: heavy-tailed bursty logs
    assert w3["Adaptive-Decay-HazardGC"].peak_context_tokens < w3["EpochGC-TriTierMem"].peak_context_tokens * 0.60
    assert w3["Adaptive-Decay-HazardGC"].stale_fact_rate == 0.0
    assert w3["Adaptive-Decay-HazardGC"].prefix_hit_rate >= 0.80


def test_all_four_dead_ends_falsified() -> None:
    cm = CostModel()
    spec = WorkloadSpec(name="falsify_1000t", horizon=1000, alias_noise_prob=0.0, seed=20261218)
    traj = generate_trajectory(spec)

    # Dead End 1: Append-Only OOMs early & explodes raw tokens
    app = AppendOnlyMemory().run(traj, cm, spec.name)
    assert app.oom_turn is not None and app.oom_turn < 200
    assert app.total_raw_tokens > 500_000_000

    # Dead End 2: Rolling FIFO drops early constraints to 0% & thrashes KV cache
    fifo = RollingFIFOMemory(window_turns=16).run(traj, cm, spec.name)
    assert fifo.constraint_recall == 0.0
    assert fifo.prefix_hit_rate < 0.05

    # Dead End 3: Unversioned Vector RAG suffers >40% stale-fact errors
    uvr = UnversionedVectorRAG(epoch_len=16).run(traj, cm, spec.name)
    assert uvr.stale_fact_rate > 0.40

    # Dead End 4: Per-turn compaction destroys KV-prefix cache & drifts constraints
    ptc = PerTurnCompactionMemory(summary_drop_prob=0.02, seed=888).run(traj, cm, spec.name)
    assert ptc.prefix_hit_rate < 0.25
    assert ptc.constraint_recall < 0.05
