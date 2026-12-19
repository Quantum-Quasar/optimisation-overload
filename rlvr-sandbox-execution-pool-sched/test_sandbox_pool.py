"""Pytest unit and parity suite for `rlvr-sandbox-execution-pool-sched`."""

from __future__ import annotations

import os
import re
import sys

import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from sim import (  # noqa: E402
    generate_rlvr_batch,
    run_all_policies,
    run_policy_benchmark,
    simulate_batch,
)


def test_workload_generator_determinism_and_classes() -> None:
    b1 = generate_rlvr_batch(n_jobs=256, pareto_alpha=1.35, seed=7)
    b2 = generate_rlvr_batch(n_jobs=256, pareto_alpha=1.35, seed=7)
    assert b1 == b2
    classes = {j.job_class for j in b1}
    assert classes == {"fast", "slow_valid", "runaway"}


@pytest.mark.parametrize("policy", ["uncapped_fifo", "fifo_30s", "naive_2s_cut", "stragglercut_pool"])
def test_worker_time_conservation_all_policies(policy: str) -> None:
    jobs = generate_rlvr_batch(n_jobs=256, pareto_alpha=1.35, seed=42)
    W = 32
    tr, _ = simulate_batch(jobs, n_workers=W, policy=policy, adaptive_cap_s=8.5)
    assert abs(W * tr.makespan_s - (tr.total_busy_s + tr.total_idle_s)) < 1e-11
    assert 0.0 < tr.worker_util <= 1.0 + 1e-12


def test_graham_makespan_bound_holds() -> None:
    jobs = generate_rlvr_batch(n_jobs=256, pareto_alpha=1.15, seed=99)
    W = 32
    cap = 8.5
    tr, _ = simulate_batch(jobs, n_workers=W, policy="stragglercut_pool", adaptive_cap_s=cap)
    assert W * tr.makespan_s <= tr.total_busy_s + (W - 1) * cap + 1e-9


def test_bit_exact_policy_benchmark_determinism() -> None:
    r1 = run_policy_benchmark("stragglercut_pool", n_batches=8, seed=11)
    r2 = run_policy_benchmark("stragglercut_pool", n_batches=8, seed=11)
    assert r1 == r2


def test_stragglercut_beats_fifo30_and_uncapped_on_makespan_and_p95() -> None:
    res = run_all_policies(pareto_alpha=1.35, n_workers=32, n_batches=20, seed=42)
    sc = res["stragglercut_pool"]
    f30 = res["fifo_30s"]
    unc = res["uncapped_fifo"]
    assert sc.speedup_vs_fifo30 >= 2.40
    assert f30.p95_makespan_s / sc.p95_makespan_s >= 2.30
    assert unc.mean_makespan_s / sc.mean_makespan_s >= 6.0
    assert sc.worker_util_pct >= 90.0


def test_naive_2s_cut_destroys_slow_valid_while_stragglercut_preserves() -> None:
    res = run_all_policies(pareto_alpha=1.35, n_workers=32, n_batches=20, seed=42)
    sc = res["stragglercut_pool"]
    n2 = res["naive_2s_cut"]
    assert n2.slow_valid_retention_pct < 1.0
    assert n2.false_timeout_pct > 10.0
    assert sc.slow_valid_retention_pct >= 98.0
    assert sc.false_timeout_pct < 1.0


def test_gpu_utilization_and_goodput_gain() -> None:
    res = run_all_policies(pareto_alpha=1.35, n_workers=32, n_batches=20, seed=42)
    sc = res["stragglercut_pool"]
    f30 = res["fifo_30s"]
    assert sc.gpu_util_pct / f30.gpu_util_pct >= 1.80
    assert sc.effective_goodput_jobs_s / f30.effective_goodput_jobs_s >= 1.80


def test_extreme_heavy_tail_alpha115() -> None:
    res = run_all_policies(pareto_alpha=1.15, n_workers=32, n_batches=20, seed=42)
    assert res["stragglercut_pool"].speedup_vs_fifo30 >= 2.50
    assert res["stragglercut_pool"].false_timeout_pct < 1.0
    assert res["uncapped_fifo"].gpu_util_pct < 12.0


def test_lean_proofs_pure_core_and_theorem_count() -> None:
    proofs_path = os.path.join(_THIS_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()
    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    assert not re.search(r"\bsorry\b", code_only)
    assert not re.search(r"\bimport\s+Mathlib", code_only)
    assert not re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE)
    assert len(re.findall(r"^\s*theorem\b", code_only, flags=re.MULTILINE)) >= 8
