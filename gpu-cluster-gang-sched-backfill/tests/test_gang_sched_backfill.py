"""Unit and scheduler-invariant tests for `gpu-cluster-gang-sched-backfill`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    frag_slowdown_factor,
    generate_workload,
    min_pods_required,
    run_all_benchmarks,
    simulate_schedule,
)


def test_min_pods_and_slowdown() -> None:
    assert min_pods_required(8) == 1
    assert min_pods_required(256) == 1
    assert min_pods_required(512) == 2
    assert min_pods_required(4096) == 16
    assert frag_slowdown_factor(256, 1) == 1.0
    assert frag_slowdown_factor(256, 3) > 1.25


def test_zero_invariant_violations_all_policies() -> None:
    for row in run_all_benchmarks():
        for k in ("alg1", "alg2", "d1", "d2", "d3"):
            assert row[k].invariant_violations == 0
            assert row[k].completed_jobs == 90


def test_slackaware_beats_basic_and_fifo() -> None:
    for row in run_all_benchmarks():
        assert row["alg2"].mean_wait < row["alg1"].mean_wait < row["d1"].mean_wait
        assert row["alg2"].avg_frag_slowdown == 1.0


def test_topo_blind_d2_fragments() -> None:
    jobs = generate_workload("Frontier-Pretrain-Plus-EvalBurst", num_jobs=90, seed=42)
    d2 = simulate_schedule("D2: TopologyBlind-Greedy-Backfill", "test", jobs)
    assert d2.avg_frag_slowdown >= 1.14


def test_sjf_d3_starves_large_gang_jobs() -> None:
    jobs = generate_workload("Heavy-LargeGang-RLVR-Mix", num_jobs=90, seed=43)
    a2 = simulate_schedule("SlackAware-PodPack-Backfill", "test", jobs)
    d3 = simulate_schedule("D3: NonConservative-SJF-Starvation", "test", jobs)
    assert d3.max_large_job_wait >= 1.4 * a2.max_large_job_wait


def test_deterministic_workload_seed() -> None:
    w1 = generate_workload("Frontier-Pretrain-Plus-EvalBurst", num_jobs=40, seed=99)
    w2 = generate_workload("Frontier-Pretrain-Plus-EvalBurst", num_jobs=40, seed=99)
    assert w1 == w2
