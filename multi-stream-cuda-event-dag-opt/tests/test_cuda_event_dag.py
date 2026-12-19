"""Unit and parity tests for `multi-stream-cuda-event-dag-opt`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    DagOp,
    baseline_d1_single_default_stream,
    baseline_d2_naive_bfs_global_barrier,
    baseline_d3_unbounded_per_op_streams,
    build_benchmarks,
    cp_event_dag_list_schedule,
    run_all_benchmarks,
    slack_aware_stream_pool_opt,
    verify_dag_schedule,
)


def test_all_schedules_satisfy_dag_precedence_and_non_overlap():
    benches = build_benchmarks()
    for row in run_all_benchmarks():
        ops = benches[row["benchmark"]]
        for key in ("alg1", "alg2", "d1", "d2", "d3"):
            res = row[key]
            ok, msg = verify_dag_schedule(ops, res.start_times, res.end_times, res.stream_assign)
            assert ok, f"{row['benchmark']}/{key}: {msg}"


def test_cp_and_pool_strictly_beat_all_three_dead_ends():
    for row in run_all_benchmarks():
        best = min(row["alg1"].makespan_us, row["alg2"].makespan_us)
        assert row["d1"].makespan_us / best >= 1.85
        assert row["d2"].makespan_us / best >= 1.65
        assert row["d3"].makespan_us / best >= 1.25


def test_slack_aware_pool_beats_single_compute_stream_on_independent_gemms():
    benches = build_benchmarks()
    for name in ("MoE-4MB-AllToAll", "PD-KV-DualGEMM"):
        cp = cp_event_dag_list_schedule(benches[name], benchmark=name)
        pool = slack_aware_stream_pool_opt(benches[name], benchmark=name)
        assert pool.makespan_us < cp.makespan_us
        assert pool.num_streams <= 4


def test_single_stream_equals_serial_sum():
    benches = build_benchmarks()
    for name, ops in benches.items():
        d1 = baseline_d1_single_default_stream(ops, benchmark=name)
        assert abs(d1.makespan_us - d1.serial_sum_us) < 1e-6
        assert abs(d1.overlap_factor - 1.0) < 1e-6


def test_transitive_reduction_cuts_redundant_events_vs_d3():
    benches = build_benchmarks()
    for name in ("FSDP-4Layer-Overlap", "MoE-4MB-AllToAll", "AsyncCkpt-GradAR"):
        cp = cp_event_dag_list_schedule(benches[name], benchmark=name)
        d3 = baseline_d3_unbounded_per_op_streams(benches[name], benchmark=name)
        assert cp.events_emitted < d3.events_emitted
        assert cp.num_streams <= 3
        assert d3.num_streams == len(benches[name])


def test_verifier_rejects_dependency_violation():
    ops = [
        DagOp(0, "H2D", "COPY", 10.0, ()),
        DagOp(1, "GEMM", "COMPUTE", 20.0, (0,)),
    ]
    ok, _ = verify_dag_schedule(
        ops,
        start_times={0: 0.0, 1: 5.0},
        end_times={0: 10.0, 1: 25.0},
        stream_assign={0: "S_COPY", 1: "S_COMPUTE"},
    )
    assert not ok
