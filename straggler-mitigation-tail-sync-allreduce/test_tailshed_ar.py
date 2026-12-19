"""Unit and fleet-invariant pytest suite for `straggler-mitigation-tail-sync-allreduce`."""

from __future__ import annotations

import os
import sys
import pytest

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from sim import (
    ClusterConfig,
    generate_straggler_trace,
    run_benchmark_sweep,
    run_naive_node_drain,
    run_static_timeout_drop,
    run_tailshed_straggler_ar,
    run_unmitigated_sync,
)


def test_trace_determinism_and_scale_order_statistic() -> None:
    """Same seed produces identical traces; larger fleets see higher straggler step prevalence."""
    t1a = generate_straggler_trace(1024, 3.0, n_steps=400, seed=20261218)
    t1b = generate_straggler_trace(1024, 3.0, n_steps=400, seed=20261218)
    t32 = generate_straggler_trace(32768, 3.0, n_steps=400, seed=20261218)
    assert t1a.straggler_events == t1b.straggler_events
    assert t32.frac_steps_with_straggler > t1a.frac_steps_with_straggler
    assert t32.frac_steps_with_straggler >= 0.95


def test_tailshed_exact_global_batch_conservation_zero_drops() -> None:
    """Matches Theorems 3 & 4: TailShed preserves 100.0% of global micro-batches with 0 drops."""
    for n_gpus in (1024, 4096, 16384, 32768):
        cfg = ClusterConfig(n_gpus=n_gpus)
        tr = generate_straggler_trace(n_gpus, 5.0, n_steps=400, seed=20261218)
        sync_m, _ = run_unmitigated_sync(cfg, tr)
        ts_m = run_tailshed_straggler_ar(cfg, tr, sync_m.mean_step_ms)
        assert ts_m.total_dropped_microbatches == 0
        assert ts_m.batch_conservation_pct == 100.0
        assert ts_m.rebuilds_triggered == 0
        assert ts_m.false_positives == 0


def test_tailshed_dominates_all_baselines_across_12_configs() -> None:
    """Across all 12 (1K-32K GPUs x 2x-5x straggler) configs, TailShed beats Sync, Drop, and Drain."""
    sweep = run_benchmark_sweep()
    assert len(sweep) == 12
    for row in sweep:
        ts = row["tailshed_straggler_ar"]
        sync = row["unmitigated_sync"]
        drop = row["static_timeout_drop"]
        drain = row["naive_node_drain"]
        assert ts.mean_step_ms < sync.mean_step_ms
        assert ts.mean_step_ms < drop.mean_step_ms
        assert ts.mean_step_ms < drain.mean_step_ms
        assert ts.effective_goodput_pct > sync.effective_goodput_pct
        assert ts.batch_conservation_pct == 100.0


def test_32k_gpu_5x_straggler_throughput_recovery() -> None:
    """At 32K GPUs with 5x stragglers, TailShed achieves >4.0x speedup and >80% goodput."""
    cfg = ClusterConfig(n_gpus=32768)
    tr = generate_straggler_trace(32768, 5.0, n_steps=400, seed=20261218)
    sync_m, _ = run_unmitigated_sync(cfg, tr)
    ts_m = run_tailshed_straggler_ar(cfg, tr, sync_m.mean_step_ms)
    assert sync_m.effective_goodput_pct < 25.0
    assert ts_m.speedup_vs_sync >= 4.0
    assert ts_m.effective_goodput_pct >= 80.0
    assert ts_m.mean_detection_delay_steps <= 1.1


def test_static_timeout_drop_loses_microbatches_and_false_drops_when_tight() -> None:
    """Matches Theorem 8: Static timeout drops tens of thousands of micro-batches and false-drops at <=1.08x."""
    cfg = ClusterConfig(n_gpus=32768)
    tr = generate_straggler_trace(32768, 5.0, n_steps=400, seed=20261218)
    sync_m, _ = run_unmitigated_sync(cfg, tr)
    drop_125 = run_static_timeout_drop(cfg, tr, sync_m.mean_step_ms, timeout_mult=1.25)
    drop_108 = run_static_timeout_drop(cfg, tr, sync_m.mean_step_ms, timeout_mult=1.08)
    assert drop_125.total_dropped_microbatches > 40000
    assert drop_125.batch_conservation_pct < 100.0
    assert drop_108.false_positives == 400


def test_naive_node_drain_collapses_under_transient_stragglers() -> None:
    """Matches Theorem 9: Naive full-node drain is >5x slower than unmitigated sync at 32K GPUs."""
    cfg = ClusterConfig(n_gpus=32768)
    tr = generate_straggler_trace(32768, 5.0, n_steps=400, seed=20261218)
    sync_m, _ = run_unmitigated_sync(cfg, tr)
    drain_m = run_naive_node_drain(cfg, tr, sync_m.mean_step_ms)
    assert drain_m.rebuilds_triggered >= 200
    assert drain_m.mean_step_ms > 5.0 * sync_m.mean_step_ms
    assert drain_m.effective_goodput_pct < 5.0


def test_healthy_zero_straggler_fleet_has_zero_overhead() -> None:
    """With per_gpu_event_rate=0.0, TailShed adds 0 ms overhead and 0 false positives."""
    cfg = ClusterConfig(n_gpus=16384)
    tr = generate_straggler_trace(16384, 3.0, n_steps=200, per_gpu_event_rate=0.0, seed=7)
    sync_m, _ = run_unmitigated_sync(cfg, tr)
    ts_m = run_tailshed_straggler_ar(cfg, tr, sync_m.mean_step_ms)
    assert abs(ts_m.mean_step_ms - sync_m.mean_step_ms) < 1e-9
    assert ts_m.false_positives == 0
    assert ts_m.total_dropped_microbatches == 0
