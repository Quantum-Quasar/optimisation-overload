"""Unit and statistical-parity tests for `straggler-mitigation-backup-workers/`."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulator import (
    StragglerClusterConfig,
    sample_step_latencies_ms,
    simulate_adaptive_backup_workers,
    simulate_strict_sync_64k,
    simulate_variance_matched_taildrop,
    verify_unbiasedness_and_staleness_convergence,
)


def test_exact_k_of_n_unbiasedness():
    conv = verify_unbiasedness_and_staleness_convergence(seed=123)
    assert conv["exact_k_of_n_bias_l2"] < 1e-13


def test_unbounded_stale_async_diverges_falsified():
    conv = verify_unbiasedness_and_staleness_convergence(seed=42)
    assert conv["final_loss_backup"] < 1e-2
    assert conv["final_loss_stale_f2"] > 1e10


def test_adaptive_backup_eliminates_p999_stragglers():
    cfg = StragglerClusterConfig(num_steps=50)
    lat = sample_step_latencies_ms(cfg, seed=42)
    f1 = simulate_strict_sync_64k(lat)
    c1 = simulate_adaptive_backup_workers(lat, backup_fraction=0.015)
    assert f1["p999_step_ms"] / c1["p999_step_ms"] > 10.0
    assert c1["effective_throughput_ratio"] / f1["effective_throughput_ratio"] > 10.0


def test_variance_matched_taildrop_keeps_over_99pct():
    cfg = StragglerClusterConfig(num_steps=50)
    lat = sample_step_latencies_ms(cfg, seed=42)
    c2 = simulate_variance_matched_taildrop(lat, cutoff_margin=0.12)
    assert c2["mean_kept_fraction"] > 0.995
    assert c2["p999_step_ms"] < 460.0


def test_zero_straggler_regime_overhead_bounded():
    # Regime boundary: when straggler_prob=0, backup pool still trims 3% lognormal tail cleanly
    cfg_clean = StragglerClusterConfig(total_gpus=1024, straggler_prob=0.0, num_steps=30)
    lat = sample_step_latencies_ms(cfg_clean, seed=7)
    f1 = simulate_strict_sync_64k(lat)
    c1 = simulate_adaptive_backup_workers(lat, backup_fraction=0.015)
    assert c1["effective_throughput_ratio"] > 0.90
    assert c1["effective_throughput_ratio"] > f1["effective_throughput_ratio"]
