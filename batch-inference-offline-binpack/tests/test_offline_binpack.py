"""Unit and parity tests for Wave 59 Lab 3: batch-inference-offline-binpack."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import BatchJob, BatchPackConfig, _pack_batches, run_benchmark


def test_equal_length_packing_has_zero_waste() -> None:
    jobs = [BatchJob(i, 1024) for i in range(64)]
    useful, padded = _pack_batches(jobs, batch_size=16)
    assert useful == padded == 64 * 1024


def test_sorting_strictly_reduces_padding_on_mixed_lengths() -> None:
    jobs = [BatchJob(i, 256 if i % 2 == 0 else 4096) for i in range(32)]
    u_fifo, p_fifo = _pack_batches(jobs, batch_size=8)
    sorted_jobs = sorted(jobs, key=lambda j: j.total_tokens, reverse=True)
    u_sort, p_sort = _pack_batches(sorted_jobs, batch_size=8)
    assert u_fifo == u_sort
    assert p_sort < p_fifo


def test_useful_token_conservation_across_all_policies() -> None:
    res = run_benchmark(seed=42)
    base_u = res["FIFO-Padded-OnDemand"].useful_tokens
    for m in res.values():
        assert m.useful_tokens == base_u
        assert m.padded_tokens >= m.useful_tokens


def test_novel_spot_packers_exceed_3_5x_and_meet_24h_sla() -> None:
    res = run_benchmark(seed=42)
    ffd = res["LengthSorted-FFD-Spot-Checkpoint"]
    win = res["WindowBucket-Spot-Hybrid"]
    assert ffd.tpd_gain_x >= 3.5 and ffd.sla_met
    assert win.tpd_gain_x >= 3.5 and win.sla_met
    assert ffd.packing_efficiency_pct >= 98.0
    assert ffd.preemption_waste_pct < 2.0


def test_falsified_baselines_fail_tpd_or_sla() -> None:
    res = run_benchmark(seed=42)
    nspot = res["Naive-Spot-NoCheckpoint-MacroBatch"]
    sod = res["LengthSorted-OnDemand-Only"]
    assert not nspot.sla_met
    assert nspot.preemption_waste_pct > 35.0
    assert sod.tpd_gain_x < 3.5


def test_determinism_across_repeated_runs() -> None:
    cfg = BatchPackConfig(n_jobs=1200)
    r1 = run_benchmark(seed=17, cfg=cfg)
    r2 = run_benchmark(seed=17, cfg=cfg)
    assert r1["LengthSorted-FFD-Spot-Checkpoint"] == r2["LengthSorted-FFD-Spot-Checkpoint"]
