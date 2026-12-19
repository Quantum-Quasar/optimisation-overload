"""Unit and parity tests for multi-tenant-mig-slice-binpack."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import MIGClusterConfig, MIG_PROFILES, run_full_benchmark


def test_deterministic_reproducibility():
    cfg = MIGClusterConfig(num_requests=120)
    r1 = run_full_benchmark(cfg)
    r2 = run_full_benchmark(cfg)
    assert r1["algo2"].rejected == r2["algo2"].rejected
    assert r1["algo2"].total_migrations == r2["algo2"].total_migrations


def test_hardware_bitmask_popcounts_match_profiles():
    for prof, (slices, _mem, masks) in MIG_PROFILES.items():
        for m in masks:
            assert m.bit_count() == slices, f"Mask {bin(m)} for {prof} != {slices}"


def test_alignment_bestfit_beats_firstfit_zero_migrations():
    res = run_full_benchmark()
    assert res["algo1"].total_migrations == 0
    assert res["algo1"].large_rejection_rate_pct < res["f2"].large_rejection_rate_pct
    assert res["algo1"].mean_fragmentation_pct < res["f2"].mean_fragmentation_pct


def test_live_reconfig_defrag_cuts_large_rejections_low_migrations():
    res = run_full_benchmark()
    a2 = res["algo2"]
    assert a2.large_rejection_rate_pct < res["algo1"].large_rejection_rate_pct
    assert a2.large_rejection_rate_pct < res["f2"].large_rejection_rate_pct - 5.0
    assert a2.migration_rate_pct < 12.0


def test_global_repack_causes_excessive_migration_churn():
    res = run_full_benchmark()
    assert res["f3"].total_migrations >= 5 * max(1, res["algo2"].total_migrations)
