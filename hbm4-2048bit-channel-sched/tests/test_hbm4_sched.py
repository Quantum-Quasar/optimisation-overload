"""Unit and parity tests for `hbm4-2048bit-channel-sched`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    DEFAULT_WORKLOADS,
    HBM4Timing,
    evaluate_policy,
    run_all_benchmarks,
    verify_exact_gemv_parity,
    xor_swizzle_bg,
)


def test_hbm4_geometry_2048bit() -> None:
    t = HBM4Timing()
    assert t.num_channels == 32
    assert t.total_pcs == 64
    assert t.num_channels * 64 == 2048
    assert t.peak_bw_gb_s == 16384.0


def test_xor_swizzle_consecutive_conflict_free() -> None:
    for row in range(16):
        bgs = [xor_swizzle_bg(row, c, 4) for c in range(16)]
        for i in range(len(bgs) - 1):
            assert bgs[i] != bgs[i + 1], f"Consecutive BG conflict at row={row}, c={i}"
        # Every 4-burst group is a full permutation of {0, 1, 2, 3}
        for g in range(0, 16, 4):
            assert set(bgs[g : g + 4]) == {0, 1, 2, 3}


def test_exact_fp64_gemv_parity() -> None:
    res = verify_exact_gemv_parity(m=32, k=64, seed=123)
    assert res["alg1_max_err"] < 1e-13
    assert res["alg2_max_err"] < 1e-13


def test_lookahead_beats_alg1_and_baselines() -> None:
    wl = DEFAULT_WORKLOADS[0]
    a1 = evaluate_policy(wl, "BG-XOR-Swizzled-FRFCFS")
    a2 = evaluate_policy(wl, "Lookahead-Precharge-PC-Interleave")
    d1 = evaluate_policy(wl, "Naive-RowMajor-FCFS-NoSwizzle")
    d2 = evaluate_policy(wl, "ClosedPage-AutoPrecharge-All")
    d3 = evaluate_policy(wl, "AllBank-Refresh-SyncStall")
    assert a2.total_cycles < a1.total_cycles
    assert a1.total_cycles < d3.total_cycles < d2.total_cycles < d1.total_cycles


def test_zero_bg_conflicts_on_novel_algs() -> None:
    rows = run_all_benchmarks()
    assert len(rows) == 4
    for r in rows:
        assert r["alg1"].bg_conflict_rate == 0.0
        assert r["alg2"].bg_conflict_rate == 0.0
        assert r["d1"].bg_conflict_rate > 0.90


def test_refsb_cuts_refresh_stall_vs_refab() -> None:
    wl = DEFAULT_WORKLOADS[-1]
    a2 = evaluate_policy(wl, "Lookahead-Precharge-PC-Interleave")
    d3 = evaluate_policy(wl, "AllBank-Refresh-SyncStall")
    assert a2.refresh_stall_frac < 0.01
    assert d3.refresh_stall_frac > 0.20
