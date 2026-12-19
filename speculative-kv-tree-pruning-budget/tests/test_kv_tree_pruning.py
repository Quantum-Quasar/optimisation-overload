"""Unit and parity tests for Wave 59 Lab 5: speculative-kv-tree-pruning-budget."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    TreeBudgetConfig,
    allocate_lagrange_tree_widths,
    build_sessions,
    expected_accepted,
    run_benchmark,
)


def test_expected_accepted_is_strictly_increasing_and_concave() -> None:
    vals = [expected_accepted(0.8, 0.4, w) for w in range(1, 16)]
    assert vals[0] == 1.0
    # Strictly increasing
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
    # Strictly concave (diminishing marginal gains)
    diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    assert all(diffs[i] > diffs[i + 1] for i in range(len(diffs) - 1))


def test_lagrange_allocator_never_exceeds_kv_budget() -> None:
    cfg = TreeBudgetConfig()
    sessions = build_sessions(cfg, seed=42)
    for free in (48, 96, 300, 900, 1500, 3000):
        ws = allocate_lagrange_tree_widths(sessions, free, cfg.max_tree_width)
        assert len(ws) == cfg.n_sessions
        assert sum(ws) <= free
        assert all(1 <= w <= cfg.max_tree_width for w in ws)


def test_lagrange_allocates_wider_trees_to_high_gain_sessions() -> None:
    cfg = TreeBudgetConfig()
    sessions = build_sessions(cfg, seed=42)
    ws = allocate_lagrange_tree_widths(sessions, free_kv_blocks=480, max_width=32)
    # Class 0 (high gain) should strictly receive more width than Class 2 (low gain)
    assert ws[0] > ws[2]


def test_novel_pruners_guarantee_zero_oom_and_beat_all_baselines() -> None:
    res = run_benchmark(seed=42)
    lag = res["Lagrange-Budget-TreePruner"]
    hys = res["PressureAware-Hysteresis-WidthCap"]
    stat = res["Static-FullTree-NoBudgetGuard"]
    ar = res["NoSpec-AR-Baseline"]
    assert lag.oom_events == 0 and lag.preemptions_total == 0
    assert hys.oom_events == 0 and hys.preemptions_total == 0
    assert lag.goodput_tok_per_s > hys.goodput_tok_per_s > stat.goodput_tok_per_s > ar.goodput_tok_per_s


def test_static_full_tree_triggers_oom_and_hard_cutoff_collapses_to_ar() -> None:
    res = run_benchmark(seed=42)
    stat = res["Static-FullTree-NoBudgetGuard"]
    cut = res["Hard-Cutoff-SpecDisable-75pct"]
    ar = res["NoSpec-AR-Baseline"]
    assert stat.oom_events >= 100
    assert stat.p99_step_ms > 60.0
    assert abs(cut.goodput_tok_per_s - ar.goodput_tok_per_s) < 1e-6


def test_determinism_across_repeated_runs() -> None:
    r1 = run_benchmark(seed=21)
    r2 = run_benchmark(seed=21)
    assert r1["Lagrange-Budget-TreePruner"] == r2["Lagrange-Budget-TreePruner"]
