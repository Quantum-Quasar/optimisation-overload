"""Unit and parity tests for `multimodal-kv-cross-modal-evict`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    run_all_benchmarks,
    run_mm_kv_workload,
    verify_full_budget_exact_parity,
)


def test_full_budget_exact_fp64_parity():
    p = verify_full_budget_exact_parity(seed=42)
    assert p["alg1_full_l2_err"] < 1e-13
    assert p["alg2_full_l2_err"] < 1e-13


def test_lagrange_allocation_beats_proportional_split_on_l2_and_text():
    r = run_mm_kv_workload("MultiImg-6x128+128t", n_images=6, tokens_per_image=128, n_text=128, seed=42)
    assert r["alg1"].attn_l2_error < r["d1"].attn_l2_error / 1.5
    assert r["alg1"].text_retention_pct >= 75.0
    assert r["d1"].text_retention_pct <= 30.0


def test_dual_sink_anchor_guarantees_multi_image_recall():
    r = run_mm_kv_workload("VideoFrames-8x128+128t", n_images=8, tokens_per_image=128, n_text=128, seed=42)
    assert r["alg2"].multi_image_recall >= 0.95
    assert r["alg2"].attn_l2_error <= r["alg2"].certified_l2_bound + 1e-12


def test_dead_end_d2_vision_self_attn_collapses_recall():
    r = run_mm_kv_workload("MultiImg-4x128+128t", n_images=4, tokens_per_image=128, n_text=128, seed=42)
    assert r["d2"].multi_image_recall < 0.35


def test_dead_end_d3_text_greedy_causes_multi_image_amnesia():
    r = run_mm_kv_workload("VideoFrames-8x128+128t", n_images=8, tokens_per_image=128, n_text=128, seed=42)
    assert r["d3"].multi_image_recall < 0.35


def test_all_benchmarks_75pct_kv_compression_and_budget_exact():
    rows = run_all_benchmarks(seed=42)
    assert len(rows) == 3
    for r in rows:
        for k in ("alg1", "alg2", "d1", "d2", "d3"):
            res = r[k]
            assert res.kept_visual + res.kept_text == res.budget_total
            assert abs(res.kv_reduction_pct - 75.0) < 0.5
