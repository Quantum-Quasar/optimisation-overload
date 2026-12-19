"""Unit and numerical-parity tests for `alibi-rope-hybrid-extrapolation`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    alibi_entropy_upper_bound,
    evaluate_strategy,
    log_entropy_scale,
    run_all_benchmarks,
    verify_exact_hybrid_parity,
)


def test_exact_fp64_chunked_nope_parity() -> None:
    p = verify_exact_hybrid_parity(seed=99)
    assert p["nope_chunk_max_err"] < 1e-13
    assert p["alibi_bound_margin"] >= 0.0


def test_alibi_entropy_bound_decreases_with_slope() -> None:
    h_small = alibi_entropy_upper_bound(0.0625)
    h_med = alibi_entropy_upper_bound(0.125)
    h_large = alibi_entropy_upper_bound(0.25)
    assert h_small > h_med > h_large > 0.0


def test_log_entropy_scale_monotonic_and_unit_at_train() -> None:
    assert abs(log_entropy_scale(4096) - 1.0) < 1e-12
    assert log_entropy_scale(65_536) > 1.3
    assert log_entropy_scale(1_048_576) > 1.65


def test_hybrid_algorithms_generalize_to_1m_zero_finetune() -> None:
    a1 = evaluate_strategy("Entropy-Bounded-ALiBi-RoPE-NoPE-Hybrid", 1_048_576, seed=42)
    a2 = evaluate_strategy("Adaptive-Head-Slope-Hybrid-Router", 1_048_576, seed=42)
    assert a1.needle_recall_pct >= 99.0
    assert a2.needle_recall_pct >= 99.5
    assert a2.needle_attn_mass > a1.needle_attn_mass


def test_all_three_dead_ends_falsified_at_1m() -> None:
    d1 = evaluate_strategy("DeadEnd-D1-Pure-RoPE-Extrap", 1_048_576, seed=42)
    d2 = evaluate_strategy("DeadEnd-D2-Pure-ALiBi", 1_048_576, seed=42)
    d3 = evaluate_strategy("DeadEnd-D3-Unscaled-NoPE", 1_048_576, seed=42)
    assert d1.needle_recall_pct < 5.0
    assert d2.needle_recall_pct < 5.0
    assert d3.needle_recall_pct < 35.0


def test_benchmark_determinism() -> None:
    r1 = run_all_benchmarks(seed=7)
    r2 = run_all_benchmarks(seed=7)
    assert r1 == r2
