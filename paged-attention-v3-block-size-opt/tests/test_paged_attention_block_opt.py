"""Unit and numerical-parity tests for `paged-attention-v3-block-size-opt`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    WorkloadProfile,
    allocated_slots_single,
    eval_analytical_pareto_bopt,
    eval_dual_tier_adaptive_pool,
    evaluate_static_block,
    internal_fragmentation_tokens,
    run_all_benchmarks,
    select_analytical_optimal_b,
    verify_exact_paged_parity,
)


def test_exact_fp64_parity_all_block_sizes() -> None:
    errs = verify_exact_paged_parity(seed=123)
    assert set(errs.keys()) == {"B=8", "B=16", "B=32", "B=64", "dual_tier"}
    for name, err in errs.items():
        assert err < 1e-13, f"{name} exceeded exactness tolerance: {err}"


def test_fragmentation_bounds_exact() -> None:
    for b in (8, 16, 32, 64):
        assert internal_fragmentation_tokens(b, b) == 0
        assert internal_fragmentation_tokens(b + 1, b) == b - 1
        assert allocated_slots_single(b + 1, b) == 2 * b


def test_analytical_optimizer_monotonic_with_length() -> None:
    b_short = select_analytical_optimal_b([96] * 16)
    b_med = select_analytical_optimal_b([1024] * 16)
    b_long = select_analytical_optimal_b([4096] * 16)
    assert b_short <= b_med <= b_long
    assert b_short == 16
    assert b_long == 64


def test_dual_tier_beats_all_static_on_mixed_zipfian() -> None:
    rows = run_all_benchmarks(seed=42)
    mixed = next(r for r in rows if r["workload"] == "mixed_zipfian_prod")
    assert mixed["alg2"].throughput_tok_s > mixed["alg1"].throughput_tok_s
    assert mixed["alg2"].frag_waste_pct < 1.5


def test_dead_end_b64_high_fragmentation_on_short_turns() -> None:
    wl = WorkloadProfile("short", tuple([130] * 64))
    d2 = evaluate_static_block(wl, 64, "D2-B64")
    a1 = eval_analytical_pareto_bopt(wl)
    assert d2.frag_waste_pct > 30.0
    assert a1.throughput_tok_s > d2.throughput_tok_s * 1.4


def test_dead_end_b8_and_b24_throughput_regression() -> None:
    wl = WorkloadProfile("med", tuple([1024] * 32))
    a1 = eval_analytical_pareto_bopt(wl)
    d1 = evaluate_static_block(wl, 8, "D1-B8")
    d3 = evaluate_static_block(wl, 24, "D3-B24")
    assert a1.throughput_tok_s / d1.throughput_tok_s >= 1.75
    assert a1.throughput_tok_s / d3.throughput_tok_s >= 1.85


def test_dual_tier_exact_multiple_zero_waste() -> None:
    wl = WorkloadProfile("exact_64", tuple([2048] * 16))
    m = eval_dual_tier_adaptive_pool(wl)
    assert m.frag_waste_pct == 0.0
    assert m.allocated_tokens == m.actual_tokens
