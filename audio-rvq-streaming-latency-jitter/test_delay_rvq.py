"""Unit and parity tests for `audio-rvq-streaming-latency-jitter`."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from sim import (  # noqa: E402
    CodecConfig,
    build_delay_pattern,
    deinterleave_delay_pattern,
    estimate_visqol,
    interleave_delay_pattern,
    run_streaming_benchmark_matrix,
    simulate_streaming_method,
    verify_delay_bijection_parity,
)


def test_delay_pattern_exact_bijection_all_modes() -> None:
    bij = verify_delay_bijection_parity(seed=2029)
    assert bij["total_mismatches"] == 0
    assert bij["step_count_errors"] == 0
    assert bij["causal_order_errors"] == 0


def test_linear_delay_exact_step_count_T_plus_Q_minus_1() -> None:
    for Q in (8, 16, 32):
        T = 50
        delays = build_delay_pattern(Q, "linear_delay_ungrouped")
        assert delays == tuple(range(Q))
        tokens = np.arange(T * Q, dtype=np.int32).reshape(T, Q)
        stream = interleave_delay_pattern(tokens, delays)
        assert stream.shape == (T + Q - 1, Q)
        recovered = deinterleave_delay_pattern(stream, delays)
        assert np.array_equal(tokens, recovered)


def test_grouped_stagger_preserves_semantic_causality_and_caps_lookahead() -> None:
    for hz, max_d in ((12.5, 1), (25.0, 2), (50.0, 4)):
        for Q in (8, 16, 32):
            d = build_delay_pattern(Q, "delay_rvq_stream", hz)
            assert len(d) == Q
            assert d[0] == 0
            assert all(d[q] >= 1 for q in range(1, Q))
            assert all(d[q] <= d[q + 1] for q in range(Q - 1))
            assert max(d) <= max_d


def test_delay_rvq_meets_all_slas_across_all_9_cells() -> None:
    mat = run_streaming_benchmark_matrix()
    assert len(mat) == 9
    for (hz, Q), cell in mat.items():
        r = cell["delay_rvq_stream"]
        assert r.meets_150ms_budget, f"Failed 150ms budget at {hz}Hz Q={Q}: TTFA={r.e2e_ttfa_ms}"
        assert r.meets_quality_floor, f"Failed quality at {hz}Hz Q={Q}: ViSQOL={r.visqol_score}"
        assert r.meets_underrun_floor, f"Failed underrun at {hz}Hz Q={Q}: {r.underrun_rate}"
        assert r.rtf <= 1.0


def test_flat_ar_violates_realtime_at_high_q_and_50hz() -> None:
    mat = run_streaming_benchmark_matrix()
    for Q in (8, 16, 32):
        r = mat[(50.0, Q)]["flat_ar"]
        assert r.rtf > 1.0
        assert r.underrun_rate > 0.90
        assert not r.meets_150ms_budget


def test_parallel_independent_quality_collapse_and_coarse_blocking() -> None:
    mat = run_streaming_benchmark_matrix()
    for cell in mat.values():
        assert not cell["parallel_independent"].meets_quality_floor
        assert cell["parallel_independent"].visqol_score < 3.25
        assert not cell["coarse_first_unpipelined"].meets_150ms_budget
        assert cell["coarse_first_unpipelined"].e2e_ttfa_ms > 200.0


def test_ungrouped_linear_delay_exceeds_150ms_at_q32() -> None:
    mat = run_streaming_benchmark_matrix()
    for hz in (12.5, 25.0, 50.0):
        lin = mat[(hz, 32)]["linear_delay_ungrouped"]
        grp = mat[(hz, 32)]["delay_rvq_stream"]
        assert lin.e2e_ttfa_ms > 200.0
        assert not lin.meets_150ms_budget
        assert grp.e2e_ttfa_ms < 110.0
        assert grp.meets_150ms_budget


def test_visqol_monotonicity_with_causal_conditioning() -> None:
    for Q in (8, 16, 32):
        mos_par = estimate_visqol(Q, build_delay_pattern(Q, "parallel_independent"), False)
        mos_grp = estimate_visqol(Q, build_delay_pattern(Q, "delay_rvq_stream", 50.0), False)
        mos_flat = estimate_visqol(Q, tuple(range(Q)), True)
        assert mos_par < mos_grp <= mos_flat


def test_streaming_simulator_determinism() -> None:
    cfg = CodecConfig(frame_rate_hz=25.0, num_codebooks=16)
    r1 = simulate_streaming_method("delay_rvq_stream", cfg, seed=99)
    r2 = simulate_streaming_method("delay_rvq_stream", cfg, seed=99)
    assert r1 == r2
