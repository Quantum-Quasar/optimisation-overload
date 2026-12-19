"""Unit and physics-parity tests for superconducting-sfq-pulse-nn."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    SfqTechParams,
    evaluate_sfq_design,
    run_benchmark,
    timing_ber,
    wall_multiplier_4k,
)


def test_4k_cryo_wall_multiplier_range() -> None:
    mult = wall_multiplier_4k()
    assert 440.0 < mult < 460.0


def test_jj_jitter_ber_increases_with_depth_and_freq() -> None:
    b_low = timing_ber(10.0, 8)
    b_mid = timing_ber(25.0, 16)
    b_hi = timing_ber(50.0, 64)
    assert b_low < b_mid < b_hi
    assert b_low < 1e-12
    assert b_hi > 1e-3


def test_algo1_aqfp_beats_cmos_with_valid_ber() -> None:
    res = run_benchmark()
    a1 = res["algo1"]
    assert a1.ber_ok
    assert a1.speedup_vs_cmos_energy > 2.5


def test_algo2_pareto_frontier_and_reuse_bound() -> None:
    res = run_benchmark()
    frontier = res["algo2_frontier"]
    assert len(frontier) >= 4
    for a, b in zip(frontier, frontier[1:]):
        assert a.e_wall_fj_mac < b.e_wall_fj_mac
        assert a.mac_throughput_gmac_s < b.mac_throughput_gmac_s
    r_star = res["reuse_breakeven_r_star"]
    a1 = res["algo1"]
    below = evaluate_sfq_design("below", "AQFP", a1.freq_ghz, a1.stage_depth, a1.stream_cycles, max(1, r_star - 10))
    above = evaluate_sfq_design("above", "AQFP", a1.freq_ghz, a1.stage_depth, a1.stream_cycles, r_star + 10)
    assert below.e_wall_fj_mac > res["cmos_wall_fj_mac"]
    assert above.e_wall_fj_mac < res["cmos_wall_fj_mac"]


def test_f1_rsfq_static_bias_loses_to_cmos() -> None:
    res = run_benchmark()
    assert res["f1"].e_wall_fj_mac > 10.0 * res["cmos_wall_fj_mac"]


def test_f2_overclocked_unretimed_fails_ber() -> None:
    res = run_benchmark()
    assert not res["f2"].ber_ok
    assert res["f2"].ber > 1e-3


def test_f3_offchip_weight_streaming_swamped_by_io() -> None:
    res = run_benchmark()
    assert res["f3"].e_wall_fj_mac > 400.0 * res["cmos_wall_fj_mac"]
