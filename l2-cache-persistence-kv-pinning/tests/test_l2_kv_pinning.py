"""Unit and numerical parity tests for `l2-cache-persistence-kv-pinning`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    B200_SPEC,
    H100_SPEC,
    DecodeWorkload,
    eval_d1_unpinned_lru,
    eval_d2_greedy_maxpersist_starvation,
    eval_d3_static_uniform_hitratio,
    eval_multitenant_hitratio_partition,
    eval_optwin_prefix_pin,
    run_all_benchmarks,
    verify_exact_attention_parity,
)


def test_exact_fp64_attention_parity_with_outliers():
    res = verify_exact_attention_parity(seed=123)
    assert res["alg1_max_err"] < 1e-13
    assert res["alg2_max_err"] < 1e-13


def test_optwin_respects_streaming_weight_headroom():
    wl = DecodeWorkload("H100-Test", H100_SPEC, 32, 35.0, 1.5, 140.0, 64)
    res = eval_optwin_prefix_pin(wl)
    assert res.persist_window_mb <= H100_SPEC.l2_total_mb - H100_SPEC.weight_tile_l2_need_mb
    assert res.persist_window_mb <= H100_SPEC.l2_max_persist_mb
    assert res.weight_starvation_penalty == 1.0


def test_multitenant_hitratio_beats_optwin_on_oversized_prefix():
    wl = DecodeWorkload("B200-Oversized", B200_SPEC, 64, 160.0, 2.0, 280.0, 128)
    a1 = eval_optwin_prefix_pin(wl)
    a2 = eval_multitenant_hitratio_partition(wl)
    assert a2.hit_ratio < 1.0
    assert a2.prefix_l2_hit_rate > a1.prefix_l2_hit_rate
    assert a2.effective_bw_gbs > a1.effective_bw_gbs


def test_d1_lru_thrashes_when_working_set_exceeds_l2():
    wl = DecodeWorkload("H100-Thrash", H100_SPEC, 64, 32.0, 1.0, 140.0, 128)
    d1 = eval_d1_unpinned_lru(wl)
    a1 = eval_optwin_prefix_pin(wl)
    assert d1.prefix_l2_hit_rate < 0.15
    assert a1.effective_bw_gbs >= 2.5 * d1.effective_bw_gbs


def test_d2_greedy_overpin_starves_weights_and_thrashes():
    wl = DecodeWorkload("H100-Overpin", H100_SPEC, 32, 64.0, 1.5, 140.0, 64)
    d2 = eval_d2_greedy_maxpersist_starvation(wl)
    assert d2.weight_starvation_penalty > 1.30
    assert d2.prefix_l2_hit_rate <= 0.25


def test_d3_static_uniform_hitratio_diluted_by_cold_suffix():
    wl = DecodeWorkload("B200-Dilute", B200_SPEC, 64, 80.0, 2.0, 280.0, 128)
    d3 = eval_d3_static_uniform_hitratio(wl)
    a1 = eval_optwin_prefix_pin(wl)
    assert d3.prefix_l2_hit_rate < 0.50
    assert a1.effective_bw_gbs > 1.8 * d3.effective_bw_gbs


def test_all_benchmarks_have_valid_metrics():
    rows = run_all_benchmarks()
    assert len(rows) == 5
    for r in rows:
        assert r["alg1"].step_time_us > 0
        assert r["alg2"].step_time_us > 0
