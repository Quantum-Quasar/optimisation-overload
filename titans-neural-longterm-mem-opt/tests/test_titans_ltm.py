"""Unit and numerical-parity tests for `titans-neural-longterm-mem-opt/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    algo1_chunked_minibatch_gemm,
    algo2_associative_scan_exact_online,
    hbm_and_ai_model,
    make_titans_stream,
    run_benchmark_suite,
    sequential_chunked_minibatch_ref,
    sequential_online_titans_ref,
)


def test_algo1_exact_parity_across_chunk_sizes():
    inp = make_titans_stream(T=64, d=12, seed=7)
    for B in (4, 8, 16, 32):
        M_ref, S_ref, Y_ref = sequential_chunked_minibatch_ref(inp, chunk_size=B)
        M_got, S_got, Y_got = algo1_chunked_minibatch_gemm(inp, chunk_size=B)
        assert np.max(np.abs(M_got - M_ref)) < 1e-12
        assert np.max(np.abs(S_got - S_ref)) < 1e-12
        assert np.max(np.abs(Y_got - Y_ref)) < 1e-12


def test_algo1_chunk_size_1_matches_online_exact():
    inp = make_titans_stream(T=32, d=10, seed=11)
    M_on, S_on, Y_on = sequential_online_titans_ref(inp)
    M_c1, S_c1, Y_c1 = algo1_chunked_minibatch_gemm(inp, chunk_size=1)
    assert np.max(np.abs(M_c1 - M_on)) < 1e-13
    assert np.max(np.abs(S_c1 - S_on)) < 1e-13
    assert np.max(np.abs(Y_c1 - Y_on)) < 1e-13


def test_algo2_exact_parity_with_sequential_online():
    inp = make_titans_stream(T=64, d=8, seed=19)
    M_ref, S_ref, Y_ref = sequential_online_titans_ref(inp)
    M_got, S_got, Y_got = algo2_associative_scan_exact_online(inp)
    assert np.max(np.abs(M_got - M_ref)) < 1e-12
    assert np.max(np.abs(S_got - S_ref)) < 1e-12
    assert np.max(np.abs(Y_got - Y_ref)) < 1e-12


def test_algo2_non_power_of_two_length():
    inp = make_titans_stream(T=37, d=6, seed=23)
    M_ref, S_ref, Y_ref = sequential_online_titans_ref(inp)
    M_got, S_got, Y_got = algo2_associative_scan_exact_online(inp)
    assert np.max(np.abs(M_got - M_ref)) < 1e-12
    assert np.max(np.abs(S_got - S_ref)) < 1e-12
    assert np.max(np.abs(Y_got - Y_ref)) < 1e-12


def test_hbm_state_traffic_scales_inversely_with_chunk_size():
    hbm_1, ai_1 = hbm_and_ai_model(T=128, d=16, chunk_size=1)
    hbm_16, ai_16 = hbm_and_ai_model(T=128, d=16, chunk_size=16)
    assert hbm_1 == 16 * hbm_16
    assert ai_16 > 8.0 * ai_1


def test_falsified_dead_ends_fail_contracts():
    res = run_benchmark_suite()
    assert res["f1"].final_mem_norm > 8.0 * res["algo2"].final_mem_norm
    assert res["f1"].recall_mse > 4.0 * res["algo2"].recall_mse
    assert res["f2"].max_output_err > 1.0 and res["f2"].recall_mse > 20.0 * res["algo1"].recall_mse
    assert res["f3"].parallel_depth == 128
