"""Unit and numerical-parity tests for `rwkv7-goose-state-evolution-opt/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    algo1_chunked_wy_parallel_scan,
    algo2_fused_sram_o1_decode,
    make_rwkv7_overwrite_stream,
    run_benchmark_suite,
    sequential_rwkv7_ref,
    traffic_and_ai_model,
)


def test_algo1_wy_exact_parity_across_chunk_sizes():
    inp = make_rwkv7_overwrite_stream(T=64, d=12, seed=9)
    S_ref, Y_ref = sequential_rwkv7_ref(inp)
    for C in (1, 4, 8, 16, 32):
        S_got, Y_got = algo1_chunked_wy_parallel_scan(inp, chunk_size=C)
        assert np.max(np.abs(S_got - S_ref)) < 1e-12
        assert np.max(np.abs(Y_got - Y_ref)) < 1e-12


def test_algo2_fused_decode_exact_parity():
    inp = make_rwkv7_overwrite_stream(T=64, d=12, seed=13)
    S_ref, Y_ref = sequential_rwkv7_ref(inp)
    S_got, Y_got = algo2_fused_sram_o1_decode(inp)
    assert np.max(np.abs(S_got - S_ref)) < 1e-13
    assert np.max(np.abs(Y_got - Y_ref)) < 1e-13


def test_o1_decode_footprint_invariant_to_sequence_length():
    b_short, _, _ = traffic_and_ai_model(T=128, d=16, chunk_size=1, hbm_passes_per_step=1)
    b_long, _, _ = traffic_and_ai_model(T=65536, d=16, chunk_size=1, hbm_passes_per_step=1)
    assert b_short == b_long == 16 * 16 * 2


def test_chunked_wy_beats_unfused_hbm_by_order_of_magnitude():
    _, hbm_wy, ai_wy = traffic_and_ai_model(T=128, d=16, chunk_size=16, hbm_passes_per_step=1)
    _, hbm_unfused, ai_unfused = traffic_and_ai_model(T=128, d=16, chunk_size=1, hbm_passes_per_step=4)
    assert hbm_unfused > 10 * hbm_wy
    assert ai_wy > 10.0 * ai_unfused


def test_zero_decay_edge_case_division_free_stability():
    inp = make_rwkv7_overwrite_stream(T=32, d=8, seed=21)
    inp_tiny = type(inp)(
        w=np.full_like(inp.w, 1e-6),
        kappa_hat=inp.kappa_hat,
        a=inp.a,
        k=inp.k,
        v=inp.v,
        r=inp.r,
    )
    S_ref, Y_ref = sequential_rwkv7_ref(inp_tiny)
    S_got, Y_got = algo1_chunked_wy_parallel_scan(inp_tiny, chunk_size=8)
    assert np.all(np.isfinite(S_got)) and np.all(np.isfinite(Y_got))
    assert np.max(np.abs(S_got - S_ref)) < 1e-13
    assert np.max(np.abs(Y_got - Y_ref)) < 1e-13


def test_falsified_dead_ends_confirmed():
    res = run_benchmark_suite()
    assert res["f1"].overwrite_recall_mse > 5.0 * res["algo1"].overwrite_recall_mse
    assert not res["f2"].numerically_stable
    assert res["f3"].arithmetic_intensity < 1.0
