"""Unit and numerical-parity tests for `int8-kv-per-token-asymmetric`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    _quant_asym_axis,
    _quant_sym_axis,
    generate_kv_workload,
    run_alg1_int8_asym_pertoken_sink,
    run_alg2_int8_hybrid_kchan_vtok_sink,
    run_all_benchmarks,
    run_d1_int8_sym_pertensor_nosink,
    run_d2_int8_sym_pertoken_nosink,
    run_d3_int4_sym_nosink,
)


def test_asymmetric_beats_symmetric_on_positive_shift() -> None:
    rng = np.random.default_rng(11)
    x = rng.uniform(5.0, 6.0, size=(32, 128))
    x_asym = _quant_asym_axis(x, axis=1, bits=8)
    x_sym = _quant_sym_axis(x, axis=1, bits=8)
    mse_asym = float(np.mean((x - x_asym) ** 2))
    mse_sym = float(np.mean((x - x_sym) ** 2))
    assert mse_asym < mse_sym * 0.05


def test_sink_pinning_exact_zero_mse() -> None:
    q, k, v, sink_len, needle_pos = generate_kv_workload("longctx_needle_1k_sinks", 7231)
    a1 = run_alg1_int8_asym_pertoken_sink(q, k, v, sink_len, needle_pos)
    a2 = run_alg2_int8_hybrid_kchan_vtok_sink(q, k, v, sink_len, needle_pos)
    d1 = run_d1_int8_sym_pertensor_nosink(q, k, v, sink_len, needle_pos)
    assert a1.sink_mse == 0.0 and a2.sink_mse == 0.0
    assert d1.sink_mse > 0.0


def test_hybrid_dominates_pertoken_and_dead_ends() -> None:
    q, k, v, sink_len, needle_pos = generate_kv_workload("heavy_asym_post_silu_head", 7232)
    a1 = run_alg1_int8_asym_pertoken_sink(q, k, v, sink_len, needle_pos)
    a2 = run_alg2_int8_hybrid_kchan_vtok_sink(q, k, v, sink_len, needle_pos)
    d1 = run_d1_int8_sym_pertensor_nosink(q, k, v, sink_len, needle_pos)
    d2 = run_d2_int8_sym_pertoken_nosink(q, k, v, sink_len, needle_pos)
    d3 = run_d3_int4_sym_nosink(q, k, v, sink_len, needle_pos)
    assert a2.attn_sqnr_db > a1.attn_sqnr_db + 3.0
    assert a2.attn_sqnr_db > d2.attn_sqnr_db + 8.0
    assert a2.attn_sqnr_db > d1.attn_sqnr_db + 15.0
    assert a2.attn_sqnr_db > d3.attn_sqnr_db + 25.0


def test_needle_retrieval_accuracy() -> None:
    for r in run_all_benchmarks():
        assert r["alg1"].needle_top1_acc == 1.0
        assert r["alg2"].needle_top1_acc == 1.0


def test_memory_compression_budget() -> None:
    for r in run_all_benchmarks():
        assert r["alg1"].eff_bits_per_elem < 8.35
        assert r["alg2"].eff_bits_per_elem < 8.25


def test_deterministic_benchmarks() -> None:
    r1 = run_all_benchmarks()
    r2 = run_all_benchmarks()
    for a, b in zip(r1, r2):
        assert a["alg1"].attn_sqnr_db == b["alg1"].attn_sqnr_db
        assert a["alg2"].attn_sqnr_db == b["alg2"].attn_sqnr_db
