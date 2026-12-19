"""Unit and parity tests for `embedding-table-int4-hash-coalesce`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    EmbedConfig,
    dead_end_random_hash_collision_fp64,
    dequantize_int4_reference,
    evaluate_config,
    freq_sorted_hotrow_l2pin_hybrid_fp64,
    quantize_rows_int4,
    verify_numerical_parity,
    warp_coalesced_int4_packgather_fp64,
)


def test_exact_int4_dequant_parity() -> None:
    res = verify_numerical_parity(seed=91)
    assert res["a1_dequant_parity_err"] < 1e-13


def test_hotrow_hybrid_zero_error_on_hot_ids() -> None:
    rng = np.random.default_rng(17)
    N, D, hot_k = 128, 64, 16
    w = rng.standard_normal((N, D))
    p_cold, s_cold, z_cold = quantize_rows_int4(w[hot_k:])
    hot_ids = np.arange(hot_k)
    out, hits = freq_sorted_hotrow_l2pin_hybrid_fp64(w[:hot_k], p_cold, s_cold, z_cold, hot_ids, hot_k)
    assert hits == hot_k
    assert float(np.max(np.abs(out - w[:hot_k]))) == 0.0


def test_dead_end_d2_higher_weighted_error_than_hybrid() -> None:
    res = verify_numerical_parity(seed=42)
    assert res["a2_rel_l2_err"] < res["d2_rel_l2_err"]
    assert res["err_reduction_a2_vs_d2"] >= 2.0


def test_dead_end_d3_random_hash_collision_falsified() -> None:
    res = verify_numerical_parity(seed=42)
    assert res["d3_rel_l2_err"] > 0.5


def test_dead_end_d1_uncoalesced_fp16_falsified() -> None:
    cfg = EmbedConfig("DLRM-100B", 100_000_000, 256, 262_144, 65_536, 0.80)
    m = evaluate_config(cfg)
    assert m["d1"].latency_us / m["alg2"].latency_us >= 12.0
    assert m["d2"].hbm_bytes_per_batch / m["alg2"].hbm_bytes_per_batch >= 4.5
    assert m["d1"].table_footprint_gb / m["alg2"].table_footprint_gb >= 3.5


def test_nibble_pack_unpack_all_16_values() -> None:
    w = np.linspace(-1.0, 1.0, 32, dtype=np.float64).reshape(1, 32)
    packed, scales, zeros = quantize_rows_int4(w)
    ref = dequantize_int4_reference(packed, scales, zeros, np.array([0]))
    a1 = warp_coalesced_int4_packgather_fp64(packed, scales, zeros, np.array([0]))
    assert float(np.max(np.abs(a1 - ref))) < 1e-13
