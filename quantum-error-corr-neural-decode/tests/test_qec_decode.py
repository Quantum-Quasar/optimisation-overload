"""Unit & numerical-parity tests for `quantum-error-corr-neural-decode/`."""

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    benchmark_lut_bypass_rate,
    benchmark_sliding_window_merge,
    build_local_syndrome_adjacency,
    falsify_greedy_distance_five,
    gnn_decoder_dense_reference,
    gnn_decoder_local_sparse_asic,
    qec_cryo_asic_latency_model,
)


def test_sparse_gnn_exact_parity():
    rng = np.random.default_rng(7)
    adj, nbrs = build_local_syndrome_adjacency(48, max_deg=4)
    x = rng.standard_normal((48, 16))
    ws = [
        (rng.standard_normal((16, 16)) * 0.2, rng.standard_normal((16, 16)) * 0.2)
        for _ in range(3)
    ]
    h_ref = gnn_decoder_dense_reference(x, adj, ws)
    h_sp = gnn_decoder_local_sparse_asic(x, nbrs, ws)
    assert np.max(np.abs(h_ref - h_sp)) < 1e-12


def test_lut_bypass_high_hit_rate_and_exact_clear():
    res = benchmark_lut_bypass_rate(d=5, p_phys=1e-3, n_rounds=1000, seed=13)
    assert res["lut_hit_rate"] > 0.85
    assert res["lut_syndrome_clear_rate"] == 1.0


def test_sliding_window_zero_seam_mismatches():
    res = benchmark_sliding_window_merge(d=5, total_rounds=60, seed=19)
    assert res["seam_mismatches"] == 0.0
    assert res["window_width"] == 5.0


def test_greedy_decoder_falsified_on_distance_five():
    gf = falsify_greedy_distance_five()
    assert gf["error_weight"] == 2
    assert gf["optimal_logical_err"] == 0
    assert gf["greedy_logical_err"] == 1


def test_sub_microsecond_asic_latency_and_backlog():
    lat = qec_cryo_asic_latency_model(cycle_budget_ns=1000.0, lut_hit_rate=0.95)
    assert lat["windowed_lut_gnn"].meets_sub_us
    assert lat["windowed_lut_gnn"].backlog_ratio_rho < 1.0
    assert not lat["dense_transformer"].meets_sub_us
    assert not lat["global_mwpm"].meets_sub_us
