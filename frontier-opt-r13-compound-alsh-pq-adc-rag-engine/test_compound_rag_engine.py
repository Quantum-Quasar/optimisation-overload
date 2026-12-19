"""
Pytest suite for Round 13:
Compounded ALSH MIPS + FAISS PQ-ADC LUT Scan + Xor-Filter Negative-Probe Sublinear RAG Engine.
"""

from __future__ import annotations

import numpy as np
import pytest

from sim import (
    ALSHIndex,
    PQADCIndex,
    XorFilter16,
    alsh_transform_db,
    alsh_transform_query,
    benchmark_unequal_norm_mips_stress,
    run_full_benchmark,
)


@pytest.fixture(scope="module")
def full_report():
    return run_full_benchmark(seed=42)


def test_xor_filter_zero_false_negatives_and_low_fp():
    keys = [100 + i * 17 for i in range(500)]
    xf = XorFilter16(keys, seed=123)
    for k in keys:
        assert xf.query(k) is True
    fp = sum(1 for k in range(1_000_000, 1_010_000) if xf.query(k))
    assert fp < 10  # 16-bit fingerprint expected ~0.15 FP in 10k probes


def test_xor_filter_negative_query_instant_rejection(full_report):
    assert full_report["xor_fn"] == 0
    assert full_report["neg_rejected"] == full_report["neg_total"]


def test_alsh_exact_inner_product_preservation():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((256, 64))
    q = rng.standard_normal(64)
    P_db, U = alsh_transform_db(X)
    Q_q = alsh_transform_query(q)
    alsh_dots = P_db @ Q_q
    expected = (X / U) @ (q / np.linalg.norm(q))
    assert np.max(np.abs(alsh_dots - expected)) < 1e-12


def test_alsh_unequal_norm_mips_beats_naive_simhash():
    stress = benchmark_unequal_norm_mips_stress(seed=77)
    assert stress["naive_simhash_cosine_recall10"] == 0.0
    assert stress["alsh_cosine_recall10"] >= 0.80
    assert stress["naive_simhash_distractors"] >= 450
    assert stress["alsh_distractors"] < 25


def test_pq_adc_lut_matches_exact_decoded_dot_product():
    rng = np.random.default_rng(19)
    X = rng.standard_normal((1024, 64)).astype(np.float32)
    q = rng.standard_normal(64).astype(np.float64)
    pq = PQADCIndex(X, M=8, K_c=64, kmeans_iters=6, seed=19)

    ids = np.arange(256, dtype=np.int32)
    q_sub = q.reshape(8, 8)
    lut_f64 = np.einsum("md,mkd->mk", q_sub, pq.centroids.astype(np.float64))
    adc_scores = np.sum(lut_f64[np.arange(8)[None, :], pq.codes[ids]], axis=1)
    decoded_dots = pq.decode_vectors(ids).astype(np.float64) @ q
    assert np.max(np.abs(adc_scores - decoded_dots)) < 1e-12


def test_pq_32x_memory_compression(full_report):
    brute, _, pq_only, comp = full_report["ablations"]
    assert brute.mem_compression == pytest.approx(1.0)
    assert pq_only.mem_compression == pytest.approx(32.0)
    assert comp.mem_compression == pytest.approx(32.0)


def test_compounded_recall_at_10_on_positive_mips(full_report):
    _, alsh_only, pq_only, comp = full_report["ablations"]
    assert alsh_only.recall_at_10 >= 0.90
    assert pq_only.recall_at_10 >= 0.95
    assert comp.recall_at_10 >= 0.90


def test_compounded_work_collapse_and_ablation_monotonicity(full_report):
    brute, alsh_only, pq_only, comp = full_report["ablations"]
    assert alsh_only.avg_ops_per_query < brute.avg_ops_per_query
    assert pq_only.avg_ops_per_query < brute.avg_ops_per_query
    assert comp.avg_ops_per_query < alsh_only.avg_ops_per_query
    assert comp.avg_ops_per_query < pq_only.avg_ops_per_query
    assert comp.op_collapse_vs_brute >= 50.0


def test_compounded_wall_clock_speedup(full_report):
    _, _, _, comp = full_report["ablations"]
    assert comp.wall_speedup_vs_brute >= 5.0


def test_alsh_candidate_narrowing_sublinear_fraction(full_report):
    brute, alsh_only, _, comp = full_report["ablations"]
    assert alsh_only.avg_candidates_pos < 0.20 * brute.avg_candidates_pos
    assert comp.avg_candidates_pos == pytest.approx(alsh_only.avg_candidates_pos)
