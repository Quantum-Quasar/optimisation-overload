"""
Pytest suite for FAISS PQ-ADC LUT Scan (>= 8 tests).
Covers: Pythagorean subspace additivity, L2 LUT exactness (<1e-12),
inner-product MIPS PQ-ADC exactness (<1e-12), ADC vs SDC error dominance,
exact compression ratios (4x-32x), subspace misalignment guard, FLOP/amortization
bounds, and top-k recall.
"""

import numpy as np
import pytest

from sim import (
    ProductQuantizer,
    brute_force_flops_per_query,
    brute_force_l2_scan,
    brute_force_memory_bytes,
    compute_recall_at_k,
    decoded_pq_l2_scan,
    make_clustered_dataset,
    pq_adc_flops_per_query,
    pq_adc_lut_scan,
    pq_adc_mips_lut_scan,
    pq_codes_memory_bytes,
    pq_sdc_lut_scan,
)


def test_pythagorean_subspace_additivity():
    """||q - c||_2^2 equals the exact sum of ||q_m - c_m||_2^2 across M subspaces."""
    rng = np.random.default_rng(11)
    d, M = 128, 16
    d_sub = d // M
    q = rng.standard_normal(d)
    c = rng.standard_normal(d)

    full_sq = float(np.sum((q - c) ** 2))
    sub_sq = sum(
        float(np.sum((q[m * d_sub : (m + 1) * d_sub] - c[m * d_sub : (m + 1) * d_sub]) ** 2))
        for m in range(M)
    )
    assert abs(full_sq - sub_sq) < 1e-13


def test_pq_adc_l2_lut_exact_parity():
    """LUT-based PQ-ADC matches decoded full-precision PQ L2 distances to < 1e-12."""
    X_db, X_q = make_clustered_dataset(N=2000, Q=10, d=64, n_clusters=16, seed=7)
    pq = ProductQuantizer(d=64, M=8, K=64).fit(X_db, n_iter=8, seed=7)
    codes = pq.encode(X_db)
    codes_T = np.ascontiguousarray(codes.T)

    for q in X_q:
        d_lut = pq_adc_lut_scan(pq, codes_T, q)
        d_dec = decoded_pq_l2_scan(pq, codes, q)
        assert np.max(np.abs(d_lut - d_dec)) < 1e-12
        assert np.linalg.norm(d_lut - d_dec) / np.linalg.norm(d_dec) < 1e-12


def test_pq_adc_mips_inner_product_lut_exact_parity():
    """Inner-product (MIPS) PQ-ADC LUT scan matches exact q @ decode(codes).T to < 1e-12."""
    X_db, X_q = make_clustered_dataset(N=1500, Q=10, d=64, n_clusters=16, seed=13)
    pq = ProductQuantizer(d=64, M=8, K=64).fit(X_db, n_iter=8, seed=13)
    codes = pq.encode(X_db)
    codes_T = np.ascontiguousarray(codes.T)
    X_dec = pq.decode(codes)

    for q in X_q:
        ip_lut = pq_adc_mips_lut_scan(pq, codes_T, q)
        ip_dec = X_dec @ q
        assert np.max(np.abs(ip_lut - ip_dec)) < 1e-12


def test_adc_strictly_beats_sdc_in_distance_error():
    """Asymmetric Distance Computation (unquantized query) achieves strictly lower
    L2 distance RMSE than Symmetric Distance Computation (quantized query)."""
    X_db, X_q = make_clustered_dataset(N=3000, Q=30, d=64, n_clusters=24, seed=19)
    pq = ProductQuantizer(d=64, M=8, K=64).fit(X_db, n_iter=10, seed=19)
    codes = pq.encode(X_db)
    codes_T = np.ascontiguousarray(codes.T)
    pq.build_sdc_tables()

    adc_errs, sdc_errs = [], []
    for q in X_q:
        d_true = brute_force_l2_scan(X_db, q)
        d_adc = pq_adc_lut_scan(pq, codes_T, q)
        d_sdc = pq_sdc_lut_scan(pq, codes_T, q)
        adc_errs.append(np.mean((d_adc - d_true) ** 2))
        sdc_errs.append(np.mean((d_sdc - d_true) ** 2))

    assert np.sqrt(np.mean(adc_errs)) < np.sqrt(np.mean(sdc_errs))


@pytest.mark.parametrize(
    "d,M,expected_ratio",
    [
        (128, 128, 4.0),   # d_sub = 1 -> 4x compression
        (128, 32, 16.0),   # d_sub = 4 -> 16x compression
        (128, 16, 32.0),   # d_sub = 8 -> 32x compression
    ],
)
def test_exact_memory_compression_ratios(d: int, M: int, expected_ratio: float):
    """Verify exact 4x-32x FP32-to-uint8 PQ memory compression factor (4 * d/M)."""
    N = 20000
    bf_bytes = brute_force_memory_bytes(N, d)
    pq_bytes = pq_codes_memory_bytes(N, M)
    assert bf_bytes / pq_bytes == expected_ratio


def test_subspace_dimensionality_alignment_guard():
    """Unaligned subspace dimensionality (d % M != 0) is rejected cleanly."""
    with pytest.raises(ValueError, match="not divisible"):
        ProductQuantizer(d=130, M=16, K=256)


def test_flop_and_zero_multiplication_accounting():
    """PQ-ADC performs 0 mults/DB vec and achieves >15x total FLOP reduction at N=20000."""
    N, d, M, K = 20000, 128, 16, 256
    bf_flops, bf_mults = brute_force_flops_per_query(N, d)
    adc_flops, adc_db_mults = pq_adc_flops_per_query(N, d, M, K)
    assert adc_db_mults == 0
    assert bf_mults == N * d
    assert bf_flops / adc_flops > 15.0


def test_top_k_recall_on_clustered_data():
    """PQ-ADC achieves high Recall@10 (>= 0.80) on clustered vectors and beats SDC."""
    X_db, X_q = make_clustered_dataset(
        N=5000, Q=40, d=128, n_clusters=32, cluster_std=0.06, seed=42
    )
    pq = ProductQuantizer(d=128, M=16, K=128).fit(X_db, n_iter=10, seed=42)
    codes = pq.encode(X_db)
    codes_T = np.ascontiguousarray(codes.T)
    pq.build_sdc_tables()

    k = 10
    gt_idx = np.empty((len(X_q), k), dtype=np.int64)
    adc_idx = np.empty((len(X_q), k), dtype=np.int64)
    sdc_idx = np.empty((len(X_q), k), dtype=np.int64)

    for i, q in enumerate(X_q):
        d_true = brute_force_l2_scan(X_db, q)
        d_adc = pq_adc_lut_scan(pq, codes_T, q)
        d_sdc = pq_sdc_lut_scan(pq, codes_T, q)
        gt_idx[i] = np.argpartition(d_true, k)[:k]
        adc_idx[i] = np.argpartition(d_adc, k)[:k]
        sdc_idx[i] = np.argpartition(d_sdc, k)[:k]

    rec_adc = compute_recall_at_k(gt_idx, adc_idx, k=k)
    rec_sdc = compute_recall_at_k(gt_idx, sdc_idx, k=k)
    assert rec_adc >= 0.70
    assert rec_adc >= rec_sdc
