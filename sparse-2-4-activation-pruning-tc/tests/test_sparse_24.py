"""Unit and numerical-parity tests for `sparse-2-4-activation-pruning-tc`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    SparseGemmShape,
    compress_2_4_fp64,
    decompress_2_4_fp64,
    model_hardware_metrics,
    salience_protected_2_4_gemm_fp64,
    sparse_tc_mma_2_4_gemm_fp64,
    verify_numerical_parity_and_outliers,
)


def test_exact_2_4_mma_parity_and_zero_violations():
    p = verify_numerical_parity_and_outliers(seed=77)
    assert p["mma_parity_err"] < 1e-13
    assert p["structural_violations"] == 0.0


def test_2_4_metadata_indices_strictly_sorted_in_range():
    rng = np.random.default_rng(19)
    A = rng.standard_normal((16, 64))
    vals, idx = compress_2_4_fp64(A)
    assert vals.shape == (16, 32)
    assert idx.shape == (16, 32)
    ig = idx.reshape(16, 16, 2)
    assert np.all((ig >= 0) & (ig <= 3))
    assert np.all(ig[..., 0] < ig[..., 1])


def test_exact_preservation_when_already_2_4_sparse():
    rng = np.random.default_rng(31)
    A = rng.standard_normal((12, 32))
    v1, i1 = compress_2_4_fp64(A)
    A_sp = decompress_2_4_fp64(v1, i1)
    v2, i2 = compress_2_4_fp64(A_sp)
    A_sp2 = decompress_2_4_fp64(v2, i2)
    assert np.max(np.abs(A_sp - A_sp2)) < 1e-15


def test_outlier_collision_falsifies_naive_d3():
    p = verify_numerical_parity_and_outliers(seed=42)
    assert p["d3_outlier_rel_err"] > 0.20
    assert p["a2_outlier_rel_err"] < p["d3_outlier_rel_err"] / 3.0


def test_unstructured_mask_slower_than_dense_and_sparse_tc():
    m = model_hardware_metrics(SparseGemmShape("Test-8K", 4096, 28672, 8192))
    assert m["d2"].time_us > m["d1"].time_us
    assert m["d2"].time_us > 10.0 * m["alg2"].time_us
    assert m["d2"].compressed_bytes > m["d1"].compressed_bytes


def test_salience_protected_speedup_over_dense():
    m = model_hardware_metrics(SparseGemmShape("Test-4K", 2048, 11008, 4096))
    assert m["d1"].time_us / m["alg2"].time_us >= 1.70
    assert m["alg1"].compressed_bytes < m["d1"].compressed_bytes
