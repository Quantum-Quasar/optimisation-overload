"""Unit and numerical-parity tests for `block-diagonal-monarch-matrix-gemm`."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    MonarchShape,
    fused_smem_permute_monarch_fp64,
    materialize_monarch_dense,
    model_hardware_metrics,
    tc_aligned_monarch_bmm_fp64,
    verify_numerical_parity,
)


def test_exact_fp64_parity_and_hadamard():
    p = verify_numerical_parity(seed=99)
    assert p["a1_max_err"] < 1e-12
    assert p["a2_max_err"] < 1e-12
    assert p["hadamard_exact_err"] < 1e-12


def test_identity_monarch_blocks_preserve_input():
    b = 6
    N = b * b
    rng = np.random.default_rng(5)
    X = rng.standard_normal((10, N))
    eye_blk = np.broadcast_to(np.eye(b), (b, b, b)).copy()
    Y = fused_smem_permute_monarch_fp64(X, eye_blk, eye_blk, tile_m=4)
    assert np.max(np.abs(Y - X)) < 1e-14


def test_non_divisible_batch_tiling():
    b = 4
    N = b * b
    rng = np.random.default_rng(11)
    X = rng.standard_normal((19, N))
    B_R = rng.standard_normal((b, b, b))
    B_L = rng.standard_normal((b, b, b))
    Y_ref = X @ materialize_monarch_dense(B_R, B_L)
    Y_a1 = tc_aligned_monarch_bmm_fp64(X, B_R, B_L)
    Y_a2 = fused_smem_permute_monarch_fp64(X, B_R, B_L, tile_m=7)
    assert np.max(np.abs(Y_a1 - Y_ref)) < 1e-12
    assert np.max(np.abs(Y_a2 - Y_ref)) < 1e-12


def test_tensor_core_utilization_over_80pct():
    for s in [
        MonarchShape("N4K", 1024, 4096, 64),
        MonarchShape("N16K", 1024, 16384, 128),
        MonarchShape("N64K", 1024, 65536, 256),
    ]:
        m = model_hardware_metrics(s)
        assert m["alg1"].tc_utilization > 0.80
        assert m["alg2"].tc_utilization > 0.80


def test_dyadic_butterfly_dead_end_tc_collapse():
    m = model_hardware_metrics(MonarchShape("N16K", 1024, 16384, 128))
    assert m["d2"].tc_utilization < 0.05
    assert m["d2"].time_us > 4.0 * m["alg2"].time_us


def test_fused_smem_permute_beats_unfused_hbm_permute():
    m = model_hardware_metrics(MonarchShape("N16K", 1024, 16384, 128))
    assert m["alg2"].hbm_bytes < m["d3"].hbm_bytes
    assert m["d3"].time_us > 1.5 * m["alg2"].time_us
