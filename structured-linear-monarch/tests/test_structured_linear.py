"""Deterministic unit, algebraic parity, precision, and roofline tests for structured-linear-monarch."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from operators import (
    ButterflyLinear,
    DenseLinear,
    KaleidoscopeLinear,
    KroneckerLinear,
    MonarchLinear,
    balanced_monarch_factors,
    build_winograd_2d,
    direct_conv2d_tile,
    project_to_kronecker,
    project_to_low_rank,
    project_to_monarch,
    winograd_conv2d_tile,
)
from roofline import (
    B200_SXM,
    H100_SXM,
    analytical_large_batch_crossover_N,
    find_continuous_crossover_N,
    model_butterfly,
    model_dense_gemm,
    model_kronecker,
    model_monarch,
)


@pytest.mark.parametrize("N,b", [(256, 16), (256, 64), (512, 64), (512, 128)])
def test_monarch_forward_and_exact_block_svd_recovery(N: int, b: int) -> None:
    rng = np.random.default_rng(42 + N + b)
    op = MonarchLinear.random(N, block_size=b, rng=rng)
    x = rng.standard_normal((8, N))
    M_dense = op.to_dense()

    # Exact forward parity vs Dense GEMM
    y_fast = op.forward(x)
    y_ref = DenseLinear(M_dense).forward(x)
    assert float(np.max(np.abs(y_fast - y_ref))) < 1e-12

    # Exact Block-SVD recovery of a true Monarch matrix
    op_rec, rel_svd = project_to_monarch(M_dense, block_size=b)
    rel_err = float(np.linalg.norm(M_dense - op_rec.to_dense(), "fro") / np.linalg.norm(M_dense, "fro"))
    assert rel_svd < 1e-12
    assert rel_err < 1e-12

    # Exact FLOP formula check: 2 * B * N * (p + q)
    p, q = balanced_monarch_factors(N, b)
    assert op.flops(8) == 2 * 8 * N * (p + q)


def test_butterfly_kaleidoscope_and_hadamard_parity() -> None:
    rng = np.random.default_rng(99)
    N = 256
    x = rng.standard_normal((6, N))

    bf = ButterflyLinear.random(N, rng=rng)
    assert float(np.max(np.abs(bf.forward(x) - x @ bf.to_dense().T))) < 1e-12
    assert bf.flops(6) == 4 * 6 * N * int(math.log2(N))

    ks = KaleidoscopeLinear.random(N, rng=rng)
    assert float(np.max(np.abs(ks.forward(x) - x @ ks.to_dense().T))) < 1e-12

    wht = ButterflyLinear.hadamard(N)
    H = wht.to_dense()
    assert float(np.max(np.abs(H.T @ H - np.eye(N)))) < 1e-12


def test_kronecker_parity_and_van_loan_recovery() -> None:
    rng = np.random.default_rng(101)
    op = KroneckerLinear.random(256, block_size=16, rng=rng)
    x = rng.standard_normal((6, 256))
    M = op.to_dense()

    assert float(np.max(np.abs(op.forward(x) - x @ M.T))) < 1e-12
    rec, rel_svd = project_to_kronecker(M, block_size=16)
    rel_err = float(np.linalg.norm(M - rec.to_dense(), "fro") / np.linalg.norm(M, "fro"))
    assert rel_svd < 1e-12
    assert rel_err < 1e-12


def test_post_hoc_projection_and_high_rank_expressivity_failures() -> None:
    rng = np.random.default_rng(123)
    N, b, rank = 256, 16, 16

    G = rng.standard_normal((N, N)) / math.sqrt(N)
    I = np.eye(N, dtype=np.float64)
    Q, _ = np.linalg.qr(rng.standard_normal((N, N)))

    # Arbitrary dense Gaussian weight matrix cannot be accurately factorized post-hoc
    _, err_mon_g = project_to_monarch(G, block_size=b)
    _, err_kron_g = project_to_kronecker(G, block_size=b)
    assert err_mon_g > 0.85
    assert err_kron_g > 0.98

    # Identity is exact in Monarch and Kronecker, but catastrophic in Low-Rank
    _, err_mon_i = project_to_monarch(I, block_size=b)
    _, err_kron_i = project_to_kronecker(I, block_size=b)
    _, err_lr_i = project_to_low_rank(I, rank=rank)
    assert err_mon_i < 1e-12
    assert err_kron_i < 1e-12
    assert abs(err_lr_i - math.sqrt(1.0 - rank / N)) < 1e-12
    assert err_lr_i > 0.96

    # High-rank random orthogonal matrix fails Kronecker and Low-Rank catastrophically
    _, err_kron_q = project_to_kronecker(Q, block_size=b)
    _, err_lr_q = project_to_low_rank(Q, rank=rank)
    assert err_kron_q > 0.98
    assert err_lr_q > 0.96


def test_winograd_fp64_parity_and_vandermonde_precision_breakdown() -> None:
    rng = np.random.default_rng(7)
    C_in, C_out = 32, 32

    errs_bf16 = {}
    conds = {}
    for m in [2, 4, 6]:
        cfg = build_winograd_2d(m=m, r=3, point_set="optimal")
        d = rng.standard_normal((C_in, cfg.n, cfg.n))
        g = rng.standard_normal((C_out, C_in, 3, 3)) / math.sqrt(C_in * 9)
        y_ref = direct_conv2d_tile(d, g, m=m)
        ref_norm = float(np.linalg.norm(y_ref))

        # Exact algebraic parity in FP64 (< 1e-12)
        y_fp64 = winograd_conv2d_tile(d, g, cfg, precision="fp64")
        assert float(np.max(np.abs(y_fp64 - y_ref))) < 1e-12

        y_bf16 = winograd_conv2d_tile(d, g, cfg, precision="bf16")
        errs_bf16[m] = float(np.linalg.norm(y_bf16 - y_ref) / ref_norm)
        conds[m] = cfg.cond_total_2d

    # Exponential condition-number growth and monotonic BF16 degradation
    assert conds[2] < 100.0
    assert conds[4] > 1e8
    assert conds[6] > 1e11
    assert errs_bf16[2] < 0.01 < errs_bf16[4] < errs_bf16[6]
    assert errs_bf16[6] > 0.04  # >4% relative L2 error per layer in BF16 even with optimal points

    # Canonical integer points for F(6x6, 3x3) suffer catastrophic FP16/BF16 breakdown
    cfg6_int = build_winograd_2d(m=6, r=3, point_set="integer")
    d6 = rng.standard_normal((C_in, 8, 8))
    g6 = rng.standard_normal((C_out, C_in, 3, 3)) / math.sqrt(C_in * 9)
    y_ref6 = direct_conv2d_tile(d6, g6, m=6)
    ref_norm6 = float(np.linalg.norm(y_ref6))
    y6_fp16 = winograd_conv2d_tile(d6, g6, cfg6_int, precision="fp16")
    y6_bf16 = winograd_conv2d_tile(d6, g6, cfg6_int, precision="bf16")
    assert cfg6_int.cond_total_2d > 1e17
    assert float(np.linalg.norm(y6_fp16 - y_ref6) / ref_norm6) > 0.35
    assert float(np.linalg.norm(y6_bf16 - y_ref6) / ref_norm6) > 2.0


def test_h100_b200_roofline_crossovers_and_dead_ends() -> None:
    # 1. Analytical asymptotic crossover: SRAM fusion halves N* vs unfused
    n_fus_h100 = analytical_large_batch_crossover_N(H100_SXM, "sram_fused")
    n_unf_h100 = analytical_large_batch_crossover_N(H100_SXM, "unfused")
    assert abs(n_unf_h100 - 2.0 * n_fus_h100) < 1e-9
    assert 490.0 < n_fus_h100 < 515.0

    # 2. Unfused Monarch loses to Dense GEMM at small N <= 2048 for B=1 on both H100 and B200
    for gpu in [H100_SXM, B200_SXM]:
        for N in [512, 1024, 2048]:
            d = model_dense_gemm(gpu, N, B=1)
            m_unf = model_monarch(gpu, N, B=1, fusion="unfused")
            assert m_unf.total_us > d.total_us

    # 3. Unfused Butterfly loses to Dense GEMM up to N=8192 at B=1024 despite >300x FLOP reduction
    for gpu in [H100_SXM, B200_SXM]:
        d_8k = model_dense_gemm(gpu, 8192, B=1024)
        bf_8k = model_butterfly(gpu, 8192, B=1024, fusion="unfused")
        assert d_8k.flops / bf_8k.flops > 300.0
        assert bf_8k.total_us > d_8k.total_us

    # 4. SRAM-fused Monarch achieves >4x wall-clock speedup on H100 at N=4096, B=1024 and >20x at N=16384
    d_4k = model_dense_gemm(H100_SXM, 4096, B=1024)
    m_4k = model_monarch(H100_SXM, 4096, B=1024, fusion="sram_fused")
    assert d_4k.total_us / m_4k.total_us > 4.5

    d_16k = model_dense_gemm(H100_SXM, 16384, B=1024)
    m_16k = model_monarch(H100_SXM, 16384, B=1024, fusion="sram_fused")
    assert d_16k.total_us / m_16k.total_us > 22.0

    # 5. Hardware-scaling regime inversion: B200 pushes unfused Monarch crossover N* higher than H100
    c_h100 = find_continuous_crossover_N(H100_SXM, B=1, fusion="unfused")
    c_b200 = find_continuous_crossover_N(B200_SXM, B=1, fusion="unfused")
    assert c_h100 is not None and c_b200 is not None
    assert c_b200 > c_h100

    # 6. Kronecker has strictly fewer parameters / HBM weight bytes than Monarch at same N
    kr_4k = model_kronecker(H100_SXM, 4096, B=1, fusion="sram_fused")
    m_4k_b1 = model_monarch(H100_SXM, 4096, B=1, fusion="sram_fused")
    assert kr_4k.hbm_bytes < m_4k_b1.hbm_bytes
