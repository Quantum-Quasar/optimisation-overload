"""Unit and parity tests for `differential-transformer-fused-attn`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    DiffAttnConfig,
    dead_end_shared_denom_approx_fp64,
    evaluate_config,
    fused_singlepass_diffflash_fp64,
    fused_splitk_diffdecode_sharedv_fp64,
    measure_common_mode_noise_cancellation,
    reference_twocall_diff_attn_fp64,
    verify_numerical_parity,
)


def test_exact_fp64_parity_both_fused_kernels() -> None:
    res = verify_numerical_parity(seed=108)
    assert res["a1_max_err"] < 1e-12
    assert res["a2_max_err"] < 1e-12
    assert res["v_reads_single_pass"] is True


def test_non_divisible_tile_and_splitk() -> None:
    rng = np.random.default_rng(23)
    M, N, d, dv = 5, 53, 16, 32
    q1, q2 = rng.standard_normal((M, d)), rng.standard_normal((M, d))
    k1, k2 = rng.standard_normal((N, d)), rng.standard_normal((N, d))
    v = rng.standard_normal((N, dv))
    ref = reference_twocall_diff_attn_fp64(q1, q2, k1, k2, v, lam=0.65)
    o1, _ = fused_singlepass_diffflash_fp64(q1, q2, k1, k2, v, lam=0.65, tile_n=13)
    o2, v_reads = fused_splitk_diffdecode_sharedv_fp64(q1, q2, k1, k2, v, lam=0.65, split_k=6)
    assert v_reads == N
    assert np.max(np.abs(o1 - ref)) < 1e-12
    assert np.max(np.abs(o2 - ref)) < 1e-12


def test_dead_end_d2_shared_denominator_falsified() -> None:
    res = verify_numerical_parity(seed=42)
    assert res["d2_max_err"] > 0.05


def test_dead_end_d3_common_mode_noise_cancellation() -> None:
    noise = measure_common_mode_noise_cancellation(seed=42)
    assert noise["noise_reduction_ratio"] >= 5.0
    assert noise["diff_distractor_mass"] < noise["std_distractor_mass"]


def test_dead_end_d1_twocall_hbm_and_latency_falsified() -> None:
    cfg = DiffAttnConfig("Diff70B-32K", batch_size=8, num_heads=32, seq_len=32768, head_dim_qk=64, head_dim_v=128)
    m = evaluate_config(cfg)
    assert m["alg2"].v_hbm_reads == 1 and m["d1"].v_hbm_reads == 2
    assert m["alg2"].intermediate_o_hbm_bytes == 0 and m["d1"].intermediate_o_hbm_bytes > 0
    assert m["d1"].latency_us / m["alg2"].latency_us >= 1.75


def test_exact_zero_cancellation_identical_streams() -> None:
    rng = np.random.default_rng(5)
    q = rng.standard_normal((4, 16))
    k = rng.standard_normal((32, 16))
    v = rng.standard_normal((32, 32))
    out, _ = fused_singlepass_diffflash_fp64(q, q, k, k, v, lam=1.0, tile_n=8)
    assert float(np.max(np.abs(out))) < 1e-12
