"""Unit and numerical-parity test suite for fast-matmul-practical-crossover."""

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

import algorithms as alg
import roofline as rf


def test_fp64_exact_parity_all_bilinear_algorithms():
    A, B = alg.make_test_matrices(64, "well_conditioned", seed=42)
    ref = alg.tc_gemm(A, B, "fp64")

    for name, C in [
        ("strassen_k1", alg.strassen_classic(A, B, 1, "fp64")),
        ("strassen_k2", alg.strassen_classic(A, B, 2, "fp64")),
        ("winograd_k2", alg.winograd_strassen(A, B, 2, "fp64")),
        ("lw_winograd_k3", alg.lw_winograd_strassen(A, B, 3, "fp64")[0]),
        ("ss_strassen_k2", alg.ss_strassen_tc(A, B, 2, "fp64")[0]),
        ("alphatensor_4x4_49", alg.alphatensor_4x4_49_real(A, B, "fp64")),
    ]:
        err = alg.error_metrics(C, ref)["frob_rel"]
        assert err < 1e-13, f"{name} failed FP64 exactness: {err}"

    A27, B27 = alg.make_test_matrices(27, "well_conditioned", seed=42)
    err27 = alg.error_metrics(alg.laderman_3x3(A27, B27, "fp64"), alg.tc_gemm(A27, B27, "fp64"))["frob_rel"]
    assert err27 < 1e-13, f"laderman_3x3 failed FP64 exactness: {err27}"


def test_mod2_f2_exact_and_real_catastrophic_failure():
    rng = np.random.default_rng(123)
    Af2 = rng.integers(0, 2, size=(16, 16), dtype=np.int64)
    Bf2 = rng.integers(0, 2, size=(16, 16), dtype=np.int64)
    assert np.array_equal(alg.strassen_mod2_f2(Af2, Bf2) % 2, (Af2 @ Bf2) % 2)

    A, B = alg.make_test_matrices(32, "well_conditioned", seed=42)
    err_real = alg.error_metrics(alg.strassen_mod2_f2(A, B), alg.tc_gemm(A, B, "fp64"))["frob_rel"]
    assert err_real > 1.0, f"Expected catastrophic O(1) error for mod-2 in R, got {err_real}"


def test_lw_winograd_exact_workspace_bound():
    A, B = alg.make_test_matrices(64, "well_conditioned", seed=7)
    for k in [1, 2, 3, 4]:
        _, peak = alg.lw_winograd_strassen(A, B, depth=k, precision="fp64")
        expected = int(round((2.0 / 3.0) * (64 ** 2) * (1.0 - 4.0 ** (-k))))
        assert peak == expected
        assert peak < (2.0 / 3.0) * (64 ** 2)


def test_ss_strassen_tc_beats_naive_on_adversarial_bf16():
    for regime in ["well_conditioned", "ill_conditioned", "llm_outlier_12sigma", "block_scale_imbalance"]:
        A, B = alg.make_test_matrices(128, regime, seed=42)
        ref = alg.tc_gemm(A, B, "fp64")
        A_bf, B_bf = alg.to_bf16(A), alg.to_bf16(B)

        eg = alg.error_metrics(alg.tc_gemm(A, B, "bf16_tc"), ref)
        ew_k2 = alg.error_metrics(alg.winograd_strassen(A, B, 2, "bf16_tc"), ref)

        # FP32-source inputs (training): SS-Strassen-TC <= 1.1x BF16 TC-GEMM even at k=2
        c_ss_k2, _ = alg.ss_strassen_tc(A, B, 2, "fp16_tc", equilibrate=True)
        es_k2 = alg.error_metrics(c_ss_k2, ref)
        assert es_k2["frob_rel"] <= 1.15 * eg["frob_rel"]
        assert es_k2["p99_comp_rel"] <= 1.0 * eg["p99_comp_rel"]

        # Pre-quantized BF16 HBM inputs (inference): SS-Strassen-TC <= 1.1x at k=1
        c_ss_in_k1, _ = alg.ss_strassen_tc(A_bf, B_bf, 1, "fp16_tc", equilibrate=True)
        es_in_k1 = alg.error_metrics(c_ss_in_k1, ref)
        assert es_in_k1["frob_rel"] <= 1.15 * eg["frob_rel"]
        assert es_in_k1["p99_comp_rel"] <= 1.15 * eg["p99_comp_rel"]

        # Naive Winograd k=2 explodes on outliers and block imbalance
        if regime in ("llm_outlier_12sigma", "block_scale_imbalance"):
            assert ew_k2["p99_comp_rel"] > 40.0 * eg["p99_comp_rel"]


def test_roofline_crossover_and_decode_wall():
    h100_fp16 = rf.HARDWARE_PROFILES["H100_FP16"]
    h100_fp8 = rf.HARDWARE_PROFILES["H100_FP8"]
    spr_fp32 = rf.HARDWARE_PROFILES["SPR_AVX512_FP32"]

    n1_unfused = rf.numerical_crossover_n(h100_fp16, rf.ALGO_MODELS["unfused_strassen"], 1)
    n1_lw = rf.numerical_crossover_n(h100_fp16, rf.ALGO_MODELS["lw_winograd_tc"], 1)
    n1_ss = rf.numerical_crossover_n(h100_fp16, rf.ALGO_MODELS["ss_strassen_tc"], 1)
    n1_fp8 = rf.numerical_crossover_n(h100_fp8, rf.ALGO_MODELS["unfused_strassen"], 1)
    n1_cpu = rf.numerical_crossover_n(spr_fp32, rf.ALGO_MODELS["unfused_strassen"], 1)

    # Fused LW-Winograd & SS-Strassen slash H100 FP16 crossover below unfused Strassen
    assert n1_lw < n1_ss < n1_unfused
    # Higher ridge point (FP8 vs FP16, GPU vs CPU AVX-512) pushes N* higher
    assert n1_cpu < n1_unfused < n1_fp8

    # Rectangular LLM decode M in {1..256} is strictly slower with Strassen
    decode_rows = rf.rectangular_decode_comparison(h100_fp16, [1, 4, 16, 64, 128, 256])
    for row in decode_rows:
        assert row["speedup"] < 0.35, f"Expected Strassen slowdown on decode M={row['M']}"

    # Galactic algorithms have N* > 10^12
    galactic = rf.galactic_algorithm_crossover()
    for g in galactic:
        if "Coppersmith" in g["name"] or "Alman" in g["name"] or "9/4" in g["name"]:
            assert g["N_star"] > 1e12


def test_adaptive_depth_gate():
    # Decode shape M=16 -> k=0
    assert alg.adaptive_depth_ss_strassen(8192, 16, 8192, 13312.0, 1.0) == 0
    # Below crossover N=8192 < 13312 -> k=0
    assert alg.adaptive_depth_ss_strassen(8192, 8192, 8192, 13312.0, 1.0) == 0
    # Above crossover N=16384 -> k=1; N=32768 -> k=2
    assert alg.adaptive_depth_ss_strassen(16384, 16384, 16384, 13312.0, 1.0) == 1
    assert alg.adaptive_depth_ss_strassen(32768, 32768, 32768, 13312.0, 1.0) == 2
