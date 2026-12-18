"""Unit and numerical-parity tests for `verified-mlir-kernel-rewrites/`."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from ir_engine import (  # noqa: E402
    CertMLIRRewriteEngine,
    DType,
    EpilogueReduction,
    HighamTreeCert,
    KernelKind,
    KernelScheduleIR,
    OnlineSoftmaxConfig,
    SMEM_CAPACITY_BYTES,
    SplitKConfig,
    SwizzleConfig,
    TMAPipelineConfig,
    TileConfig,
    higham_gamma,
    round_to_dtype,
    swizzle_coords,
    unswizzle_pid,
)
from simulators import (  # noqa: E402
    falsify_d1_bf16_splitk,
    falsify_d2_unmasked_oob,
    falsify_d3_tma_barrier_race,
    falsify_d4_naive_reassociation,
    run_corpus_benchmark,
    simulate_online_softmax,
    simulate_tiled_gemm,
    simulate_tma_pipeline,
)


def test_swizzle_bijection_nondivisible_grids():
    for gm, gn, g in [(1, 1, 1), (5, 7, 3), (9, 8, 4), (13, 11, 8)]:
        coords = [swizzle_coords(gm, gn, g, pid, True) for pid in range(gm * gn)]
        assert len(set(coords)) == gm * gn
        for pid, (pm, pn) in enumerate(coords):
            assert 0 <= pm < gm
            assert 0 <= pn < gn
            assert unswizzle_pid(gm, gn, g, pm, pn) == pid


def test_higham_gamma_monotonicity_and_bf16_breakdown():
    ok1, g1 = higham_gamma(64, DType.FP32)
    ok2, g2 = higham_gamma(256, DType.FP32)
    assert ok1 and ok2 and g1 < g2

    ok_bf_ok, _ = higham_gamma(255, DType.BF16)
    ok_bf_bad, g_inf = higham_gamma(256, DType.BF16)
    assert ok_bf_ok is True
    assert ok_bf_bad is False and math.isinf(g_inf)


def test_splitk_tightens_higham_bound_over_sequential():
    base = KernelScheduleIR(
        "seq",
        KernelKind.GEMM,
        DType.FP16,
        DType.FP16,
        TileConfig(128, 128, 1024, 64, 64, 32),
        split_k=SplitKConfig(1, DType.FP32, DType.FP32, EpilogueReduction.NONE),
    )
    split = KernelScheduleIR(
        "split8_tree",
        KernelKind.GEMM,
        DType.FP16,
        DType.FP16,
        TileConfig(128, 128, 1024, 64, 64, 32),
        split_k=SplitKConfig(8, DType.FP32, DType.FP32, EpilogueReduction.PAIRWISE_TREE),
    )
    c_base = HighamTreeCert.certify(base)
    c_split = HighamTreeCert.certify(split)
    assert c_base.valid and c_split.valid
    assert c_split.d_effective < c_base.d_effective
    assert c_split.gamma_total < c_base.gamma_total


def test_corpus_100pct_precision_and_recall():
    rep = run_corpus_benchmark()
    assert rep["total"] == 24
    assert rep["tp_certified"] == 12
    assert rep["tn_rejected"] == 12
    assert rep["fp_missed_bug"] == 0
    assert rep["fn_false_reject"] == 0


def test_smem_228kb_boundary_exact():
    # Exact 228 KB = 233,472 B fits; +1 B overflows
    stage = 64 * 64 * 2 * 2  # 16,384 B
    # 3 stages * 16,384 = 49,152 B; epilogue = 233,472 - 49,152 = 184,320 B
    exact_epilogue = SMEM_CAPACITY_BYTES - 3 * stage
    ok_sched = KernelScheduleIR(
        "exact_228kb",
        KernelKind.GEMM,
        DType.FP16,
        DType.FP16,
        TileConfig(128, 128, 128, 64, 64, 64),
        tma=TMAPipelineConfig(True, 3, True, True, epilogue_smem_bytes=exact_epilogue),
    )
    over_sched = KernelScheduleIR(
        "over_228kb",
        KernelKind.GEMM,
        DType.FP16,
        DType.FP16,
        TileConfig(128, 128, 128, 64, 64, 64),
        tma=TMAPipelineConfig(True, 3, True, True, epilogue_smem_bytes=exact_epilogue + 1),
    )
    assert CertMLIRRewriteEngine.verify(ok_sched).is_certified
    over_cert = CertMLIRRewriteEngine.verify(over_sched)
    assert not over_cert.is_certified
    assert any(v.code == "SMEM_CAPACITY_OVERFLOW" for v in over_cert.violations)


def test_dead_end_d1_bf16_splitk():
    res = falsify_d1_bf16_splitk()
    assert res["bf16_cert_status"] == "REJECTED"
    assert res["fp32_cert_status"] == "CERTIFIED"
    assert res["bf16_unit_rel_err"] == pytest.approx(0.50, abs=1e-6)
    assert res["fp32_unit_rel_err"] == 0.0
    assert res["bf16_cancel_rel_err"] == 1.0
    assert res["fp32_cancel_rel_err"] == 0.0


def test_dead_end_d2_unmasked_oob():
    res = falsify_d2_unmasked_oob()
    assert res["unmasked_cert_status"] == "REJECTED"
    assert res["masked_cert_status"] == "CERTIFIED"
    assert res["unmasked_oob_reads"] > 0
    assert res["unmasked_oob_writes"] > 0
    assert res["unmasked_canary_corrupted"] is True
    assert res["masked_oob_reads"] == 0
    assert res["masked_oob_writes"] == 0
    assert res["masked_canary_corrupted"] is False


def test_dead_end_d3_tma_barrier_races():
    res = falsify_d3_tma_barrier_race()
    assert res["no_raw_cert_status"] == "REJECTED"
    assert res["no_war_cert_status"] == "REJECTED"
    assert res["safe_cert_status"] == "CERTIFIED"
    assert res["no_raw_hazards"] >= 1
    assert res["no_war_hazards"] >= 1
    assert res["safe_raw_hazards"] == 0
    assert res["safe_war_hazards"] == 0
    assert res["safe_max_abs_err"] < 1e-12


def test_dead_end_d4_naive_reassociation_and_softmax():
    res = falsify_d4_naive_reassociation()
    assert res["naive_softmax_cert_status"] == "REJECTED"
    assert res["certified_softmax_cert_status"] == "CERTIFIED"
    assert res["naive_assoc_cert_status"] == "REJECTED"
    assert res["naive_softmax_has_nan_inf"] is True
    assert res["certified_softmax_has_nan_inf"] is False
    assert res["certified_softmax_max_exp_arg"] <= 0.0
    assert res["certified_softmax_max_rel_err"] <= res["certified_softmax_bound"]


def test_certificate_hash_deterministic():
    sched = KernelScheduleIR(
        "det_hash",
        KernelKind.GEMM,
        DType.FP16,
        DType.FP16,
        TileConfig(256, 256, 256, 64, 64, 32),
    )
    c1 = CertMLIRRewriteEngine.verify(sched)
    c2 = CertMLIRRewriteEngine.verify(sched)
    assert c1.certificate_hash == c2.certificate_hash
    assert len(c1.certificate_hash) == 16


def test_bf16_rtne_rounding_stagnation():
    # BF16 at 256.0 has ULP = 2.0, so 256.0 + 1.0 rounds back to 256.0 (ties to even)
    val = round_to_dtype(np.array([256.0 + 1.0]), DType.BF16)[0]
    assert val == 256.0
