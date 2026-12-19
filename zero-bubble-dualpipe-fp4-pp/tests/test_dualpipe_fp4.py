"""Unit, DAG-parity, quantization, Pareto, and falsification tests for Lab 1."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from pipeline_sim import (  # noqa: E402
    BITS_PER_ELEM,
    PipelineConfig,
    TaskOp,
    compute_p2p_time,
    schedule_1f1b,
    schedule_dualpipe_baseline,
    schedule_dualpipe_fp4_pareto,
    schedule_slack_absorb_100k,
    verify_dag_schedule,
)
from quant_pareto import (  # noqa: E402
    compute_pareto_frontier,
    evaluate_100k_cluster_point,
    evaluate_activation_quantization_fidelity,
    hadamard_matrix,
)


def test_hadamard_orthonormality():
    H = hadamard_matrix(16)
    err = np.max(np.abs(H @ H.T - np.eye(16)))
    assert err < 1e-14


def test_bit_width_ratios():
    assert BITS_PER_ELEM["BF16"] == 16.0
    assert BITS_PER_ELEM["FP8"] == 8.0
    assert BITS_PER_ELEM["MXFP4"] == 4.5
    assert abs(BITS_PER_ELEM["BF16"] / BITS_PER_ELEM["MXFP4"] - 32.0 / 9.0) < 1e-12
    assert BITS_PER_ELEM["RECOMPUTE_FP4"] < BITS_PER_ELEM["RECOMPUTE_ALL"] < BITS_PER_ELEM["MXFP4"]


@pytest.mark.parametrize("P,M", [(4, 16), (8, 32), (16, 64)])
def test_all_schedules_zero_dag_violations(P: int, M: int):
    cfg = PipelineConfig(P=P, M=M, T_F=10.0, T_B=10.0, T_W=10.0, T_p2p_bf16=1.2)
    for res in (
        schedule_1f1b(cfg),
        schedule_dualpipe_baseline(cfg, precision="BF16"),
        schedule_dualpipe_baseline(cfg, precision="FP8", v_shape=True),
        schedule_dualpipe_fp4_pareto(cfg),
        schedule_slack_absorb_100k(cfg, hbm_cap_gb=25.0),
    ):
        assert res.verified_ok, f"{res.name} failed: {res.verification_errors}"
        assert len(res.ops) == 3 * P * M


def test_verifier_catches_injected_dependency_violation():
    cfg = PipelineConfig(P=4, M=8)
    res = schedule_dualpipe_fp4_pareto(cfg)
    assert res.verified_ok
    # Corrupt one B op to start before its F op finishes
    bad_ops = list(res.ops)
    for i, op in enumerate(bad_ops):
        if op.kind == "B" and op.mb == 0 and op.stage == 0:
            bad_ops[i] = TaskOp(
                kind="B", mb=0, stage=0, rank=op.rank, stream=op.stream,
                start=0.0, end=1.0, precision=op.precision,
            )
            break
    ok, errs, _, _ = verify_dag_schedule(bad_ops, cfg, res.weight_mult, res.p2p_time_ms)
    assert not ok
    assert len(errs) >= 1


def test_dead_end_d1_naive_fp4_falsified():
    q = evaluate_activation_quantization_fidelity(seed=42)
    assert q["MXFP4-16-Had"].sqnr_db - q["Naive-FP4-D1"].sqnr_db > 8.0
    assert q["Naive-FP4-D1"].rel_l2_err > 0.25
    assert q["MXFP4-16-Had"].grad_cosine_sim > 0.994
    assert q["FP8-E4M3"].grad_cosine_sim > 0.999


def test_dead_end_d2_recompute_all_dominated():
    p_slack = evaluate_100k_cluster_point("SlackAbsorb-100K-CoOpt", PP=16, M=64, hbm_cap_gb=52.0)
    p_d2 = evaluate_100k_cluster_point("Recompute-All-DualPipe-D2", PP=16, M=64, hbm_cap_gb=52.0)
    assert p_slack.verified_ok and p_d2.verified_ok
    assert p_slack.peak_total_hbm_gb < p_d2.peak_total_hbm_gb
    assert p_slack.mfu_pct > p_d2.mfu_pct + 8.0


def test_dead_end_d3_deep_pp64_unquantized_p2p_wall():
    p16_bf16 = evaluate_100k_cluster_point("DualPipe-BF16", PP=16, M=64)
    p64_bf16 = evaluate_100k_cluster_point("DualPipe-BF16", PP=64, M=128)
    p64_fp4 = evaluate_100k_cluster_point("DualPipe-FP4-Pareto", PP=64, M=128)
    assert p64_bf16.bubble_fraction > 0.18
    assert p64_bf16.mfu_pct < p16_bf16.mfu_pct - 8.0
    assert p64_fp4.mfu_pct > p64_bf16.mfu_pct + 3.5
    assert p64_fp4.peak_total_hbm_gb < p64_bf16.peak_total_hbm_gb / 2.5


def test_pareto_frontier_contains_both_novel_algorithms():
    methods = [
        "1F1B-BF16",
        "DualPipe-BF16",
        "DualPipe-FP8",
        "Recompute-All-DualPipe-D2",
        "DualPipe-FP4-Pareto",
        "SlackAbsorb-100K-CoOpt",
    ]
    pts = [evaluate_100k_cluster_point(m, PP=32, M=128, hbm_cap_gb=30.0) for m in methods]
    pf_names = {p.method for p in compute_pareto_frontier(pts)}
    assert "DualPipe-FP4-Pareto" in pf_names
    assert "SlackAbsorb-100K-CoOpt" in pf_names
    assert "1F1B-BF16" not in pf_names
    assert "DualPipe-BF16" not in pf_names


def test_p2p_compression_monotonicity():
    cfg = PipelineConfig(P=64, M=128, T_p2p_bf16=2.8)
    assert compute_p2p_time(cfg, "MXFP4") < compute_p2p_time(cfg, "FP8") < compute_p2p_time(cfg, "BF16")
