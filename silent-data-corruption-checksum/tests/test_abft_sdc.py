"""Unit and invariant tests for silent-data-corruption-checksum."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from cluster_sim import (  # noqa: E402
    evaluate_attention_sdc,
    evaluate_gemm_sdc,
    run_benchmark_suite,
    simulate_cluster_goodput,
)
from guards import (  # noqa: E402
    gemm_abft_flop_overhead,
    guard_dmr,
    guard_naive_unweighted_abft,
    guard_randweight_abft,
    guard_static_tight_threshold_abft,
    verify_exact_fp64_abft_identity,
)
from precision_ops import gemm_quantized, inject_sdc  # noqa: E402


def test_exact_fp64_abft_identity() -> None:
    err = verify_exact_fp64_abft_identity(64, 64, 64, seed=42)
    assert err < 1e-11


def test_flop_overhead_sub_half_percent() -> None:
    ov = gemm_abft_flop_overhead(4096, 4096, 4096, num_vectors=3)
    assert ov < 0.005  # < 0.5%


@pytest.mark.parametrize("precision", ["fp8_e4m3", "bf16"])
def test_randweight_abft_zero_fpr_and_high_tpr(precision: str) -> None:
    res = evaluate_gemm_sdc(precision=precision, M=128, N=128, K=128, clean_trials=40, fault_trials=50, seed=42)
    for mode in ("single_bitflip_exp", "paired_cancellation", "nan_inf_fault", "subtle_tile_burst"):
        m = res[mode]["randweight_abft"]
        assert m.false_positive_rate == 0.0
        assert m.detection_rate >= 0.96


def test_graveyard_naive_unweighted_cancellation_blind_spot() -> None:
    rng = np.random.default_rng(42)
    A = rng.standard_normal((128, 128), dtype=np.float32) * 0.5
    B = rng.standard_normal((128, 128), dtype=np.float32) * 0.5
    Aq, Bq, C = gemm_quantized(A, B, "bf16")
    C_bad = inject_sdc(C, "paired_cancellation", rng)

    assert not guard_naive_unweighted_abft(Aq, Bq, C_bad, "bf16").detected
    assert guard_randweight_abft(Aq, Bq, C_bad, "bf16", rng, num_vectors=3).detected
    assert guard_dmr(Aq, Bq, C_bad, "bf16").detected


def test_graveyard_static_tight_threshold_fp8_false_positives() -> None:
    rng = np.random.default_rng(42)
    fps = 0
    for _ in range(20):
        A = rng.standard_normal((128, 128), dtype=np.float32) * 0.5
        B = rng.standard_normal((128, 128), dtype=np.float32) * 0.5
        Aq, Bq, C = gemm_quantized(A, B, "fp8_e4m3")
        if guard_static_tight_threshold_abft(Aq, Bq, C, rng, tau_static=1e-2).detected:
            fps += 1
    assert fps / 20.0 > 0.50


def test_attention_sdc_and_cluster_goodput() -> None:
    attn = evaluate_attention_sdc(precision="bf16", seq_len=128, d_head=64, trials=30, seed=42)
    assert attn["clean_fpr"] == 0.0
    assert attn["bitflip_tpr"] == 1.0
    assert attn["cancellation_tpr"] == 1.0
    assert attn["naive_cancellation_tpr"] == 0.0

    c100k = simulate_cluster_goodput(num_gpus=100_000, run_days=30.0)
    assert c100k["randweight_abft"].effective_goodput_pct > 99.0
    assert c100k["dmr"].effective_goodput_pct <= 50.1
    assert c100k["unprotected"].effective_goodput_pct < 1.0


def test_benchmark_suite_deterministic() -> None:
    r1 = run_benchmark_suite(seed=42)
    r2 = run_benchmark_suite(seed=42)
    assert r1 == r2
