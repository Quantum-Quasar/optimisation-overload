"""Unit and formal-bound tests for `formal-lean4-roofline-bounds`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    default_hardware,
    min_batch_for_compute_bound,
    run_all_benchmarks,
)


def test_decode_gemv_memory_bound_and_d1_fails() -> None:
    certs = {c.kernel: c for c in run_all_benchmarks()}
    dec = certs["Decode_GEMV_Batch1_70B"]
    assert dec.bottleneck == "MEMORY"
    assert dec.d1_underestimate_ratio >= 200.0


def test_prefill_gemm_compute_bound_hides_comm() -> None:
    certs = {c.kernel: c for c in run_all_benchmarks()}
    pf = certs["Prefill_GEMM_4K_Tokens"]
    assert pf.bottleneck == "COMPUTE"
    assert pf.t_comm_us < pf.t_comp_us


def test_tp8_comm_bound_classification() -> None:
    certs = {c.kernel: c for c in run_all_benchmarks()}
    tp = certs["TP8_CommBound_SmallBatch"]
    assert tp.bottleneck == "COMM"


def test_balanced_3roof_exact_3x_overlap_ceiling() -> None:
    certs = {c.kernel: c for c in run_all_benchmarks()}
    bal = certs["Balanced_3Roof_Overlapped"]
    assert abs(bal.overlap_speedup - 3.0) < 1e-12
    assert abs(bal.d2_overestimate_ratio - 3.0) < 1e-12


def test_float32_dead_end_misclassifies_near_ridge() -> None:
    certs = {c.kernel: c for c in run_all_benchmarks()}
    adv = certs["Adversarial_NearRidge_Boundary"]
    assert adv.bottleneck == "MEMORY"
    assert not adv.exact_ridge_match_f32


def test_exact_min_batch_ridge_crossover() -> None:
    hw = default_hardware()
    assert min_batch_for_compute_bound(hw, flops_per_token=2, weight_bytes=2) == 299
