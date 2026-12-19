"""Unit and parity tests for `rlhf-actor-ref-weight-sharing`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import default_specs, evaluate_spec, run_all_benchmarks, verify_exact_lora_kl_parity


def test_exact_fp64_logit_and_kl_parity():
    p = verify_exact_lora_kl_parity(seed=101, batch=16, d_in=32, d_out=24, rank=4)
    assert p["max_logit_err_alg1"] < 1e-13
    assert p["max_logit_err_alg2"] < 1e-13
    assert p["max_kl_err_alg1"] < 1e-13
    assert p["max_kl_err_alg2"] < 1e-13


def test_vram_halving_avoids_oom():
    for r in run_all_benchmarks():
        assert not r["alg1"].oom_triggered
        assert not r["alg2"].oom_triggered
        assert r["d1"].oom_triggered
        assert r["alg1"].vram_savings_pct > 48.0


def test_merged_dualpass_halves_forward_flops():
    for r in run_all_benchmarks():
        assert r["alg2"].flops_savings_pct > 48.0
        assert r["alg2"].dual_fwd_tflops < r["alg1"].dual_fwd_tflops


def test_pcie_offload_bandwidth_wall():
    for r in run_all_benchmarks():
        assert r["d2"].step_ref_latency_ms > 15.0 * r["alg2"].step_ref_latency_ms


def test_drop_kl_incurs_policy_drift():
    for r in run_all_benchmarks():
        assert not r["d3"].exact_kl_parity
        assert r["d3"].kl_drift_score > 3.0


def test_deterministic_spec_evaluation():
    s = default_specs()[2]
    assert evaluate_spec(s) == evaluate_spec(s)
