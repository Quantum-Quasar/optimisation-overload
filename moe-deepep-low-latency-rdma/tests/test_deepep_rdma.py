"""Unit & parity tests for `moe-deepep-low-latency-rdma`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import run_all_benchmarks, verify_fp8_dispatch_and_combine_parity


def test_combine_order_invariance_and_fp8_accuracy():
    p = verify_fp8_dispatch_and_combine_parity(seed=42)
    assert p["combine_order_max_err"] < 1e-13
    assert p["fp8_dispatch_rel_err"] < 0.02


def test_alg2_beats_nccl_bulksync():
    for r in run_all_benchmarks():
        assert r["d1"].layer_latency_us / r["alg2"].layer_latency_us >= 1.35


def test_alg2_beats_sm_stealing_with_zero_sms_stolen():
    for r in run_all_benchmarks():
        assert r["alg2"].comm_sms_stolen == 0
        assert r["d2"].comm_sms_stolen >= 24
        assert r["d2"].layer_latency_us / r["alg2"].layer_latency_us >= 1.35


def test_alg2_beats_serial_bf16_rdma():
    for r in run_all_benchmarks():
        assert r["d3"].layer_latency_us / r["alg2"].layer_latency_us >= 1.24


def test_fp8_dispatch_wire_reduction():
    for r in run_all_benchmarks():
        assert r["alg1"].dispatch_wire_mb < 0.55 * r["d3"].dispatch_wire_mb


def test_alg2_beats_alg1_via_hook_overlap():
    for r in run_all_benchmarks():
        assert r["alg2"].layer_latency_us < r["alg1"].layer_latency_us
        assert r["alg2"].overlap_efficiency > 0.30
