"""Unit and numerical-parity tests for `nvlink-sharp-in-network-reduce`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    run_all_benchmarks,
    verify_fp16_prescaling_parity,
)


def test_decode_tp_nvl72_latency_speedup() -> None:
    rows = {r["scenario"]: r for r in run_all_benchmarks()}
    r = rows["NVL72_Decode_TP_256KB"]
    # 72-GPU decode AllReduce: Ring pays 142 hops vs SHARP 2 hops (>20x speedup)
    assert r["d1"].latency_us / r["alg1"].latency_us >= 20.0


def test_large_tensor_bandwidth_speedup_over_ring() -> None:
    rows = {r["scenario"]: r for r in run_all_benchmarks()}
    r = rows["NVL8_H100_Grad_64MB"]
    # Uncontended 8-GPU SHARP beats Ring by >= 1.6x
    assert r["d1"].latency_us / r["alg1"].latency_us >= 1.60


def test_pipelined_sharp_beats_store_and_forward() -> None:
    for r in run_all_benchmarks():
        if r["sc"].msg_bytes >= 16 * 1024 * 1024:
            assert r["d2"].latency_us / r["alg1"].latency_us >= 1.60


def test_hybrid_router_beats_pure_sharp_under_contention() -> None:
    rows = {r["scenario"]: r for r in run_all_benchmarks()}
    for name in ("NVL72_Train_Grad_128MB_Contended", "NVL36_Grad_64MB_Contended"):
        r = rows[name]
        assert r["alg2"].latency_us < r["alg1"].latency_us * 0.95
        assert 0.5 <= r["alg2"].sharp_split_beta < 1.0


def test_fp16_prescaling_zero_overflows_and_tight_parity() -> None:
    fp = verify_fp16_prescaling_parity(num_gpus=72, vec_len=256, seed=80)
    assert fp["alg1_overflow_count"] == 0.0
    assert fp["alg1_max_rel_err"] < 5e-3


def test_unscaled_fp16_dead_end_overflows() -> None:
    fp = verify_fp16_prescaling_parity(num_gpus=72, vec_len=256, seed=80)
    assert fp["d3_overflow_count"] == 256.0
