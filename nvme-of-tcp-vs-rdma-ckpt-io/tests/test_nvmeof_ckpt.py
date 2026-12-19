"""Unit and parity tests for `nvme-of-tcp-vs-rdma-ckpt-io`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    DEFAULT_WORKLOADS,
    NVMeoFFabricSpec,
    compute_optimal_qd,
    evaluate_policy,
    run_all_benchmarks,
    verify_exact_checkpoint_parity,
)


def test_littles_law_optimal_qd() -> None:
    qd = compute_optimal_qd(50.0, 18.0, 128)
    assert qd == 7


def test_bit_exact_checkpoint_parity() -> None:
    res = verify_exact_checkpoint_parity(num_bytes=262144, stripe_bytes=131072, seed=11)
    assert res["alg1_exact"] is True
    assert res["alg2_exact"] is True
    assert res["byte_mismatches_a1"] == 0
    assert res["byte_mismatches_a2"] == 0


def test_alg2_beats_alg1_and_dead_ends() -> None:
    wl = DEFAULT_WORKLOADS[1]
    a1 = evaluate_policy(wl, "RoCEv2-StripeAligned-QD-Paced")
    a2 = evaluate_policy(wl, "FDP-Adaptive-ECN-RoCEv2-DoubleRing")
    d1 = evaluate_policy(wl, "NVMeoF-TCP-Unaligned-4KB")
    d2 = evaluate_policy(wl, "RoCEv2-Unbounded-QD-PFCStorm")
    d3 = evaluate_policy(wl, "NVMeoF-TCP-ZeroCopy-SmallBurst")
    assert a2.ckpt_time_s < a1.ckpt_time_s
    assert a2.ckpt_time_s * 5.5 <= d1.ckpt_time_s
    assert a2.ckpt_time_s * 2.1 <= d2.ckpt_time_s
    assert a2.ckpt_time_s * 2.8 <= d3.ckpt_time_s


def test_fdp_eliminates_write_amplification() -> None:
    for r in run_all_benchmarks():
        assert r["alg2"].waf == 1.00
        assert r["alg1"].waf > 1.25
        assert r["d1"].waf >= 3.80


def test_ecn_pacing_eliminates_pfc_storm() -> None:
    spec = NVMeoFFabricSpec()
    for r in run_all_benchmarks():
        assert r["alg2"].pfc_pause_frac == 0.0
        assert r["alg2"].queue_depth <= spec.pfc_queue_threshold_qd
        assert r["d2"].pfc_pause_frac >= 0.55


def test_rdma_cpu_overhead_vs_tcp() -> None:
    wl = DEFAULT_WORKLOADS[2]
    a2 = evaluate_policy(wl, "FDP-Adaptive-ECN-RoCEv2-DoubleRing")
    d1 = evaluate_policy(wl, "NVMeoF-TCP-Unaligned-4KB")
    d3 = evaluate_policy(wl, "NVMeoF-TCP-ZeroCopy-SmallBurst")
    assert a2.host_cpu_util_pct < 5.0
    assert d1.host_cpu_util_pct > 90.0
    assert d3.host_cpu_util_pct > 65.0
