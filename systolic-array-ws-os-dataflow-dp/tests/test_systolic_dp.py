"""Unit and parity tests for `systolic-array-ws-os-dataflow-dp`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    DEFAULT_WORKLOADS,
    LayerSpec,
    evaluate_dataflow_policy,
    layer_dataflow_cycles,
    run_all_benchmarks,
    verify_dp_exact_vs_bruteforce,
    verify_exact_gemm_dataflow_parity,
)


def test_exact_gemm_parity_ws_os_rs() -> None:
    p = verify_exact_gemm_dataflow_parity(m=12, k=20, n=12, seed=7)
    assert p["ws_max_err"] < 1e-13
    assert p["os_max_err"] < 1e-13
    assert p["rs_max_err"] < 1e-13


def test_exact_dp_zero_gap_vs_bruteforce() -> None:
    for name, layers in DEFAULT_WORKLOADS.items():
        gap = verify_dp_exact_vs_bruteforce(layers)
        assert gap < 1e-9, f"{name} had non-zero gap {gap}"


def test_ws_vs_os_regime_crossover() -> None:
    # Large batch prefill favors WS over OS
    prefill = LayerSpec("Prefill", m=1024, k=4096, n=4096)
    assert layer_dataflow_cycles(prefill, "WS") < layer_dataflow_cycles(prefill, "OS")
    # Small batch high-K decode favors OS over WS
    decode = LayerSpec("Decode", m=16, k=8192, n=256)
    assert layer_dataflow_cycles(decode, "OS") < layer_dataflow_cycles(decode, "WS")


def test_dp_strictly_beats_greedy_on_transition_thrash() -> None:
    name = "Alternating-Shape-Thrash-6L"
    layers = DEFAULT_WORKLOADS[name]
    a1 = evaluate_dataflow_policy(name, layers, "Exact-Viterbi-Dataflow-DP")
    d3 = evaluate_dataflow_policy(name, layers, "Greedy-PerLayer-IgnoreTransition")
    assert a1.total_cycles <= d3.total_cycles
    assert a1.transition_cycles <= d3.transition_cycles


def test_tile_coopt_dp_beats_fixed_tile_dp() -> None:
    for r in run_all_benchmarks():
        assert r["alg2"].total_cycles < r["alg1"].total_cycles


def test_dp_dominates_all_fixed_dataflows() -> None:
    for r in run_all_benchmarks():
        assert r["alg1"].total_cycles <= r["d1"].total_cycles + 1e-9
        assert r["alg1"].total_cycles <= r["d2"].total_cycles + 1e-9
        assert r["alg1"].total_cycles <= r["d3"].total_cycles + 1e-9
