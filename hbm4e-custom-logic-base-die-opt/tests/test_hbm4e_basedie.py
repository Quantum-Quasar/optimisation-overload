"""Unit and parity tests for `hbm4e-custom-logic-base-die-opt`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    DEFAULT_WORKLOADS,
    HBM4EBaseDieSpec,
    evaluate_policy,
    run_all_benchmarks,
    verify_exact_reduction_parity,
    xor_swizzle_bg,
)


def test_hbm4e_geometry_1024_banks() -> None:
    spec = HBM4EBaseDieSpec()
    assert spec.total_pcs == 64
    assert spec.total_banks == 1024
    assert spec.tsv_bw_gb_s == 2.0 * spec.io_bw_gb_s


def test_xor_swizzle_conflict_free() -> None:
    for row in range(16):
        bgs = [xor_swizzle_bg(row, c, 4) for c in range(16)]
        for i in range(len(bgs) - 1):
            assert bgs[i] != bgs[i + 1]
        for g in range(0, 16, 4):
            assert set(bgs[g : g + 4]) == {0, 1, 2, 3}


def test_exact_fp64_reduction_parity() -> None:
    res = verify_exact_reduction_parity(num_vectors=32, vector_elems=128, seed=99)
    assert res["alg1_max_err"] < 1e-12
    assert res["alg2_max_err"] < 1e-12


def test_alg2_beats_alg1_and_dead_ends() -> None:
    wl = DEFAULT_WORKLOADS[1]
    a1 = evaluate_policy(wl, "BaseDie-TreeReduce-Coalesce")
    a2 = evaluate_policy(wl, "TSV-Pipelined-FusedRed-ThermalGuard")
    d1 = evaluate_policy(wl, "Host-Pull-NoBaseDieReduce")
    d2 = evaluate_policy(wl, "Uncoalesced-Random-BankCmd")
    d3 = evaluate_policy(wl, "Unthrottled-Overclock-BaseDie")
    assert a2.total_cycles < a1.total_cycles
    assert a2.total_cycles * 4.0 <= d1.total_cycles
    assert a2.total_cycles * 6.0 <= d2.total_cycles
    assert a2.total_cycles * 2.5 <= d3.total_cycles


def test_io_traffic_and_energy_reduction() -> None:
    wl = DEFAULT_WORKLOADS[3]  # R = 32
    a2 = evaluate_policy(wl, "TSV-Pipelined-FusedRed-ThermalGuard")
    d1 = evaluate_policy(wl, "Host-Pull-NoBaseDieReduce")
    assert a2.io_reduction_factor == 32.0
    assert d1.energy_uj / a2.energy_uj > 4.5


def test_thermal_guard_prevents_refresh_cliff() -> None:
    for r in run_all_benchmarks():
        assert r["alg2"].junction_temp_c <= 85.0
        assert r["alg2"].refresh_stall_frac < 0.01
        assert r["d3"].junction_temp_c > 95.0
        assert r["d3"].refresh_stall_frac > 0.20
