"""Unit and parity tests for `warp-group-wgmma-pipeline-sched`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    SM_REGFILE_SIZE,
    run_all_benchmarks,
    verify_wgmma_64xNx16_parity,
)


def test_wgmma_64xNx16_exact_fp64_parity() -> None:
    p = verify_wgmma_64xNx16_parity(seed=99)
    assert p["alg1_max_err"] < 1e-13
    assert p["alg2_max_err"] < 1e-13


def test_asymmetric_reg_alloc_zero_spills() -> None:
    for r in run_all_benchmarks():
        a1, a2 = r["alg1"], r["alg2"]
        assert a1.total_regs_used <= SM_REGFILE_SIZE
        assert a2.total_regs_used <= SM_REGFILE_SIZE
        assert a1.reg_spills == 0
        assert a2.reg_spills == 0


def test_uniform_reg_alloc_overflows_regfile() -> None:
    for r in run_all_benchmarks():
        d1 = r["d1"]
        a2 = r["alg2"]
        assert d1.total_regs_used == 89088
        assert d1.reg_spills > 0
        assert d1.total_cycles / a2.total_cycles >= 3.0


def test_inflight_waitgroup_eliminates_barrier_stall() -> None:
    for r in run_all_benchmarks():
        a2, d2 = r["alg2"], r["d2"]
        stall_cut = 1.0 - (a2.barrier_stall_cycles / d2.barrier_stall_cycles)
        assert stall_cut >= 0.85
        assert d2.total_cycles / a2.total_cycles >= 2.5


def test_coarse_syncthreads_severely_degrades_throughput() -> None:
    for r in run_all_benchmarks():
        a2, d3 = r["alg2"], r["d3"]
        assert d3.total_cycles / a2.total_cycles >= 3.0


def test_alg2_dominates_or_matches_alg1() -> None:
    for r in run_all_benchmarks():
        a1, a2 = r["alg1"], r["alg2"]
        assert a2.total_cycles <= a1.total_cycles
        assert a2.tensor_core_util >= a1.tensor_core_util
