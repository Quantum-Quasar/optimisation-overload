"""Unit and parity tests for `superopt-ptx-sass-peephole-smt`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    Inst,
    active_warps_for_regs,
    baseline_d1_greedy_inorder_nobank,
    baseline_d2_latency_only_list,
    baseline_d3_naive_unroll_regbloat,
    build_benchmarks,
    color_registers_4bank_exact,
    count_inst_bank_conflicts,
    dual_issue_list_bank_reuse,
    smt_bounded_superopt_schedule,
    verify_schedule_validity,
)


def test_4bank_coloring_eliminates_all_intra_inst_conflicts():
    for name, insts in build_benchmarks().items():
        rmap = color_registers_4bank_exact(insts)
        for inst in insts:
            bc = count_inst_bank_conflicts(inst.srcs, rmap)
            assert bc == 0, f"{name} inst {inst.idx} had {bc} bank conflicts"


def test_smt_and_list_dual_schedules_are_legal():
    for name, insts in build_benchmarks().items():
        smt = smt_bounded_superopt_schedule(insts, benchmark=name)
        ld = dual_issue_list_bank_reuse(insts, benchmark=name)
        ok1, msg1 = verify_schedule_validity(insts, smt.issue_cycles, smt.reg_map)
        ok2, msg2 = verify_schedule_validity(insts, ld.issue_cycles, ld.reg_map)
        assert ok1, msg1
        assert ok2, msg2
        assert smt.total_cycles <= ld.total_cycles


def test_smt_strictly_beats_d1_and_d2_on_all_benchmarks():
    for name, insts in build_benchmarks().items():
        smt = smt_bounded_superopt_schedule(insts, benchmark=name)
        d1 = baseline_d1_greedy_inorder_nobank(insts, benchmark=name)
        d2 = baseline_d2_latency_only_list(insts, benchmark=name)
        assert smt.total_cycles < d1.total_cycles
        assert smt.total_cycles < d2.total_cycles
        assert d1.total_cycles / smt.total_cycles >= 1.70


def test_d3_register_bloat_hits_sm90_occupancy_cliff():
    assert active_warps_for_regs(32) == 64
    assert active_warps_for_regs(128) == 16
    for name, insts in build_benchmarks().items():
        smt = smt_bounded_superopt_schedule(insts, benchmark=name)
        d3 = baseline_d3_naive_unroll_regbloat(insts, benchmark=name)
        assert d3.active_warps_per_sm <= 24
        assert smt.active_warps_per_sm == 64
        assert smt.effective_throughput_ops_per_cycle > 2.5 * d3.effective_throughput_ops_per_cycle


def test_hazard_verifier_rejects_raw_violation():
    insts = [
        Inst(0, "FFMA", 10, (0, 1, 2)),
        Inst(1, "FFMA", 11, (10, 1, 2)),
    ]
    # Latency of FFMA is 4; issuing inst 1 at cycle 2 violates RAW
    ok, _ = verify_schedule_validity(insts, {0: 0, 1: 2}, {0: 0, 1: 1, 2: 2, 10: 3, 11: 4})
    assert not ok


def test_dual_issue_fires_on_independent_opposite_pipes():
    insts = [
        Inst(0, "FFMA", 10, (0, 1, 2)),
        Inst(1, "IADD3", 11, (3, 4, 5)),
    ]
    smt = smt_bounded_superopt_schedule(insts, benchmark="pair")
    assert smt.dual_issue_pairs == 1
    assert smt.issue_cycles[0] == smt.issue_cycles[1] == 0
    assert smt.bank_conflict_stalls == 0
