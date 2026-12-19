"""Unit and cost-model tests for mlir-tosa-linalg-fusion-costmodel."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    HardwareSpec,
    MlirOp,
    fused_group_regs,
    pareto_dp_fusion_partition,
    roofline_regpressure_cost_us,
    run_benchmark_suite,
    warp_occupancy,
)


def test_occupancy_collapses_above_255_regs() -> None:
    hw = HardwareSpec()
    assert warp_occupancy(32, hw) == 1.0
    assert warp_occupancy(64, hw) >= 0.5
    assert warp_occupancy(256, hw) == 0.125


def test_cost_model_detects_register_spill() -> None:
    hw = HardwareSpec()
    ops = [MlirOp(f"op{i}", 4e9, 32e6, 32e6, regs_required=80) for i in range(5)]
    _, _, live_regs, has_spill = roofline_regpressure_cost_us(ops, hw)
    assert live_regs > 255
    assert has_spill is True


def test_dp_partitioner_never_regresses_below_unfused() -> None:
    hw = HardwareSpec()
    ops = [MlirOp(f"heavy{i}", 5e9, 32e6, 32e6, regs_required=140) for i in range(4)]
    unfused = sum(roofline_regpressure_cost_us([op], hw)[0] for op in ops)
    groups = pareto_dp_fusion_partition(ops, hw)
    dp_lat = sum(roofline_regpressure_cost_us(g, hw)[0] for g in groups)
    assert dp_lat <= unfused + 1e-9


def test_dp_partitioner_fuses_lightweight_chain_completely() -> None:
    hw = HardwareSpec()
    ops = [MlirOp(f"light{i}", 0.04e9, 32e6, 32e6, regs_required=20) for i in range(4)]
    groups = pareto_dp_fusion_partition(ops, hw)
    assert len(groups) == 1
    assert fused_group_regs(groups[0]) <= 255


def test_benchmark_suite_falsifies_greedy_and_traffic_only() -> None:
    suite = run_benchmark_suite()
    for _, res in suite.items():
        assert res["Pareto-Bounded-DP-Fusion-Partitioner"].spill_groups == 0
        assert res["Pareto-Bounded-DP-Fusion-Partitioner"].speedup_vs_unfused >= 1.60
        assert res["Greedy-Maximal-Fusion"].regression_vs_unfused is True
        assert res["Traffic-Only-Fusion-Heuristic"].regression_vs_unfused is True
