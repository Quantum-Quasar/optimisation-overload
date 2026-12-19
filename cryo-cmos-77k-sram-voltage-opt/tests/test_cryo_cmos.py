"""Unit and physics-parity tests for cryo-cmos-77k-sram-voltage-opt."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    CryoTechParams,
    algo1_dual_rail_cryo_ntv,
    algo2_cop_pareto_frontier,
    baseline_300k_cmos,
    carnot_cop,
    evaluate_point,
    falsified_f1_single_rail_std_vt,
    falsified_f2_deep_subthreshold_overscale,
    falsified_f3_naive_carnot_budgeting,
    practical_cop,
    wall_plug_multiplier,
)


def test_carnot_and_practical_cop_77k() -> None:
    c_ideal = carnot_cop(77.0, 300.0)
    assert math.isclose(c_ideal, 77.0 / 223.0, rel_tol=1e-12)
    c_real = practical_cop(77.0)
    assert math.isclose(c_real, 0.28 * c_ideal, rel_tol=1e-12)
    mult = wall_plug_multiplier(77.0)
    assert 11.0 < mult < 12.0


def test_algo1_beats_300k_and_respects_sram_vmin() -> None:
    base = baseline_300k_cmos()
    a1 = algo1_dual_rail_cryo_ntv()
    assert a1.sram_valid
    assert a1.vdd_sram >= 0.40 - 1e-9
    assert a1.vdd_tensor < 0.55
    assert a1.energy_wall_fj_per_mac < 0.80 * base.energy_wall_fj_per_mac


def test_algo2_pareto_frontier_monotonic_and_breakeven_valid() -> None:
    frontier, cop_star = algo2_cop_pareto_frontier()
    assert len(frontier) >= 8
    for a, b in zip(frontier, frontier[1:]):
        assert a.energy_wall_fj_per_mac < b.energy_wall_fj_per_mac
        assert a.tops < b.tops
    assert 0.0 < cop_star < practical_cop(77.0)


def test_f1_single_rail_std_vt_fails_wall_plug_breakeven() -> None:
    base = baseline_300k_cmos()
    f1 = falsified_f1_single_rail_std_vt()
    assert f1.energy_die_fj_per_mac < base.energy_die_fj_per_mac
    assert f1.energy_wall_fj_per_mac > base.energy_wall_fj_per_mac


def test_f2_deep_subthreshold_parasitic_wall() -> None:
    base = baseline_300k_cmos()
    f2 = falsified_f2_deep_subthreshold_overscale()
    assert f2.tops < 2.0
    assert f2.energy_wall_fj_per_mac > 10.0 * base.energy_wall_fj_per_mac


def test_f3_carnot_underestimation() -> None:
    f3 = falsified_f3_naive_carnot_budgeting()
    assert f3["underestimation_factor"] > 2.5
    assert f3["actual_wall_w"] > f3["ideal_wall_w"]


def test_sram_vmin_violation_flagged() -> None:
    pt = evaluate_point(
        name="InvalidSRAM",
        temp_k=77.0,
        vdd_tensor=0.36,
        vdd_sram=0.35,
        retuned_vth=True,
        sram_assist=True,
    )
    assert not pt.sram_valid
