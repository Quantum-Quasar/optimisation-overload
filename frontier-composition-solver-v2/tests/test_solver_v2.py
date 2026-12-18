"""Unit, Exactness Parity & Guardrail Tests for `frontier-composition-solver-v2`."""

from __future__ import annotations

from pathlib import Path
import json
import sys

import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from solver_v2 import (
    BATCH_RATIO_BOUNDS,
    DVFS_BOUNDS,
    FIXED_CONTINUOUS_PARAMS,
    HARDWARE_TIERS_V2,
    TAU_BOUNDS,
    TECHNIQUES_V2,
    ContinuousParams,
    check_guardrails_v2,
    continuous_multipliers,
    dominates_v2,
    evaluate_stack_v2,
    solve_brute_force_minlp_v2,
    solve_stack_csp_minlp_v2,
    verify_all_28_guardrails,
)


def test_six_hardware_tiers_present() -> None:
    expected = {
        "tier1_edge_robotics",
        "tier2_single_b200",
        "tier3_rack_8xb200_pim",
        "tier4_nvl72_liquid_120kw",
        "tier5_cluster_16k_ocs",
        "tier6_geowan_byzantine",
    }
    assert set(HARDWARE_TIERS_V2.keys()) == expected


def test_all_28_guardrails_individually_trigger() -> None:
    checks = verify_all_28_guardrails()
    assert len(checks) == 28
    for i in range(1, 29):
        gid = f"C{i}"
        assert checks[gid] is True, f"Guardrail {gid} failed to trigger on adversarial counterexample"


@pytest.mark.parametrize("tier_id", list(HARDWARE_TIERS_V2.keys()))
def test_exact_minlp_pareto_parity_vs_brute_force(tier_id: str) -> None:
    tier = HARDWARE_TIERS_V2[tier_id]
    report = solve_stack_csp_minlp_v2(tier)
    oracle = solve_brute_force_minlp_v2(tier)

    assert len(report.pareto_frontier) == len(oracle)
    assert len(report.pareto_frontier) > 0

    for a, b in zip(report.pareto_frontier, oracle):
        assert a.stack_ids == b.stack_ids
        assert abs(a.throughput - b.throughput) < 1e-4
        assert abs(a.cost_per_1m_tok - b.cost_per_1m_tok) < 1e-5
        assert abs(a.joules_per_tok - b.joules_per_tok) < 1e-5
        assert a.is_feasible
        assert len(a.violations) == 0


@pytest.mark.parametrize("tier_id", list(HARDWARE_TIERS_V2.keys()))
def test_greedy_top1_fails_and_minlp_strictly_dominates_discrete_fixed(tier_id: str) -> None:
    tier = HARDWARE_TIERS_V2[tier_id]
    report = solve_stack_csp_minlp_v2(tier)

    # Unconstrained Greedy Top-1 must fail every tier
    assert not report.greedy_top1.is_feasible
    assert len(report.greedy_top1.violations) > 0

    # MINLP must strictly Pareto-dominate every discrete-only fixed-parameter Pareto point
    assert report.minlp_strictly_dominates_discrete is True
    for d in report.discrete_only_frontier:
        assert any(dominates_v2(m, d) for m in report.pareto_frontier)


def test_continuous_bounds_and_dvfs_cubic_monotonicity() -> None:
    tier = HARDWARE_TIERS_V2["tier4_nvl72_liquid_120kw"]
    sel = [TECHNIQUES_V2["thermo_mpc_phasestagger"]]
    t_lo, p_lo, _ = continuous_multipliers(ContinuousParams(DVFS_BOUNDS[0], 4.2, 0.70), sel, tier)
    t_hi, p_hi, _ = continuous_multipliers(ContinuousParams(DVFS_BOUNDS[1], 4.2, 0.70), sel, tier)
    assert p_lo < p_hi
    assert t_lo < t_hi
    # Cubic dynamic power drop exceeds linear throughput drop -> strictly lower J/tok at lower f
    assert (p_lo / t_lo) < (p_hi / t_hi)


def test_tmem_c19_and_nvl72_c25_specific_guardrails() -> None:
    t2 = HARDWARE_TIERS_V2["tier2_single_b200"]
    v_c19 = {v.guardrail_id for v in check_guardrails_v2([TECHNIQUES_V2["tmem_overflow_768"]], t2)}
    assert "C19" in v_c19

    t4 = HARDWARE_TIERS_V2["tier4_nvl72_liquid_120kw"]
    v_c25 = {v.guardrail_id for v in check_guardrails_v2([TECHNIQUES_V2["reactive_prochot_120kw"]], t4)}
    assert "C25" in v_c25
    m_c25 = evaluate_stack_v2(
        [TECHNIQUES_V2["reactive_prochot_120kw"]],
        t4,
        ContinuousParams(*FIXED_CONTINUOUS_PARAMS),
    )
    assert m_c25.power_w > t4.power_cap_w


def test_pareto_frontier_is_mutually_nondominated_and_within_continuous_box() -> None:
    for tier in HARDWARE_TIERS_V2.values():
        report = solve_stack_csp_minlp_v2(tier)
        front = report.pareto_frontier
        for i, a in enumerate(front):
            assert DVFS_BOUNDS[0] <= a.continuous_params.dvfs_freq <= DVFS_BOUNDS[1]
            assert TAU_BOUNDS[0] <= a.continuous_params.staleness_tau <= TAU_BOUNDS[1]
            assert BATCH_RATIO_BOUNDS[0] <= a.continuous_params.batch_ratio <= BATCH_RATIO_BOUNDS[1]
            for j, b in enumerate(front):
                if i != j:
                    assert not dominates_v2(a, b)


def test_claim_json_and_lean_proof_hygiene() -> None:
    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "frontier-composition-solver-v2"
    assert len(claim["claims"]) >= 4

    lean_src = (LAB_DIR / "proofs.lean").read_text(encoding="utf-8")
    assert "import Mathlib" not in lean_src
    body = lean_src.split("namespace", 1)[1]
    assert "sorry" not in body
    assert "\naxiom " not in lean_src
    assert body.count("\ntheorem ") >= 8
