"""Unit, Parity, Completeness & Guardrail Tests for `composition-conflict-solver`."""

from __future__ import annotations

from pathlib import Path
import sys
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

import solver
import benchmarks


def test_all_5_tiers_exact_match_vs_brute_force() -> None:
    """StackCSP-Pareto must match the exhaustive brute-force oracle bit-for-bit on all 5 tiers."""
    for tid, tier in solver.HARDWARE_TIERS.items():
        rep = solver.solve_stack_csp_pareto(tier)
        bf = solver.solve_brute_force(tier)
        assert len(rep.pareto_frontier) >= 1, f"Empty Pareto frontier on {tid}"
        assert [m.stack_ids for m in rep.pareto_frontier] == [
            m.stack_ids for m in bf
        ], f"Pareto mismatch on {tid}"
        assert rep.nodes_visited < rep.total_search_space, f"No pruning on {tid}"


def test_pareto_frontier_soundness_and_non_dominance() -> None:
    """Every Pareto solution must have 0 violations, respect all caps, and be mutually non-dominated."""
    for tid, tier in solver.HARDWARE_TIERS.items():
        rep = solver.solve_stack_csp_pareto(tier)
        frontier = rep.pareto_frontier
        for m in frontier:
            assert m.is_feasible, f"Infeasible Pareto solution on {tid}: {m.violations}"
            assert len(m.violations) == 0
            assert m.hbm_gb <= tier.hbm_cap_gb + 1e-9
            assert m.regs_per_thread <= tier.reg_cap
            assert m.smem_kb <= tier.smem_cap_kb + 1e-9
            assert m.power_w <= tier.power_cap_w + 1e-9
            assert m.accuracy_score >= tier.accuracy_floor - 1e-9
            assert m.slo_score >= tier.slo_floor - 1e-9
            # Sub-additive Amdahl must never exceed naive product
            assert m.amdahl_speedup <= m.naive_product_speedup + 1e-9

        # Mutual non-dominance
        for i, a in enumerate(frontier):
            assert not solver.dominates(a, a), "Dominance must be irreflexive"
            for j, b in enumerate(frontier):
                if i != j:
                    assert not solver.dominates(a, b), f"Frontier member {i} dominates {j} on {tid}"


def test_all_18_collision_guardrails_trigger() -> None:
    """Every single guardrail C1..C18 must fire on its concrete adversarial counterexample."""
    audit = benchmarks.audit_all_18_guardrails()
    expected = {f"C{i}" for i in range(1, 19)}
    assert set(audit.keys()) == expected
    for cid in sorted(expected):
        assert audit[cid]["triggered"], f"Guardrail {cid} failed to trigger: {audit[cid]}"


def test_greedy_top1_fails_every_tier() -> None:
    """Naive Greedy Top-1 per category must violate C1-C18 guardrails on all 5 hardware tiers."""
    for tid, tier in solver.HARDWARE_TIERS.items():
        g = solver.solve_greedy_top1(tier)
        assert not g.is_feasible, f"Greedy Top-1 unexpectedly feasible on {tid}"
        assert len(g.violations) >= 2, f"Expected multiple violations on {tid}"


def test_greedy_feasible_separation_counterexample() -> None:
    """StackCSP-Pareto strictly dominates even collision-aware Greedy-Feasible on tight regs."""
    sep = benchmarks.run_greedy_feasible_separation_demo()
    assert not sep["greedy_top1"]["feasible"]
    assert sep["greedy_feasible"]["feasible"]
    assert sep["csp_optimal"]["feasible"]
    assert sep["csp_strictly_dominates_greedy_feasible"] is True
    assert sep["throughput_gain_over_greedy_feasible"] > 1.5


def test_subtier_variants_feasible() -> None:
    """Sub-tier variants (8x H100, 128x B200, 1G/10G/100G WAN) must all yield feasible frontiers."""
    variants = benchmarks.run_subtier_variants()
    for key in ("tier3b_8x_h100", "tier4b_128x_b200", "tier5_wan_1g", "tier5_wan_10g", "tier5_wan_100g"):
        assert key in variants
        assert variants[key]["pareto_count"] >= 1
        assert variants[key]["top_throughput"]["is_feasible"] is True
        assert variants[key]["top_throughput"]["violations"] == []


def test_pareto_dominance_transitivity() -> None:
    """Verify transitivity of strict Pareto dominance on synthetic StackMetrics."""
    def mk(sid: str, tput: float, cost: float, energy: float) -> solver.StackMetrics:
        return solver.StackMetrics(
            stack_ids=(sid,),
            tier_id="t",
            throughput=tput,
            cost_per_1m_tok=cost,
            joules_per_tok=energy,
            amdahl_speedup=1.0,
            naive_product_speedup=1.0,
            hbm_gb=10.0,
            regs_per_thread=64,
            smem_kb=32.0,
            power_w=300.0,
            accuracy_score=1.0,
            slo_score=1.0,
            ettr=1.0,
            violations=(),
        )

    a = mk("a", 200.0, 1.0, 0.5)
    b = mk("b", 150.0, 1.2, 0.7)
    c = mk("c", 100.0, 1.5, 0.9)
    assert solver.dominates(a, b)
    assert solver.dominates(b, c)
    assert solver.dominates(a, c)
    assert not solver.dominates(c, a)
