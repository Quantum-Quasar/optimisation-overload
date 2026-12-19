"""Pytest suite for Idempotency-Gated Speculative Agent Tool Execution (`SpecTool-IdempGate`)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from sim import (
    LATENCY_VALUE_CENTS_PER_MS,
    ToolStepSpec,
    build_workflows,
    compute_breakeven_p_star,
    run_benchmark_suite,
    simulate_policy,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def test_idempotency_gate_guarantees_zero_side_effect_violations() -> None:
    """SpecTool-IdempGate incurs 0 side-effect violations and 0 rollback cost across all workflows."""
    suite = run_benchmark_suite(num_traces=500, seed=42)
    for wf_name, pols in suite.items():
        gate = pols["spectool_idempgate"]
        assert gate.total_side_effect_violations == 0, wf_name
        assert gate.side_effect_violation_rate_pct == 0.0, wf_name
        assert gate.mean_rollback_cents == 0.0, wf_name


def test_breakeven_confidence_threshold_exactness() -> None:
    """At p == p*, expected latency value saved exactly equals expected wasted API cost."""
    step = ToolStepSpec("test_read", True, 400.0, 300.0, 1.20, 0.0, 0.0, 0.5)
    p_star = compute_breakeven_p_star(step, LATENCY_VALUE_CENTS_PER_MS)
    v_lat = LATENCY_VALUE_CENTS_PER_MS * min(step.t_llm_ms, step.t_tool_ms)
    assert abs(p_star * v_lat - (1.0 - p_star) * step.api_cost_cents) < 1e-12
    # Above p* -> strictly positive expected net gain; below p* -> strictly negative
    assert (p_star + 0.05) * v_lat > (1.0 - (p_star + 0.05)) * step.api_cost_cents
    assert (p_star - 0.05) * v_lat < (1.0 - (p_star - 0.05)) * step.api_cost_cents


def test_spectool_lowest_net_economic_cost_across_all_workflows() -> None:
    """SpecTool-IdempGate achieves strictly lowest net economic cost across all 3 DAGs."""
    suite = run_benchmark_suite(num_traces=500, seed=42)
    for wf_name, pols in suite.items():
        gate_cost = pols["spectool_idempgate"].mean_net_economic_cost_cents
        for other_key in ("sequential", "always_spec_readonly", "unguarded_spec", "over_conservative_095"):
            assert gate_cost < pols[other_key].mean_net_economic_cost_cents, (wf_name, other_key)


def test_critical_path_latency_speedup_and_bounds() -> None:
    """SpecTool-IdempGate achieves >1.20x speedup and respects the theoretical overlap ceiling."""
    workflows = build_workflows()
    suite = run_benchmark_suite(num_traces=500, seed=42)
    for wf_name, steps in workflows.items():
        seq_lat = sum(s.t_llm_ms + s.t_tool_ms for s in steps)
        max_possible_ro_savings = sum(min(s.t_llm_ms, s.t_tool_ms) for s in steps if s.is_read_only)
        gate = suite[wf_name]["spectool_idempgate"]
        assert gate.speedup_vs_seq > 1.20
        assert gate.mean_latency_ms <= seq_lat
        assert gate.mean_latency_ms >= seq_lat - max_possible_ro_savings - 1e-6


def test_unguarded_speculation_side_effect_hazard() -> None:
    """Unguarded speculation causes severe write violation rates (>35%) and rollback cost blowup."""
    suite = run_benchmark_suite(num_traces=500, seed=42)
    ent_ung = suite["Enterprise-Ops (10-step)"]["unguarded_spec"]
    ci_ung = suite["Code-CI-Agent (12-step)"]["unguarded_spec"]
    assert ent_ung.side_effect_violation_rate_pct > 70.0
    assert ent_ung.mean_rollback_cents > 90.0
    assert ci_ung.side_effect_violation_rate_pct > 60.0
    assert ci_ung.mean_rollback_cents > 120.0


def test_always_spec_readonly_wasted_api_bloat() -> None:
    """Ignoring p* bloats wasted API cost by >15x across workflows (>100x on Code-CI-Agent)."""
    suite = run_benchmark_suite(num_traces=500, seed=42)
    for wf_name, pols in suite.items():
        gate_w = pols["spectool_idempgate"].mean_wasted_api_cents
        always_w = pols["always_spec_readonly"].mean_wasted_api_cents
        assert always_w > 15.0 * gate_w, wf_name
    ci_gate = suite["Code-CI-Agent (12-step)"]["spectool_idempgate"].mean_wasted_api_cents
    ci_always = suite["Code-CI-Agent (12-step)"]["always_spec_readonly"].mean_wasted_api_cents
    assert ci_always > 100.0 * ci_gate


def test_determinism_across_repeated_runs() -> None:
    """Simulation is bit-exact deterministic for a fixed seed."""
    wf = build_workflows()["Enterprise-Ops (10-step)"]
    r1 = simulate_policy("Enterprise-Ops (10-step)", wf, "spectool_idempgate", num_traces=200, seed=42)
    r2 = simulate_policy("Enterprise-Ops (10-step)", wf, "spectool_idempgate", num_traces=200, seed=42)
    assert r1.mean_latency_ms == r2.mean_latency_ms
    assert r1.mean_wasted_api_cents == r2.mean_wasted_api_cents
    assert r1.mean_net_economic_cost_cents == r2.mean_net_economic_cost_cents


def test_lean4_proofs_pure_and_passing() -> None:
    """Lean 4 proofs compile cleanly with pure Init, >=8 theorems, 0 sorry, 0 custom axioms."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in text.splitlines())
    assert not re.search(r"\bimport\s+Mathlib\b", code_only)
    assert not re.search(r"\bsorry\b", code_only)
    assert not re.search(r"\baxiom\b", code_only)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
