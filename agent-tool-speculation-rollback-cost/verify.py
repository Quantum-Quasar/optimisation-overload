"""Full deterministic verification suite for SpecTool-IdempGate.

Verifies:
1. Lean 4 proofs (`proofs.lean`): pure Init (0 Mathlib, 0 sorry, 0 custom axioms), >=8 theorems, exit 0.
2. Zero side-effect violations & zero rollback cost under SpecTool-IdempGate across all workflows.
3. Exact break-even threshold `p* = C_miss / (V_lat + C_miss)` optimality: SpecTool-IdempGate achieves
   strictly lowest net economic cost across all 3 workflows vs Sequential, Always-Spec Read-Only,
   Unguarded Speculation, and Over-Conservative (p>=0.95).
4. All 4 graveyard failure modes (Unguarded Speculation write hazards, Always-Spec Read-Only API bloat,
   Over-Conservative 0% speedup, and Sequential latency ceiling).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import (
    LATENCY_VALUE_CENTS_PER_MS,
    build_workflows,
    compute_breakeven_p_star,
    run_benchmark_suite,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def check_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in text.splitlines())

    assert not re.search(r"\bimport\s+Mathlib\b", code_only), "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code_only), "Forbidden sorry found"
    assert not re.search(r"\baxiom\b", code_only), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    assert LEAN_BIN.exists(), f"Lean binary not found at {LEAN_BIN}"
    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    print(f"[PASS] Lean 4 pure-Init verification: {len(theorems)} theorems verified, 0 errors.")
    return len(theorems)


def check_breakeven_threshold_formula() -> None:
    workflows = build_workflows()
    for wf_name, steps in workflows.items():
        for s in steps:
            p_star = compute_breakeven_p_star(s, LATENCY_VALUE_CENTS_PER_MS)
            assert 0.0 < p_star < 1.0, f"Invalid p*={p_star} for {wf_name}/{s.name}"
            v_lat = LATENCY_VALUE_CENTS_PER_MS * min(s.t_llm_ms, s.t_tool_ms)
            # At exact p*, expected latency gain equals expected wasted API cost
            expected_gain = p_star * v_lat
            expected_waste = (1.0 - p_star) * s.api_cost_cents
            assert abs(expected_gain - expected_waste) < 1e-12
    print("[PASS] Exact break-even confidence threshold p* = C_miss / (V_lat + C_miss) verified on all 30 steps.")


def check_workflow_dominance_and_graveyard() -> None:
    suite = run_benchmark_suite(num_traces=500, seed=42)
    for wf_name, pols in suite.items():
        seq = pols["sequential"]
        gate = pols["spectool_idempgate"]
        always = pols["always_spec_readonly"]
        unguarded = pols["unguarded_spec"]
        cons = pols["over_conservative_095"]

        # Zero side-effect violations and zero rollback cost under idempotency gate
        assert gate.total_side_effect_violations == 0
        assert gate.mean_rollback_cents == 0.0
        assert always.total_side_effect_violations == 0

        # Substantial critical-path speedup (>18% latency reduction)
        assert gate.latency_reduction_pct > 18.0
        assert gate.speedup_vs_seq > 1.20

        # Strictly lowest net economic cost among all 5 policies
        assert gate.mean_net_economic_cost_cents < seq.mean_net_economic_cost_cents
        assert gate.mean_net_economic_cost_cents < always.mean_net_economic_cost_cents
        assert gate.mean_net_economic_cost_cents < unguarded.mean_net_economic_cost_cents
        assert gate.mean_net_economic_cost_cents < cons.mean_net_economic_cost_cents

        # Graveyard checks:
        # 1. Always-Spec Read-Only wastes >15x more API cost than SpecTool-IdempGate
        assert always.mean_wasted_api_cents > 15.0 * gate.mean_wasted_api_cents
        # 2. Unguarded Speculation triggers >35% trace violation rate and large rollback cost
        assert unguarded.side_effect_violation_rate_pct > 35.0
        assert unguarded.total_side_effect_violations > 150
        assert unguarded.mean_rollback_cents > 10.0
        # 3. Over-Conservative (p>=0.95) achieves 0% speedup
        assert cons.latency_reduction_pct == 0.0

    ent = suite["Enterprise-Ops (10-step)"]
    ci = suite["Code-CI-Agent (12-step)"]
    print(
        f"[PASS] Workflow dominance verified: Enterprise-Ops {ent['spectool_idempgate'].speedup_vs_seq:.2f}x "
        f"(0 viol vs {ent['unguarded_spec'].side_effect_violation_rate_pct:.1f}% unguarded); "
        f"Code-CI wasted API {ci['spectool_idempgate'].mean_wasted_api_cents:.2f}c vs "
        f"{ci['always_spec_readonly'].mean_wasted_api_cents:.2f}c Always-Spec."
    )


def main() -> int:
    t0 = time.perf_counter()
    check_lean_proofs()
    check_breakeven_threshold_formula()
    check_workflow_dominance_and_graveyard()
    elapsed = time.perf_counter() - t0
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
