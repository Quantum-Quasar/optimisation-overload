#!/usr/bin/env python3
"""
autonomous-sci-discovery-selfplay/verify.py

Deterministic, self-contained verification contract for Wave 26 (Loop 2/15,
2028+ Frontier #10): Autonomous Scientific Discovery Self-Play at Exascale.

Exits 0 on PASS, non-zero on FAIL. Zero fragile wall-clock assertions.
Checks:
  1. Lean 4.36.0 machine-checked proofs (`proofs.lean`, 0 sorry, 0 custom axioms)
  2. Exact FP64 mathematical parity:
     - Bernoulli variance quadratic regret (< 1e-14)
     - Sharp Kantorovich ESS floor (exact 75.0% for [0.45, 1.35])
     - DualAudit exponential suppression Monte-Carlo parity (< 0.5% abs err)
  3. MultiOracle-BudgetPareto-Router exactness:
     - Discrete marginal-gain allocator vs brute-force integer enumeration (0.00e+00 gap)
     - Continuous KKT water-filling stationarity residual (< 1e-13)
     - Little's Law Lean CPU worker saturation & HBM/BSR hardware guardrails
  4. CoEvolve-FormalSim-SelfPlay head-to-head exascale benchmark (4,000 GPU-h):
     - Novel 1+2 beats Uniform ablation, Strong Sync baseline, and all 4 Dead Ends
     - All 4 Dead Ends falsified with quantitative failure signatures
     - Both honest `breaks_at` boundaries verified (tau=16, m=2)
  5. Canonical v1 `claim.json` schema validation
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from oracles import (
    BiomolecularOracleConfig,
    FormalOracleConfig,
    MaterialsOracleConfig,
    bernoulli_variance_regret,
    dual_audit_montecarlo_leakage,
    grpo_active_group_prob,
    kantorovich_ess,
    kantorovich_ess_floor,
)
from router import (
    allocate_continuous_kkt,
    default_exascale_oracle_curves,
    plan_exascale_cluster_allocation,
)
from simulator import run_all_pathways


def check_lean_proofs() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    assert lean_file.exists(), "proofs.lean missing"
    src = lean_file.read_text(encoding="utf-8")
    # Strip Lean block comments (/- ... -/) and line comments (-- ...)
    no_blocks = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_comments = re.sub(r"--[^\n]*", "", no_blocks)
    assert re.search(r"\bsorry\b", no_comments) is None, "Found sorry in proofs.lean"
    assert re.search(r"\baxiom\b", no_comments) is None, "Found custom axiom in proofs.lean"
    n_theorems = len(re.findall(r"^\s*theorem\s+", no_comments, flags=re.MULTILINE))
    assert n_theorems >= 8, f"Expected >= 8 theorems in proofs.lean, found {n_theorems}"

    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    assert lean_bin is not None, "lean binary not found"
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    print(f"[PASS] Lean 4.36.0 proofs verified ({n_theorems} theorems, 0 sorry, 0 custom axioms)")


def check_exact_math_primitives() -> None:
    ps = np.linspace(0.0, 1.0, 1001)
    lhs, rhs = bernoulli_variance_regret(ps)
    max_regret_err = float(np.max(np.abs(lhs - rhs)))
    assert max_regret_err < 1e-14, f"Bernoulli regret FP64 error too high: {max_regret_err}"

    p_active_16 = float(grpo_active_group_prob(0.5, 16))
    expected_16 = 1.0 - 2.0 * (0.5 ** 16)
    assert abs(p_active_16 - expected_16) < 1e-15

    ess_floor = kantorovich_ess_floor(0.45, 1.35)
    assert abs(ess_floor - 0.75) < 1e-15, f"Expected exact 0.75 ESS floor, got {ess_floor}"
    w_adv = np.array([0.45] * 750 + [1.35] * 250, dtype=np.float64)
    ess_adv = kantorovich_ess(w_adv)
    assert abs(ess_adv - 0.75) < 1e-15, f"Adversarial Kantorovich attainment failed: {ess_adv}"

    mc6 = dual_audit_montecarlo_leakage(p_catch=0.70, m_probes=6, n_trials=25000, seed=20261218)
    assert mc6["analytical_leakage"] < 0.001, f"m=6 leakage too high: {mc6}"
    assert mc6["abs_error"] < 0.005, f"m=6 MC parity error: {mc6}"
    assert mc6["empirical_leakage"] <= mc6["pow2_upper_bound"]

    print(
        f"[PASS] Exact Math Primitives: Bernoulli regret FP64 err={max_regret_err:.2e}, "
        f"Kantorovich floor={ess_floor:.4f} (exact attainment={ess_adv:.4f}), "
        f"DualAudit m=6 ana={mc6['analytical_leakage']*100:.4f}% / emp={mc6['empirical_leakage']*100:.4f}%"
    )


def check_router_and_guardrails() -> None:
    plan = plan_exascale_cluster_allocation(total_gpus=1024, gpu_model="B200", bio_residues=5120)
    assert plan["exact_pods"] == plan["bruteforce_pods"], "Discrete allocator mismatch vs brute-force"
    assert plan["optimality_gap"] == 0.0, f"Non-zero optimality gap: {plan['optimality_gap']}"
    assert plan["pareto_gain_pct"] > 10.0, f"Expected >10% Pareto yield gain, got {plan['pareto_gain_pct']:.2f}%"
    assert plan["formal_workers_per_gpu"] == 119
    assert plan["formal_gpu_utilization"] >= 0.95
    assert plan["flashtri_fits_hbm"] is True and plan["naive_tri_fits_hbm"] is False
    assert plan["mat_kernel_mode"] == "HubSplit-BSR-GraphTC"

    mat_cfg = MaterialsOracleConfig()
    assert mat_cfg.select_kernel_mode(0.011, gpu="B200") == "CSR-Fallback"

    kkt = allocate_continuous_kkt(default_exascale_oracle_curves(True, unit="gpu"), 1024.0)
    assert kkt["kkt_residual"] < 1e-13, f"KKT residual too high: {kkt['kkt_residual']}"
    assert kkt["budget_error"] < 1e-9, f"KKT budget error too high: {kkt['budget_error']}"
    assert kkt["yield_gain_pct"] > 7.0

    f_cfg = FormalOracleConfig()
    sync_util = f_cfg.sync_1tactic_gpu_utilization()
    assert sync_util < 0.15, f"Expected sync util < 15%, got {sync_util}"

    b_cfg = BiomolecularOracleConfig()
    assert abs(b_cfg.dap2d_comm_reduction(64) - 4.5) < 1e-15

    print(
        f"[PASS] MultiOracle-BudgetPareto-Router: exact_pods={plan['exact_pods']} "
        f"(gap={plan['optimality_gap']:.2e}, +{plan['pareto_gain_pct']:.2f}% vs uniform), "
        f"KKT residual={kkt['kkt_residual']:.2e} (+{kkt['yield_gain_pct']:.2f}%), "
        f"W*={plan['formal_workers_per_gpu']}/GPU, FlashTri={plan['flashtri_mem_gb']:.2f}GB vs Naive={plan['naive_tri_mem_gb']:.2f}GB"
    )


def check_exascale_selfplay_benchmarks() -> None:
    res = run_all_pathways(compute_budget_gpu_hours=4000.0, seed=20261218)

    nov12 = res["CoEvolve-FormalSim-SelfPlay + MultiOracle-BudgetPareto-Router (tau=6, m=6)"]
    nov1 = res["CoEvolve-FormalSim-SelfPlay (tau=6, m=6, Uniform Budget)"]
    sync_strong = res["Strong-Baseline-Sync-Accelerated (tau=0, Accel Oracles + DualAudit)"]
    d1 = res["DeadEnd-D1-OpenLoop-Ungrounded-LLM"]
    d2 = res["DeadEnd-D2-Sync-SingleOracle-Sequential-Unaccel"]
    d3 = res["DeadEnd-D3-Async-RawIS-StalenessCollapse (tau=6)"]
    d4 = res["DeadEnd-D4-NoDualAudit-RewardHack (m=0)"]
    b_tau = res["Boundary-ExtremeStaleness (tau=16, VTrace-KLTrust)"]
    b_m2 = res["Boundary-LowMutantProbes (m=2, DualAudit)"]

    assert nov12["final_ood_pass1"] >= 0.82, f"Novel 1+2 OOD too low: {nov12['final_ood_pass1']}"
    assert nov12["final_hard_ood_pass1"] >= 0.58, f"Novel 1+2 Hard OOD too low: {nov12['final_hard_ood_pass1']}"
    assert nov12["min_ess"] >= 0.75, f"Kantorovich ESS floor violated: {nov12['min_ess']}"
    assert nov12["mean_hack_rate"] < 0.005, f"Hack rate too high: {nov12['mean_hack_rate']}"
    assert nov12["cluster_utilization"] >= 0.95
    assert math.isfinite(nov12["gpu_hours_to_75_ood"])

    assert nov12["final_ood_pass1"] > nov1["final_ood_pass1"] + 0.03
    assert nov12["final_hard_ood_pass1"] > nov1["final_hard_ood_pass1"] + 0.06
    assert nov12["gpu_hours_to_75_ood"] < nov1["gpu_hours_to_75_ood"]

    assert nov12["final_ood_pass1"] > sync_strong["final_ood_pass1"] + 0.50
    assert nov12["discoveries_per_1k_gpu_h"] > 10.0 * sync_strong["discoveries_per_1k_gpu_h"]

    assert d1["final_ood_pass1"] < 0.05 and d1["mean_hack_rate"] > 0.90
    assert d2["cluster_utilization"] < 0.15 and d2["final_ood_pass1"] < 0.15
    assert d3["min_ess"] < 0.05 and d3["final_ood_pass1"] < 0.05 and d3["collapsed"] is True
    assert d4["mean_hack_rate"] >= 0.55 and d4["final_ood_pass1"] < 0.05

    assert b_tau["min_ess"] >= 0.75 and b_tau["final_ood_pass1"] < 0.35 and not b_tau["collapsed"]
    assert b_m2["mean_hack_rate"] > 0.10 and b_m2["final_ood_pass1"] < nov12["final_ood_pass1"] - 0.25

    print(
        f"[PASS] Exascale Self-Play (4,000 GPU-h): Novel 1+2 OOD={nov12['final_ood_pass1']*100:.1f}% "
        f"(Hard={nov12['final_hard_ood_pass1']*100:.1f}%, minESS={nov12['min_ess']*100:.1f}%, "
        f"hack={nov12['mean_hack_rate']*100:.2f}%, GH->75%={nov12['gpu_hours_to_75_ood']:.1f}h) "
        f"vs Uniform={nov1['final_ood_pass1']*100:.1f}% / SyncAccel={sync_strong['final_ood_pass1']*100:.1f}% / "
        f"D1={d1['final_ood_pass1']*100:.1f}% / D2={d2['final_ood_pass1']*100:.1f}% / "
        f"D3={d3['final_ood_pass1']*100:.1f}% / D4={d4['final_ood_pass1']*100:.1f}%"
    )


def check_claim_json() -> None:
    claim_path = LAB_DIR / "claim.json"
    if not claim_path.exists():
        raise AssertionError("claim.json missing")
    data = json.loads(claim_path.read_text(encoding="utf-8"))
    assert data.get("schema_version") == "1.0"
    assert data.get("lab") == "autonomous-sci-discovery-selfplay"
    assert isinstance(data.get("claims"), list) and len(data["claims"]) >= 6
    valid_verdicts = {"PROMISING", "MIXED", "NOT_PROMISING"}
    for c in data["claims"]:
        assert set(c.keys()) >= {"id", "pathway", "verdict", "metric", "regime"}
        assert c["verdict"] in valid_verdicts
    print(f"[PASS] claim.json v1.0 schema validated ({len(data['claims'])} claims)")


def main() -> int:
    check_lean_proofs()
    check_exact_math_primitives()
    check_router_and_guardrails()
    check_exascale_selfplay_benchmarks()
    check_claim_json()
    print("ALL VERIFICATION CHECKS PASSED (autonomous-sci-discovery-selfplay)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
