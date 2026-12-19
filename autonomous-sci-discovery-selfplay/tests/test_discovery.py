"""
autonomous-sci-discovery-selfplay/tests/test_discovery.py

Unit, mathematical parity, router optimality, hardware guardrail,
and falsification tests for Wave 26 Frontier #10.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from oracles import (
    BiomolecularOracleConfig,
    FormalOracleConfig,
    MaterialsOracleConfig,
    bernoulli_variance_regret,
    dual_audit_analytical_leakage,
    dual_audit_montecarlo_leakage,
    grpo_active_group_prob,
    kantorovich_ess,
    kantorovich_ess_floor,
)
from router import (
    OracleYieldCurve,
    allocate_continuous_kkt,
    allocate_discrete_bruteforce,
    allocate_discrete_exact,
    default_exascale_oracle_curves,
    plan_exascale_cluster_allocation,
)
from simulator import PathwaySpec, run_all_pathways, simulate_pathway


def test_bernoulli_variance_regret_fp64_exact():
    ps = np.linspace(0.0, 1.0, 2001)
    lhs, rhs = bernoulli_variance_regret(ps)
    assert float(np.max(np.abs(lhs - rhs))) < 1e-14
    assert float(grpo_active_group_prob(0.5, 16)) == pytest.approx(1.0 - 2.0 * (0.5 ** 16), abs=1e-15)


def test_kantorovich_ess_floor_exact_and_random_batches():
    floor = kantorovich_ess_floor(0.45, 1.35)
    assert floor == pytest.approx(0.75, abs=1e-15)
    # Sharp two-point attainment
    w_sharp = np.array([0.45] * 300 + [1.35] * 100, dtype=np.float64)
    assert kantorovich_ess(w_sharp) == pytest.approx(0.75, abs=1e-15)
    # 100 adversarial random batches clipped to [0.45, 1.35]
    rng = np.random.default_rng(42)
    for _ in range(100):
        raw = np.exp(rng.normal(0.0, 3.0, size=512))
        clipped = np.clip(raw, 0.45, 1.35)
        assert kantorovich_ess(clipped) >= 0.75 - 1e-12


def test_dual_audit_exponential_suppression():
    assert dual_audit_analytical_leakage(0.70, 0) == pytest.approx(1.0)
    assert dual_audit_analytical_leakage(0.70, 6) == pytest.approx(0.30 ** 6, abs=1e-15)
    mc = dual_audit_montecarlo_leakage(p_catch=0.70, m_probes=6, n_trials=25000, seed=20261218)
    assert mc["abs_error"] < 0.005
    assert mc["empirical_leakage"] <= mc["pow2_upper_bound"]


def test_oracle_hardware_roofline_and_guardrails():
    f_cfg = FormalOracleConfig()
    assert f_cfg.min_cpu_workers_for_saturation() == 119
    assert f_cfg.sync_1tactic_gpu_utilization() < 0.15
    assert f_cfg.async_gpu_utilization(119) >= 0.95

    b_cfg = BiomolecularOracleConfig(n_residues=5120)
    assert b_cfg.fits_in_hbm(use_flashtri=True, gpu="B200") is True
    assert b_cfg.fits_in_hbm(use_flashtri=False, gpu="B200") is False
    assert b_cfg.dap2d_comm_reduction(64) == pytest.approx(4.5, abs=1e-15)

    m_cfg = MaterialsOracleConfig()
    assert m_cfg.select_kernel_mode(0.6037, gpu="B200") == "HubSplit-BSR-GraphTC"
    assert m_cfg.select_kernel_mode(0.011, gpu="B200") == "CSR-Fallback"


def test_discrete_router_zero_optimality_gap_vs_bruteforce():
    curves = [
        OracleYieldCurve("Formal", 1.80, 0.04, 2.5),
        OracleYieldCurve("Bio", 1.40, 0.02, 3.0),
        OracleYieldCurve("Mat", 0.55, 0.09, 2.0),
    ]
    for budget in (10, 18, 24, 32):
        exact_alloc, exact_val = allocate_discrete_exact(curves, budget)
        bf_alloc, bf_val = allocate_discrete_bruteforce(curves, budget)
        assert sum(exact_alloc) == budget
        assert exact_alloc == bf_alloc
        assert abs(exact_val - bf_val) == pytest.approx(0.0, abs=1e-15)


def test_continuous_kkt_and_cluster_plan():
    plan = plan_exascale_cluster_allocation(total_gpus=1024, gpu_model="B200")
    assert plan["optimality_gap"] == 0.0
    assert plan["exact_pods"] == [15, 12, 5]
    assert sum(plan["gpu_allocation"].values()) == 1024
    assert plan["pareto_gain_pct"] > 10.0

    kkt = allocate_continuous_kkt(default_exascale_oracle_curves(True, unit="gpu"), 1024.0)
    assert kkt["kkt_residual"] < 1e-13
    assert kkt["budget_error"] < 1e-9
    assert kkt["yield_gain_pct"] > 7.0


def test_simulator_determinism():
    spec = PathwaySpec(name="Determinism-Check")
    r1 = simulate_pathway(spec, compute_budget_gpu_hours=2000.0, seed=12345)
    r2 = simulate_pathway(spec, compute_budget_gpu_hours=2000.0, seed=12345)
    assert r1 == r2


def test_novel_composed_beats_baselines_and_falsifies_dead_ends():
    res = run_all_pathways(compute_budget_gpu_hours=4000.0, seed=20261218)
    nov12 = res["CoEvolve-FormalSim-SelfPlay + MultiOracle-BudgetPareto-Router (tau=6, m=6)"]
    nov1 = res["CoEvolve-FormalSim-SelfPlay (tau=6, m=6, Uniform Budget)"]
    sync_strong = res["Strong-Baseline-Sync-Accelerated (tau=0, Accel Oracles + DualAudit)"]
    d1 = res["DeadEnd-D1-OpenLoop-Ungrounded-LLM"]
    d2 = res["DeadEnd-D2-Sync-SingleOracle-Sequential-Unaccel"]
    d3 = res["DeadEnd-D3-Async-RawIS-StalenessCollapse (tau=6)"]
    d4 = res["DeadEnd-D4-NoDualAudit-RewardHack (m=0)"]

    assert nov12["final_ood_pass1"] > nov1["final_ood_pass1"] + 0.03
    assert nov12["final_hard_ood_pass1"] > nov1["final_hard_ood_pass1"] + 0.06
    assert nov12["final_ood_pass1"] > sync_strong["final_ood_pass1"] + 0.50
    assert nov12["min_ess"] >= 0.75
    assert math.isfinite(nov12["gpu_hours_to_75_ood"])

    # Dead ends falsified
    assert d1["final_ood_pass1"] < 0.05 and d1["mean_hack_rate"] > 0.90
    assert d2["cluster_utilization"] < 0.15
    assert d3["min_ess"] < 0.05 and d3["collapsed"] is True
    assert d4["mean_hack_rate"] >= 0.55 and d4["final_ood_pass1"] < 0.05


def test_claim_json_schema_v1():
    claim_path = LAB_DIR / "claim.json"
    data = json.loads(claim_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["lab"] == "autonomous-sci-discovery-selfplay"
    assert len(data["claims"]) >= 6
