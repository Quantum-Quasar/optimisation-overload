"""Unit, mathematical-parity, and collision-falsification tests for e2e-agentic-rag-stack-sim."""

import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from allocator import (
    StageCostCurve,
    default_stage_curves,
    solve_equal_split,
    solve_closed_form_beta1,
    solve_riskbudget_kkt,
    ca_cp_schedule_tool_dag,
)
from params import WORKLOADS
from simulator import build_stack_configs, simulate_workload


def test_kkt_matches_closed_form_and_cauchy_schwarz_gap():
    for is_mm in (False, True):
        curves = default_stage_curves(is_multimodal=is_mm)
        active = [c for c in curves if c.a > 0.0]
        eps_total = 0.05
        eq = solve_equal_split(curves, eps_total)
        cf = solve_closed_form_beta1(curves, eps_total)
        kkt = solve_riskbudget_kkt(curves, eps_total)

        assert abs(kkt.total_cost - cf.total_cost) < 1e-10
        assert kkt.kkt_max_residual < 1e-11
        assert abs(kkt.total_eps - eps_total) < 1e-10

        # Exact Cauchy-Schwarz gap: (1/eps) * sum_{i<j} (sqrt(a_i) - sqrt(a_j))^2
        s = [math.sqrt(c.a) for c in active]
        expected_gap = sum(
            (s[i] - s[j]) ** 2 for i in range(len(s)) for j in range(i + 1, len(s))
        ) / eps_total
        actual_gap = eq.total_cost - cf.total_cost
        assert abs(actual_gap - expected_gap) < 1e-10
        assert actual_gap > 0.0


def test_kkt_heterogeneous_exponents_and_box_bounds():
    curves = [
        StageCostCurve("ret", 0.05, 0.0004, beta=0.7, eps_min=0.0005, eps_max=0.05),
        StageCostCurve("vlm", 0.14, 0.0018, beta=1.1, eps_min=0.0005, eps_max=0.05),
        StageCostCurve("cache", 0.04, 0.0030, beta=1.0, eps_min=0.0010, eps_max=0.05),
        StageCostCurve("casc", 0.95, 0.0500, beta=1.4, eps_min=0.0050, eps_max=0.10),
    ]
    eq = solve_equal_split(curves, 0.05)
    kkt = solve_riskbudget_kkt(curves, 0.05)
    assert kkt.kkt_max_residual < 1e-10
    assert kkt.total_cost < eq.total_cost
    assert abs(kkt.total_eps - 0.05) < 1e-10
    # Expensive cascade must receive strictly more error budget than cheap retrieval
    assert kkt.allocations["casc"] > kkt.allocations["ret"]


def test_cp_heft_dominates_fifo_and_sequential():
    durations = [200.0, 200.0, 200.0, 200.0, 600.0]
    t_seq, _ = ca_cp_schedule_tool_dag(durations, 3, "sequential")
    t_fifo, _ = ca_cp_schedule_tool_dag(durations, 3, "fifo")
    t_cp, _ = ca_cp_schedule_tool_dag(durations, 3, "cp_heft")
    assert t_cp == 600.0
    assert t_fifo == 800.0
    assert t_seq == 1400.0
    assert t_cp < t_fifo < t_seq


def test_simulator_determinism():
    w = WORKLOADS["enterprise_rag"]
    cfg = build_stack_configs()["riskbudget_agentrag"]
    r1 = simulate_workload(w, cfg, seed=12345)
    r2 = simulate_workload(w, cfg, seed=12345)
    assert r1 == r2


def test_collision_silent_failure_and_visionzip_falsification():
    stacks = build_stack_configs()
    # Collision 1: loose semantic cache + uncalibrated cascade on Enterprise RAG
    r_c1 = simulate_workload(WORKLOADS["enterprise_rag"], stacks["collision_loose_cache_uncal_cascade"], seed=20261218)
    assert r_c1.silent_failure_rate > 0.70
    assert r_c1.final_task_accuracy < 0.30

    # Collision 2: VisionZip CLS pruning on Multimodal VQA
    r_c2 = simulate_workload(WORKLOADS["multimodal_vqa"], stacks["collision_visionzip_ocr_destroy"], seed=20261218)
    assert r_c2.retrieval_ocr_recall < 0.05
    assert r_c2.final_task_accuracy < 0.05


def test_collision_bursty_parrot_and_blind_paste_retry_storm():
    stacks = build_stack_configs()
    w = WORKLOADS["bursty_research"]
    r_opt = simulate_workload(w, stacks["riskbudget_agentrag"], seed=20261218)
    r_c3 = simulate_workload(w, stacks["collision_full_compaction_parrot"], seed=20261218)
    r_c4 = simulate_workload(w, stacks["collision_blind_paste_retry_storm"], seed=20261218)

    assert r_opt.slo_attainment >= 0.98
    assert r_c3.p99_latency_ms > 2.2 * r_opt.p99_latency_ms
    assert r_c3.slo_attainment < 0.25
    assert r_c4.p99_latency_ms > 2.2 * r_opt.p99_latency_ms
    assert r_c4.slo_attainment < 0.40


def test_lean_proofs_hygiene():
    lean_file = os.path.join(ROOT, "proofs.lean")
    assert os.path.isfile(lean_file)
    src = open(lean_file, encoding="utf-8").read()
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_comments = re.sub(r"--[^\n]*", "", no_block)
    assert not re.search(r"\bsorry\b", no_comments)
    assert not re.search(r"\baxiom\b", no_comments)
    assert "import Mathlib" not in no_comments
