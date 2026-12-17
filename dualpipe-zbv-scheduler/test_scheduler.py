"""Unit tests for Problem 11: Zero-Bubble & Bidirectional Pipeline Parallelism Simulator.

Verifies:
- Zero dependency violations & exact synchronous SGD completeness across all 6 schedules
  for PP in {4, 8, 16} and M in {8, 16, 32, 64}.
- Analytical 1F1B bubble & activation memory identities.
- ZB-H1 equal-memory bubble reduction vs 1F1B.
- ZB-V dense superiority vs DualPipe/DualPipeV and 1x vs 2x weight memory.
- DualPipe & DualPipeV MoE All-to-All overlap speedup vs ZB-V.
- Endpoint imbalance (heavy Embedding + LM-Head) Rank-0 double-hit on V-shape.
- Pathway C constrained auto-scheduler (beam + MILP) strict M_cap enforcement.
- Negative test: verifier detects injected dependency violations.
"""

from __future__ import annotations

import pytest

from auto_scheduler import beam_auto_schedule, milp_auto_schedule
from schedules import ALL_SCHEDULES, run_schedule, schedule_1f1b, schedule_zb_h1, schedule_zb_v
from simulator import ExecutedEvent, make_uniform_workload, verify_schedule


@pytest.mark.parametrize("pp", [4, 8, 16])
@pytest.mark.parametrize("m", [8, 16, 32, 64])
@pytest.mark.parametrize("name", ALL_SCHEDULES)
def test_all_schedules_zero_violations(pp: int, m: int, name: str) -> None:
    res = run_schedule(name, pp=pp, num_microbatches=m, t_f=1.0, t_b=1.0, t_w=1.0)
    assert res.verified, f"{name} PP={pp} M={m} failed: {res.verification_errors}"
    assert len(res.verification_errors) == 0


def test_1f1b_exact_analytical_bubble_and_memory() -> None:
    for pp in (4, 8, 16):
        for m in (16, 32, 64):
            res = run_schedule("1F1B", pp=pp, num_microbatches=m, t_f=1.0, t_b=1.0, t_w=1.0)
            assert res.verified
            expected_bubble = (pp - 1) / (m + pp - 1)
            assert abs(res.bubble_fraction - expected_bubble) < 1e-6
            assert res.peak_activation_mem == float(pp)
            assert res.weight_mem_multiplier == 1.0


def test_zbh1_beats_1f1b_at_equal_activation_memory() -> None:
    for pp in (4, 8, 16):
        r_1f1b = run_schedule("1F1B", pp=pp, num_microbatches=32)
        r_zbh1 = run_schedule("ZB-H1", pp=pp, num_microbatches=32)
        assert r_zbh1.verified
        assert r_zbh1.peak_activation_mem <= r_1f1b.peak_activation_mem + 1e-6
        assert r_zbh1.makespan < r_1f1b.makespan


def test_dense_vs_moe_crossover_and_weight_memory() -> None:
    # Dense workload with realistic 3% F&B SM contention: ZB-V beats DualPipe & DualPipeV
    r_zbv_dense = run_schedule("ZB-V", pp=8, num_microbatches=64, t_f_comm=0.0, t_b_comm=0.0, fb_contention=0.03)
    r_dp_dense = run_schedule("DualPipe", pp=8, num_microbatches=64, t_f_comm=0.0, t_b_comm=0.0, fb_contention=0.03)
    r_dpv_dense = run_schedule("DualPipeV", pp=8, num_microbatches=64, t_f_comm=0.0, t_b_comm=0.0, fb_contention=0.03)
    assert r_zbv_dense.makespan < r_dp_dense.makespan
    assert r_zbv_dense.makespan < r_dpv_dense.makespan
    assert r_dp_dense.weight_mem_multiplier == 2.0
    assert r_dpv_dense.weight_mem_multiplier == 1.0
    assert r_zbv_dense.weight_mem_multiplier == 1.0

    # Heavy MoE All-to-All (rho=0.75): DualPipe and DualPipeV beat ZB-V by >15%
    r_zbv_moe = run_schedule("ZB-V", pp=8, num_microbatches=64, t_f_comm=0.75, t_b_comm=0.75, intra_comm_overlap=0.10, fb_contention=0.03)
    r_dp_moe = run_schedule("DualPipe", pp=8, num_microbatches=64, t_f_comm=0.75, t_b_comm=0.75, intra_comm_overlap=0.10, fb_contention=0.03)
    r_dpv_moe = run_schedule("DualPipeV", pp=8, num_microbatches=64, t_f_comm=0.75, t_b_comm=0.75, intra_comm_overlap=0.10, fb_contention=0.03)
    assert r_zbv_moe.makespan / r_dp_moe.makespan > 1.15
    assert r_zbv_moe.makespan / r_dpv_moe.makespan > 1.25


def test_v_shape_rank0_endpoint_bottleneck() -> None:
    # Heavy Embedding (+0.5) and LM-Head (+0.5) fold onto Rank 0 in uniform V-shape
    r_zbh1 = run_schedule("ZB-H1", pp=8, num_microbatches=32, emb_overhead=0.5, head_overhead=0.5)
    r_zbv = run_schedule("ZB-V", pp=8, num_microbatches=32, emb_overhead=0.5, head_overhead=0.5)
    assert r_zbh1.verified and r_zbv.verified
    assert r_zbh1.makespan < r_zbv.makespan


def test_auto_scheduler_respects_tight_hbm_cap() -> None:
    cfg_lin = make_uniform_workload(pp=4, num_microbatches=8, num_chunks=1, placement="linear")
    cfg_v = make_uniform_workload(pp=4, num_microbatches=8, num_chunks=2, placement="v_shape")

    for cap in (2, 3, 4):
        r_al = beam_auto_schedule(cfg_lin, mem_cap_units=cap)
        assert r_al.verified
        assert r_al.peak_activation_mem <= cap + 1e-6

        r_av = beam_auto_schedule(cfg_v, mem_cap_units=cap)
        assert r_av.verified
        assert r_av.peak_activation_mem <= cap + 1e-6

    # Exact MILP at PP=4, M=8, cap=2 must prove optimality and respect cap
    milp_r = milp_auto_schedule(cfg_lin, mem_cap_units=2, time_limit_sec=5.0)
    assert milp_r.sim_result is not None
    assert milp_r.sim_result.verified
    assert milp_r.sim_result.peak_activation_mem <= 2.0 + 1e-6
    assert milp_r.is_optimal


def test_verifier_catches_injected_dependency_violation() -> None:
    res = run_schedule("ZB-H1", pp=4, num_microbatches=8)
    assert res.verified
    # Corrupt F(0, 1) to start before F(0, 0) ends
    corrupted = []
    for e in res.events:
        if e.kind == "F" and e.mb == 0 and e.stage == 1:
            corrupted.append(ExecutedEvent(e.rank, e.kind, e.mb, e.stage, 0.0, 1.0))
        else:
            corrupted.append(e)
    res.events = corrupted
    assert verify_schedule(res) is False
    assert any("F dep violated" in err for err in res.verification_errors)
