"""Unit and parity tests for `pipeline-bubble-zero-v-schedule/`."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulator import (
    PipelineConfig,
    simulate_1f1b,
    simulate_rigid_zb_static,
    simulate_zb_v_elastic_steal,
    simulate_zb_v_symmetric,
    verify_gradient_accumulation_parity,
)


def test_gradient_accumulation_parity():
    p = verify_gradient_accumulation_parity(P=8, M=32, dim=16, seed=42)
    assert p["max_abs_diff"] < 1e-13
    assert p["rel_l2"] < 1e-14


def test_zbv_exact_activation_memory_symmetry():
    for P in (4, 8, 16):
        cfg = PipelineConfig(num_stages=P, num_microbatches=4 * P)
        a1 = simulate_zb_v_symmetric(cfg)
        f1 = simulate_1f1b(cfg)
        assert a1.mem_imbalance_ratio == 1.0
        assert a1.max_stage_mem == 0.5 * P
        assert f1.max_stage_mem == float(P)
        assert f1.mem_imbalance_ratio == float(P)


def test_zbv_near_zero_bubble_healthy():
    cfg = PipelineConfig(num_stages=16, num_microbatches=64)
    f1 = simulate_1f1b(cfg)
    a1 = simulate_zb_v_symmetric(cfg)
    assert a1.bubble_fraction < 0.005
    assert f1.bubble_fraction > 0.18


def test_elastic_w_steal_absorbs_30pct_straggler():
    cfg = PipelineConfig(num_stages=8, num_microbatches=32)
    f2 = simulate_rigid_zb_static(cfg, straggler_stage=4, straggler_slowdown=0.30)
    a1 = simulate_zb_v_symmetric(cfg, straggler_stage=4, straggler_slowdown=0.30)
    a2 = simulate_zb_v_elastic_steal(cfg, straggler_stage=4, straggler_slowdown=0.30)
    assert a2.makespan < a1.makespan < f2.makespan
    assert a2.bubble_fraction < 0.09
    assert f2.bubble_fraction > 0.27


def test_boundary_straggler_single_helper():
    cfg = PipelineConfig(num_stages=8, num_microbatches=32)
    f2 = simulate_rigid_zb_static(cfg, straggler_stage=0, straggler_slowdown=0.25)
    a2 = simulate_zb_v_elastic_steal(cfg, straggler_stage=0, straggler_slowdown=0.25)
    assert a2.makespan < f2.makespan
    assert a2.exact_work_conserved
