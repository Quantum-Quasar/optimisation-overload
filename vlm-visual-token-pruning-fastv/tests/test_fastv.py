"""Unit and parity tests for `vlm-visual-token-pruning-fastv`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    VLMConfig,
    _generate_synthetic_vlm_scene,
    run_all_benchmarks,
    run_dead_end_dense,
    run_dead_end_late_prune,
    run_dead_end_random_drop,
    run_fastv_early_attn,
    run_fastv_spatial_anchor,
    verify_zero_pruning_exact_parity,
)


def test_zero_pruning_exact_parity() -> None:
    p = verify_zero_pruning_exact_parity(seed=42)
    assert p["alg1_r1_l2_err"] < 1e-13
    assert p["alg2_r1_l2_err"] < 1e-13
    assert p["alg1_r1_flops_red"] == 0.0


def test_fastv_flops_reduction_target() -> None:
    for r in run_all_benchmarks():
        assert 60.0 <= r["alg1"].flops_reduction_pct <= 75.0
        assert 60.0 <= r["alg2"].flops_reduction_pct <= 75.0


def test_certified_l2_attention_bound_holds() -> None:
    for r in run_all_benchmarks():
        for key in ("alg1", "alg2", "d1", "d2", "d3"):
            res = r[key]
            assert res.attn_l2_error <= res.certified_l2_bound + 1e-12


def test_spatial_anchor_improves_grounding_recall() -> None:
    cfg = VLMConfig(name="Test-1024", grid_h=32, grid_w=32)
    scene = _generate_synthetic_vlm_scene(cfg, seed=7)
    a2 = run_fastv_spatial_anchor(cfg, scene, keep_ratio=0.25, anchor_frac=0.25, prune_layer=2)
    d2 = run_dead_end_random_drop(cfg, scene, keep_ratio=0.25, seed=7)
    assert a2.grounding_recall >= 0.90
    assert d2.grounding_recall < 0.45


def test_late_layer_pruning_falsified() -> None:
    cfg = VLMConfig(name="Test-576", grid_h=24, grid_w=24)
    scene = _generate_synthetic_vlm_scene(cfg, seed=11)
    d3 = run_dead_end_late_prune(cfg, scene, keep_ratio=0.25, prune_layer=24)
    assert d3.flops_reduction_pct < 25.0


def test_dense_baseline_zero_savings() -> None:
    cfg = VLMConfig(name="Test-576", grid_h=24, grid_w=24)
    scene = _generate_synthetic_vlm_scene(cfg, seed=11)
    d1 = run_dead_end_dense(cfg, scene)
    assert d1.flops_reduction_pct == 0.0
    assert d1.speedup_flops == 1.0
