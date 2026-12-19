"""Pytest suite for `vlm-dynamic-highres-tile-budget` (Wave 29)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import pytest

_LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from sim import (  # noqa: E402
    PREFILL_SLO_MS,
    TOKEN_BUDGET_MAX,
    allocate_dyntile_pooling,
    compute_prefill_latency_and_attn_gflops,
    generate_dataset,
    run_all_policies,
    select_aspect_preserving_grid,
)


def test_aspect_preserving_grid_matches_extreme_ratios() -> None:
    # 1:3 tall receipt -> 1x3 or 2x3 (exact 1:3 is 1x3 or 2x6; max_tiles=6 picks 1x3 or 2x3)
    gw_t, gh_t = select_aspect_preserving_grid(672, 2016, max_tiles=6)
    assert gw_t * gh_t <= 6
    assert gh_t > gw_t

    # 3:1 wide table -> gw > gh
    gw_w, gh_w = select_aspect_preserving_grid(2016, 672, max_tiles=6)
    assert gw_w * gh_w <= 6
    assert gw_w > gh_w


def test_entropy_pooling_allocator_respects_budget_and_prioritizes_ocr() -> None:
    entropies = [0.08, 0.92, 0.95, 0.06, 0.09, 0.05]
    pool_factors, used = allocate_dyntile_pooling(entropies, budget_max=TOKEN_BUDGET_MAX)
    assert used <= TOKEN_BUDGET_MAX
    # Two OCR-dense tiles (indices 1 and 2) must be kept at full 1x1 unpooled resolution
    assert pool_factors[1] == 1
    assert pool_factors[2] == 1
    # Background tiles must be aggressively pooled
    assert pool_factors[0] == 4 and pool_factors[5] == 4


def test_quadratic_attention_flop_scaling() -> None:
    lat_small, gf_small = compute_prefill_latency_and_attn_gflops(576, n_text_tokens=0)
    lat_large, gf_large = compute_prefill_latency_and_attn_gflops(576 * 4, n_text_tokens=0)
    # 4x tokens -> exactly 16x attention FLOPs
    assert gf_large / gf_small == pytest.approx(16.0, rel=1e-9)
    assert lat_large > lat_small


def test_dyntile_beats_fixed_resize_and_random_drop_under_slo() -> None:
    reps = run_all_policies(seed=42)
    dyn = reps["dyntile_vlm_budget"]
    fix = reps["fixed_336_resize"]
    rnd = reps["naive_random_drop"]

    assert dyn.max_visual_tokens <= TOKEN_BUDGET_MAX
    assert dyn.slo_compliance_pct == 100.0
    assert dyn.p95_prefill_ms <= PREFILL_SLO_MS
    assert dyn.ocr_accuracy_pct > fix.ocr_accuracy_pct + 70.0
    assert dyn.ocr_accuracy_pct > rnd.ocr_accuracy_pct + 70.0
    assert dyn.mean_aspect_distortion < fix.mean_aspect_distortion


def test_uniform_max_tile_12_violates_prefill_slo() -> None:
    reps = run_all_policies(seed=42)
    unif = reps["uniform_max_tile_12"]
    dyn = reps["dyntile_vlm_budget"]

    assert unif.slo_compliance_pct == 0.0
    assert unif.mean_prefill_ms > 4.0 * PREFILL_SLO_MS
    assert unif.mean_attn_gflops / dyn.mean_attn_gflops > 35.0


def test_deterministic_reproducibility() -> None:
    r1 = run_all_policies(seed=99)
    r2 = run_all_policies(seed=99)
    assert r1 == r2
    assert generate_dataset(seed=99) == generate_dataset(seed=99)


def test_lean4_proofs_compile_cleanly() -> None:
    lean_bin = "/home/spark/.elan/bin/lean"
    if not os.path.isfile(lean_bin):
        lean_bin = shutil.which("lean") or ""
    assert lean_bin, "Lean 4 binary not found"
    proofs_path = os.path.join(_LAB_DIR, "proofs.lean")
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr or proc.stdout
