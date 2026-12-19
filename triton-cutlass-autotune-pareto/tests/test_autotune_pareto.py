"""Unit, roofline, Pareto soundness, graveyard, and Lean 4 tests for `triton-cutlass-autotune-pareto`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

_LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from autotuner import (  # noqa: E402
    compute_pareto_front_indices,
    generate_search_space,
    run_bayesian_ucb,
    run_exhaustive_grid,
    run_fixed_default,
    run_no_wave_quant_ablation,
    run_random_k,
    run_roofprune_autotune,
)
from benchmarks import run_benchmark_matrix  # noqa: E402
from hardware_specs import (  # noqa: E402
    B200_SPEC,
    H100_SPEC,
    Fa3TileConfig,
    Fa3Workload,
    GemmTileConfig,
    GemmWorkload,
)
from roofline_model import (  # noqa: E402
    check_fa3_feasibility,
    check_gemm_feasibility,
    compute_wave_efficiency,
    evaluate_config,
)


def test_pareto_front_soundness_preserves_monotone_optimum() -> None:
    """Any monotone utility f(c, m, w) must achieve its global max on the Pareto front."""
    pts = [
        (10.0, 5.0, 0.9),
        (8.0, 4.0, 0.8),   # dominated by 0
        (6.0, 12.0, 0.7),
        (6.0, 10.0, 0.7),  # dominated by 2
        (9.0, 9.0, 0.95),
        (9.0, 8.0, 0.90),  # dominated by 4
    ]
    front = compute_pareto_front_indices(pts)
    assert set(front) == {0, 2, 4}

    for w_c, w_m, w_w in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.4, 0.4, 10.0), (0.7, 0.3, 5.0)]:
        f = lambda p: w_c * p[0] + w_m * p[1] + w_w * p[2]  # noqa: E731
        global_max = max(f(p) for p in pts)
        front_max = max(f(pts[i]) for i in front)
        assert front_max == pytest.approx(global_max)


def test_smem_and_rf_tmem_feasibility_boundaries() -> None:
    wl = GemmWorkload("bf16_4k", 4096, 4096, 4096, "bf16", "prefill_square")

    # SMEM overflow: 128x256x128, 4 stages BF16 -> 430,080 B > 233,472 B
    ovf_cfg = GemmTileConfig(128, 256, 128, 4, 2, True, 1)
    rep = check_gemm_feasibility(H100_SPEC, wl, ovf_cfg)
    assert not rep.feasible
    assert rep.reason == "smem_overflow"
    assert rep.smem_bytes == 430080

    # Hopper RF overflow vs Blackwell TMEM feasibility on 256x256 2-WG
    big_acc_cfg = GemmTileConfig(256, 256, 32, 2, 2, False, 1)
    rep_h100 = check_gemm_feasibility(H100_SPEC, wl, big_acc_cfg)
    rep_b200 = check_gemm_feasibility(B200_SPEC, wl, big_acc_cfg)
    assert not rep_h100.feasible
    assert rep_h100.reason == "reg_per_thread_overflow"
    assert rep_b200.feasible
    assert rep_b200.tmem_bytes == 262144


def test_fa3_feasibility_and_evaluation() -> None:
    wl = Fa3Workload("fa3_test", 4, 32, 4096, 4096, 128, "fp8", True, "prefill")
    valid_cfg = Fa3TileConfig(128, 128, 2, 2, True, 1)
    ev = evaluate_config(H100_SPEC, wl, valid_cfg)
    assert ev.feasibility.feasible
    assert ev.empirical_tflops > 500.0

    # Over-sized SMEM config: bq=256, bkv=256, 5 stages BF16
    wl_bf16 = Fa3Workload("fa3_bf16", 4, 32, 4096, 4096, 128, "bf16", True, "prefill")
    bad_cfg = Fa3TileConfig(256, 256, 5, 2, True, 1)
    rep = check_fa3_feasibility(H100_SPEC, wl_bf16, bad_cfg)
    assert not rep.feasible
    assert rep.reason == "smem_overflow"


def test_wave_quantization_tail_cliff() -> None:
    waves_h100, eta_h100 = compute_wave_efficiency(133, H100_SPEC.num_sms, occupancy=1)
    assert waves_h100 == 2
    assert eta_h100 == pytest.approx(133.0 / 264.0)
    assert eta_h100 < 0.51

    waves_b200, eta_b200 = compute_wave_efficiency(149, B200_SPEC.num_sms, occupancy=1)
    assert waves_b200 == 2
    assert eta_b200 == pytest.approx(149.0 / 296.0)
    assert eta_b200 < 0.51


def test_skinny_decode_fixed_default_graveyard() -> None:
    wl = GemmWorkload("decode_m16", 16, 4096, 4096, "fp8", "skinny_decode")
    space = generate_search_space(wl)
    exh, cache = run_exhaustive_grid(H100_SPEC, wl, space)
    fixed = run_fixed_default(H100_SPEC, wl, space)
    roof = run_roofprune_autotune(H100_SPEC, wl, space, eval_cache=cache)

    assert fixed.best_tflops / exh.best_tflops < 0.25
    assert roof.best_tflops / exh.best_tflops >= 0.98
    assert 10.0 <= roof.search_reduction_ratio <= 30.01


def test_wave_tail_ablation_graveyard() -> None:
    wl = GemmWorkload("wt_h100", 1024, 4352, 4096, "fp8", "wave_tail")
    space = generate_search_space(wl)
    exh, cache = run_exhaustive_grid(H100_SPEC, wl, space)
    nowave = run_no_wave_quant_ablation(H100_SPEC, wl, space, top_k=8, eval_cache=cache)
    roof = run_roofprune_autotune(H100_SPEC, wl, space, eval_cache=cache)

    assert nowave.best_tflops / exh.best_tflops < 0.90
    assert roof.best_tflops / exh.best_tflops >= 0.98


def test_deterministic_reproducibility() -> None:
    wl = GemmWorkload("det_check", 1024, 4352, 4096, "fp8", "wave_tail")
    space = generate_search_space(wl)
    r1 = run_random_k(H100_SPEC, wl, space, k=32, seed=7)
    r2 = run_random_k(H100_SPEC, wl, space, k=32, seed=7)
    assert r1 == r2

    b1 = run_bayesian_ucb(H100_SPEC, wl, space, k=24, init_points=8, seed=7)
    b2 = run_bayesian_ucb(H100_SPEC, wl, space, k=24, init_points=8, seed=7)
    assert b1 == b2


def test_full_benchmark_matrix_meets_all_claims() -> None:
    rows = run_benchmark_matrix(seed=42, baseline_k=48)
    assert len(rows) == 12
    for row in rows:
        assert row.pct_of_peak(row.roofprune) >= 98.0
        assert 10.0 <= row.roofprune.search_reduction_ratio <= 30.01


def test_claim_json_and_lean4_proofs() -> None:
    claim_path = os.path.join(_LAB_DIR, "claim.json")
    with open(claim_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["schema_version"] == "1.0"
    assert data["lab"] == "triton-cutlass-autotune-pareto"
    assert sum(1 for c in data["claims"] if c["verdict"] == "NOT_PROMISING") >= 3

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.isfile(lean_bin):
        lean_bin = shutil.which("lean") or ""
    assert lean_bin, "Lean 4 binary not found"
    proofs_path = os.path.join(_LAB_DIR, "proofs.lean")
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr or proc.stdout
