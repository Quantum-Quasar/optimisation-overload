"""Pytest suite for Wave 76 Lab 3: speculative-eagle3-feature-fuse."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB_DIR)

from simulator import (
    H100_70B_EAGLE3_SPEC,
    choose_adaptive_k,
    evaluate_all_eagle_methods,
    verify_lossless_rejection_parity,
)


def test_lossless_rejection_sampling_exact_tvd_zero() -> None:
    tvd = verify_lossless_rejection_parity(vocab_size=256, seed=7603)
    assert tvd < 1e-13


def test_trilayer_beats_eagle1_and_alllayer_concat() -> None:
    res = evaluate_all_eagle_methods(H100_70B_EAGLE3_SPEC)
    tri = res["eagle3_trilayer"]
    assert tri.speedup_vs_ar > res["d1_eagle1_toplayer"].speedup_vs_ar * 1.30
    assert tri.speedup_vs_ar > res["d2_alllayer_concat"].speedup_vs_ar * 2.00


def test_adaptive_depth_strictly_dominates_fixed_k() -> None:
    res = evaluate_all_eagle_methods(H100_70B_EAGLE3_SPEC)
    adap = res["eagle3_adaptive_depth"]
    tri = res["eagle3_trilayer"]
    assert adap.speedup_vs_ar > tri.speedup_vs_ar
    assert adap.high_entropy_speedup > tri.high_entropy_speedup


def test_adaptive_k_shrinks_under_high_entropy() -> None:
    k_low_ent = choose_adaptive_k(H100_70B_EAGLE3_SPEC, alpha_est=0.87, fused_layers=3, k_max=8)
    k_high_ent = choose_adaptive_k(H100_70B_EAGLE3_SPEC, alpha_est=0.44, fused_layers=3, k_max=8)
    assert k_high_ent < k_low_ent


def test_dead_end_d2_alllayer_regresses_on_high_entropy() -> None:
    res = evaluate_all_eagle_methods(H100_70B_EAGLE3_SPEC)
    assert res["d2_alllayer_concat"].high_entropy_speedup < 0.70
    assert res["d3_fixed_deep_k12"].high_entropy_speedup < 1.05


def test_lean4_proofs_compile_cleanly() -> None:
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proc = subprocess.run(
        [lean_bin, os.path.join(LAB_DIR, "proofs.lean")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
