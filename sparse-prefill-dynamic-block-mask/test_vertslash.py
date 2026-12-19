"""Pytest unit and parity suite for `sparse-prefill-dynamic-block-mask`."""

from __future__ import annotations

import os
import re
import sys

import numpy as np
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from sim import (  # noqa: E402
    build_block_pattern_profile,
    evaluate_mask_recall_and_density,
    find_speedup_crossover_Lstar,
    probe_detect_vertslash,
    run_full_sweep,
    run_micro_kernel_parity,
    run_pareto_sweep,
    simulate_context_length,
)


def test_profile_mass_conservation() -> None:
    prof = build_block_pattern_profile(n_blocks=256, n_heads=8, seed=42)
    for h in range(8):
        total = (
            float(prof["local_mass"][h])
            + float(np.sum(prof["vert_weights"][h]))
            + float(np.sum(prof["slash_weights"][h]))
            + float(prof["bg_mass"][h])
        )
        assert abs(total - 1.0) < 1e-12


def test_block_density_upper_bound() -> None:
    n_blocks, w, bv, bs = 512, 8, 6, 8
    prof = build_block_pattern_profile(n_blocks=n_blocks, n_heads=4, w_blocks=w, seed=7)
    rng = np.random.default_rng(7)
    sel_v, sel_s = probe_detect_vertslash(n_blocks, prof, 0, w, bv, bs, rng)
    recall, density = evaluate_mask_recall_and_density(n_blocks, prof, 0, w, sel_v, sel_s)
    total_causal = n_blocks * (n_blocks + 1) // 2
    active = round(density * total_causal)
    assert active <= n_blocks * (w + bv + bs)
    assert 0.96 <= recall <= 1.0


def test_micro_kernel_parity_vertslash_beats_static() -> None:
    parity = run_micro_kernel_parity(seq_len=2048, block_size=64, seed=42)
    assert parity.vertslash_recall >= 0.90
    assert parity.static_recall < 0.70
    assert parity.vertslash_output_l2_rel_err < 0.25 * parity.static_output_l2_rel_err


def test_bit_exact_determinism() -> None:
    a = simulate_context_length(65536, seed=123)["vertslash_block"]
    b = simulate_context_length(65536, seed=123)["vertslash_block"]
    assert a == b


def test_speedup_crossover_Lstar_and_monotonicity() -> None:
    l_star = find_speedup_crossover_Lstar()
    assert 2048 <= l_star <= 8192
    for L in [16384, 32768, 65536, 131072, 262144]:
        res = simulate_context_length(L, seed=42)
        assert res["vertslash_block"].speedup_vs_dense > 1.0


def test_long_context_scaling_and_pareto_dominance() -> None:
    sweep = run_full_sweep(seed=42)
    lengths = [16384, 32768, 65536, 131072, 262144]
    # Density decays strictly as context length grows
    for i in range(len(lengths) - 1):
        assert (
            sweep[lengths[i]]["vertslash_block"].block_density
            > sweep[lengths[i + 1]]["vertslash_block"].block_density
        )
    # At 256K: >90x over Dense, >40x over Unstructured Top-K, >96.5% recall vs Static <55%
    row256 = sweep[262144]
    assert row256["vertslash_block"].recall >= 0.965
    assert row256["static_block_sparse"].recall < 0.55
    assert row256["vertslash_block"].speedup_vs_dense > 90.0
    assert row256["unstructured_topk"].latency_ms / row256["vertslash_block"].latency_ms > 40.0


def test_unstructured_topk_regresses_vs_dense_at_medium_context() -> None:
    for L in [16384, 32768, 65536]:
        res = simulate_context_length(L, seed=42)
        assert res["unstructured_topk"].speedup_vs_dense < 1.0


def test_pareto_sweep_monotone() -> None:
    pts = run_pareto_sweep(131072, seed=42)
    assert len(pts) == 5
    for i in range(len(pts) - 1):
        assert pts[i].tflops_total < pts[i + 1].tflops_total
        assert pts[i].recall <= pts[i + 1].recall + 1e-9
    assert pts[-2].recall >= 0.965


def test_lean_proofs_pure_core_and_theorem_count() -> None:
    proofs_path = os.path.join(_THIS_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()
    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    assert not re.search(r"\bsorry\b", code_only)
    assert not re.search(r"\bimport\s+Mathlib", code_only)
    assert not re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE)
    assert len(re.findall(r"^\s*theorem\b", code_only, flags=re.MULTILINE)) >= 8
