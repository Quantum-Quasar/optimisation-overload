"""Unit, numerical-parity, and graveyard-threshold tests for `speculative-kv-cache-eviction`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from kv_cache import ModelHWConfig, generate_long_context_workload, jaccard_overlap
from spec_decoding import (
    TreeDraftConfig,
    compute_step_latency,
    exact_speculative_marginal,
    expected_accepted_tokens_tree,
    total_variation_distance,
)
from eviction_policies import (
    ContextLogitModel,
    evaluate_full_fp16_eagle3,
    evaluate_independent_eviction,
    evaluate_naive_h2o_specdec,
    evaluate_shared_evict_speckv,
    evaluate_unguarded_int2_specdec,
)
from simulator import run_graveyard_sweeps


def test_exact_rejection_sampling_preservation_random_distributions():
    """Verify TVD(p_spec, p_target) == 0.0 (to FP64 eps) for arbitrary mismatched drafts."""
    rng = np.random.default_rng(1234)
    for _ in range(50):
        p = rng.dirichlet(np.ones(64) * 0.4)
        q = rng.dirichlet(np.ones(64) * 0.4)
        p_spec, alpha, tvd_err = exact_speculative_marginal(p, q)
        assert tvd_err < 1e-14, f"Expected TVD=0, got {tvd_err}"
        assert np.allclose(p_spec, p, atol=1e-14)
        expected_alpha = 1.0 - total_variation_distance(p, q)
        assert abs(alpha - expected_alpha) < 1e-14


def test_kv_memory_accounting_and_savings_ratio():
    """Verify exact FP16 and KIVI INT2 memory calculations and conservation."""
    hw = ModelHWConfig()
    # 70B GQA: 80 layers * 2 (K+V) * 8 heads * 128 dim * 2 bytes = 327,680 bytes/tok
    assert hw.fp16_bytes_per_token == 327680.0
    # 256K Full FP16 KV = 262144 * 327680 / 1024^3 = 80.0 GB exactly
    assert abs(hw.kv_memory_gb(262144, 0) - 80.0) < 1e-12
    # Hybrid 1664 FP16 + 2432 KIVI INT2 (3 bits/elem) must be strictly smaller than 4096 FP16
    hybrid_gb = hw.kv_memory_gb(1664, 2432)
    fp16_4k_gb = hw.kv_memory_gb(4096, 0)
    assert hybrid_gb < fp16_4k_gb
    assert hw.memory_savings_ratio(262144, 1664, 2432) > 100.0


def test_tree_expectation_monotonicity_and_speedup_inversion():
    """Verify E[tau(alpha)] is strictly monotone and alpha < alpha* triggers speedup < 1x."""
    hw = ModelHWConfig()
    tree = TreeDraftConfig()
    vals = [expected_accepted_tokens_tree(a, tree) for a in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert vals[0] == 1.0
    assert vals[-1] == 1.0 + tree.depth
    for a, b in zip(vals, vals[1:]):
        assert a < b

    kv_gb = hw.kv_memory_gb(4096, 0)
    lat_ref = compute_step_latency(hw, tree, 65536, kv_gb, kv_gb, alpha=0.5)
    a_star = lat_ref.alpha_star_same_kv
    assert 0.1 < a_star < 0.8

    lat_below = compute_step_latency(hw, tree, 65536, kv_gb, kv_gb, alpha=a_star - 0.05)
    lat_above = compute_step_latency(hw, tree, 65536, kv_gb, kv_gb, alpha=a_star + 0.05)
    assert lat_below.speedup_vs_same_kv_ar < 1.0
    assert lat_above.speedup_vs_same_kv_ar > 1.0


def test_shared_evict_speckv_dominates_baselines_at_64k_and_256k():
    """Verify SharedEvict-SpecKV beats Independent, Naive H2O, and Full-FP16 tok/s."""
    hw = ModelHWConfig()
    tree = TreeDraftConfig()
    for ctx in (65536, 262144):
        wl = generate_long_context_workload(context_len=ctx, seed=42)
        lm = ContextLogitModel(wl, num_trials=16)

        r_full = evaluate_full_fp16_eagle3(hw, tree, wl, lm)
        r_indep = evaluate_independent_eviction(hw, tree, wl, lm)
        r_naive = evaluate_naive_h2o_specdec(hw, tree, wl, lm)
        r_shared = evaluate_shared_evict_speckv(hw, tree, wl, lm)
        r_ung = evaluate_unguarded_int2_specdec(hw, tree, wl, lm)

        # Exact rejection-sampling TVD = 0 for all policies
        for r in (r_full, r_indep, r_naive, r_shared, r_ung):
            assert r.exact_rej_tvd < 1e-13

        # SharedEvict-SpecKV invariants
        assert r_shared.jaccard_draft_target == 1.0
        assert r_shared.needle_recall == 1.0
        assert r_shared.sink_recall == 1.0
        assert r_shared.score_pollution_displaced == 0
        assert r_shared.parity_promoted_pages > 0
        assert r_shared.fits_single_h100

        # SharedEvict-SpecKV beats baselines on alpha and throughput
        assert r_shared.alpha > r_indep.alpha + 0.35
        assert r_shared.alpha > r_naive.alpha + 0.45
        assert r_shared.alpha > r_ung.alpha + 0.45
        assert r_shared.latency.tok_per_s > r_full.latency.tok_per_s


def test_graveyard_breaks_at_thresholds():
    """Verify all 4 graveyard failure thresholds trigger as formalized."""
    g = run_graveyard_sweeps(seed=42, num_trials=24)
    # G1: Independent eviction divergence
    assert g.indep_breaks_at_jaccard < 0.35
    assert g.indep_speedup_at_break < 1.0
    # G2: Exact pigeonhole over-eviction boundary B < S + R + N
    assert g.over_evict_breaks_at_pages == g.critical_pages - 1
    assert g.over_evict_needle_recall_at_break < 1.0
    # G3: Unguarded INT2 speedup inversion
    assert g.unguarded_int2_64k_alpha < g.unguarded_int2_64k_alpha_star
    assert g.unguarded_int2_64k_speedup_same_kv < 1.0
    # G4: Naive H2O rejected-branch score pollution
    assert g.naive_h2o_64k_displaced > 30
    assert g.naive_h2o_64k_needle_recall < 0.25


def test_claim_json_canonical_schema():
    """Verify claim.json conforms to canonical v1 schema."""
    claim_path = LAB_DIR / "claim.json"
    data = json.loads(claim_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["lab"] == "speculative-kv-cache-eviction"
    assert "verify_command" in data
    assert "exactness_contract" in data
    assert len(data["claims"]) >= 5
    not_promising = [c for c in data["claims"] if c["verdict"] == "NOT_PROMISING"]
    assert len(not_promising) >= 3


def test_lean_proofs_compile_cleanly():
    """Verify proofs.lean compiles with Lean 4 with zero sorry and zero Mathlib."""
    proofs_path = LAB_DIR / "proofs.lean"
    src = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in src
    assert "sorry" not in src
    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        lean_bin = shutil.which("lean") or "lean"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed: {proc.stdout}\n{proc.stderr}"
