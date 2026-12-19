"""Unit, Eckart-Young SVD parity, RoPE orthogonality, allocator, graveyard, and Lean 4 tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

_LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from benchmarks import run_benchmark_suite  # noqa: E402
from rank_allocator import (  # noqa: E402
    LayerSpectrumProfile,
    allocate_specrank_fisher_ranks,
    allocate_uniform_ranks,
    weighted_spectral_tail_error,
)
from rope_and_svd import (  # noqa: E402
    kivi_effective_compression_ratio,
    kivi_int2_quantize_groupwise,
    svd_truncate,
    verify_eckart_young_parity,
    verify_rope_orthogonality,
)


def test_eckart_young_mirsky_exact_fp64_parity() -> None:
    max_err, is_opt = verify_eckart_young_parity(t=256, d=128, ranks=(4, 16, 32, 64), seed=42)
    assert max_err < 1e-12
    assert is_opt


def test_rope_orthogonality_and_relative_invariance() -> None:
    norm_err, ip_err = verify_rope_orthogonality(seq_len=128, dim=64, seed=42)
    assert norm_err < 1e-13
    assert ip_err < 1e-13


def test_fisher_rank_allocator_conserves_budget_and_beats_uniform() -> None:
    # 2 retrieval layers (flat spectrum up to 32) + 4 redundant layers (fast decay)
    profiles = []
    for i in range(6):
        is_ret = i < 2
        if is_ret:
            sk = np.array([3.0 if j < 32 else 0.01 for j in range(64)])
        else:
            sk = 2.0 * np.exp(-0.7 * np.arange(64))
        profiles.append(
            LayerSpectrumProfile(
                layer_idx=i,
                is_retrieval=is_ret,
                fisher_weight=10.0 if is_ret else 1.0,
                singular_values_k=sk,
                singular_values_v=sk,
                effective_rank_99=32 if is_ret else 5,
            )
        )

    budget = 96  # avg 16 per layer
    unif = allocate_uniform_ranks(6, budget, min_rank=4, max_rank=64)
    het = allocate_specrank_fisher_ranks(profiles, budget, min_rank=4, max_rank_k=64, use_k=True)

    assert sum(unif) == budget
    assert sum(het) == budget
    assert het[0] >= 32 and het[1] >= 32
    assert weighted_spectral_tail_error(profiles, het) < weighted_spectral_tail_error(profiles, unif)


def test_svd_truncation_monotonic_error() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((128, 64))
    errs = [float(np.linalg.norm(x - svd_truncate(x, r))) for r in (4, 8, 16, 32, 64)]
    for i in range(len(errs) - 1):
        assert errs[i + 1] <= errs[i] + 1e-12
    assert errs[-1] < 1e-12


def test_kivi_int2_residual_window_exactness_and_ratio() -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((1024, 128))
    q_k = kivi_int2_quantize_groupwise(x, group_size=32, axis=0, residual_len=16)
    # Residual window (last 16 tokens) must be bit-exact
    assert np.allclose(q_k[-16:], x[-16:], atol=0.0, rtol=0.0)
    ratio = kivi_effective_compression_ratio(1024, 128, group_size=32, residual_len=16)
    assert 4.8 <= ratio <= 5.2


def test_full_niah_benchmark_claims_and_graveyards() -> None:
    res = {r.method: r for r in run_benchmark_suite(seed=42)}

    # SpecRank-KVComp 4x-6x achieves 100% NIAH recall
    for key in ("specrank_kvcomp_4.0x", "specrank_kvcomp_5.0x", "specrank_kvcomp_6.0x"):
        assert res[key].niah_recall_pct == 100.0
        assert res[key].mean_attn_kl < 1e-3
        assert res[key].mean_value_cos > 0.99

    # Graveyard #1: Uniform SVD collapses below r*=36
    assert res["uniform_svd_5.0x"].niah_recall_pct <= 20.0
    # Graveyard #2: Post-RoPE naive SVD destroys positional inner products
    assert res["post_rope_naive_svd_4.0x"].niah_recall_pct <= 20.0
    assert res["post_rope_naive_svd_4.0x"].mean_attn_kl > 0.5
    # Graveyard #3: Over-compression past 8x causes NIAH collapse
    assert res["specrank_overcompress_8.5x"].niah_recall_pct <= 10.0
    assert res["specrank_overcompress_10.0x"].niah_recall_pct == 0.0


def test_claim_json_and_lean4_proofs() -> None:
    claim_path = os.path.join(_LAB_DIR, "claim.json")
    with open(claim_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["schema_version"] == "1.0"
    assert data["lab"] == "kv-cache-lowrank-eigen-compress"
    assert sum(1 for c in data["claims"] if c["verdict"] == "NOT_PROMISING") >= 3

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.isfile(lean_bin):
        lean_bin = shutil.which("lean") or ""
    assert lean_bin, "Lean 4 binary not found"
    proofs_path = os.path.join(_LAB_DIR, "proofs.lean")
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr or proc.stdout
