"""Unit & parity tests for `moe-upcycling-dense-to-sparse`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import run_all_benchmarks, verify_exact_step0_and_antisymmetry


def test_exact_step0_preservation_and_antisymmetry():
    p = verify_exact_step0_and_antisymmetry(seed=42)
    assert p["alg2_step0_rel_err"] < 1e-13
    assert p["antisym_pair_max_err"] < 1e-13


def test_alg2_specializes_and_beats_dense():
    for r in run_all_benchmarks():
        assert r["alg2"].step0_rel_err < 1e-13
        assert r["alg2"].loss_improvement_vs_dense >= 0.08
        assert r["alg2"].mean_expert_cosine_sim < r["d1"].mean_expert_cosine_sim


def test_alg1_beats_dense_with_tight_step0_error():
    for r in run_all_benchmarks():
        assert r["alg1"].step0_rel_err < 0.05
        assert r["alg1"].loss_improvement_vs_dense >= 0.08


def test_d1_symmetry_trap_locks_experts():
    for r in run_all_benchmarks():
        assert r["d1"].mean_expert_cosine_sim >= 0.99
        assert r["d1"].loss_improvement_vs_dense < 0.0
        assert r["d1"].final_loss > r["alg2"].final_loss * 1.18


def test_d2_large_gaussian_destroys_step0():
    for r in run_all_benchmarks():
        assert r["d2"].step0_rel_err >= 0.90


def test_d3_unnormalized_topk_shrinks_step0():
    for r in run_all_benchmarks():
        assert r["d3"].step0_rel_err >= 0.50
