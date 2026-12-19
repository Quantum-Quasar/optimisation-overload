"""
Pytest Suite for H2O (Heavy-Hitter Oracle) Submodular Cumulative-Score
KV Cache Eviction (`frontier-opt-r10-oss-kv-eviction-h2o-heavy-hitter`).
"""

from __future__ import annotations

import pathlib
import subprocess
import numpy as np
import pytest

from sim import (
    make_powerlaw_attention_stream,
    run_graveyard_staleness_test,
    run_policy,
    softmax_1d,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


@pytest.fixture(scope="module")
def stream_small():
    return make_powerlaw_attention_stream(T=512, d=64, n_sinks=4, n_heavy_hitters=20, seed=101)


@pytest.fixture(scope="module")
def stream_full():
    return make_powerlaw_attention_stream(T=2048, d=64, n_sinks=4, n_heavy_hitters=36, seed=2026)


def test_strict_budget_invariant_all_policies(stream_small):
    logits, V, hh = stream_small
    for B in [64, 128]:
        for pol in ["Sliding-Window-Only", "Random-Eviction", "H2O-HeavyHitter"]:
            m = run_policy(pol, logits, V, hh, budget=B)
            assert m.max_cache_size <= B


def test_exact_equivalence_when_T_le_B():
    logits, V, hh = make_powerlaw_attention_stream(T=96, d=32, n_sinks=2, n_heavy_hitters=8, seed=7)
    for pol in ["Sliding-Window-Only", "Random-Eviction", "H2O-HeavyHitter"]:
        m = run_policy(pol, logits, V, hh, budget=128)
        assert m.max_cache_size == 96
        assert m.pre_budget_max_err < 1e-13
        assert m.bound_violations == 0


def test_heavy_hitter_retention_and_recall(stream_full):
    logits, V, hh = stream_full
    m_h2o = run_policy("H2O-HeavyHitter", logits, V, hh, budget=128)
    assert m_h2o.hh_recall_at_T == 1.0
    assert m_h2o.mean_retained_mass > 0.95
    assert m_h2o.mean_cosine_sim > 0.999


def test_eviction_l2_error_bound_zero_violations(stream_full):
    logits, V, hh = stream_full
    for B in [128, 256]:
        for pol in ["Full-KV", "Sliding-Window-Only", "Random-Eviction", "H2O-HeavyHitter"]:
            m = run_policy(pol, logits, V, hh, budget=B)
            assert m.bound_violations == 0


def test_h2o_dominates_sliding_window_and_random(stream_full):
    logits, V, hh = stream_full
    m_h2o = run_policy("H2O-HeavyHitter", logits, V, hh, budget=256)
    m_sw = run_policy("Sliding-Window-Only", logits, V, hh, budget=256)
    m_rnd = run_policy("Random-Eviction", logits, V, hh, budget=256)

    assert m_h2o.mean_retained_mass > m_sw.mean_retained_mass + 0.70
    assert m_h2o.mean_retained_mass > m_rnd.mean_retained_mass + 0.70
    assert m_h2o.mean_rel_l2_err < 0.05 * m_sw.mean_rel_l2_err
    assert m_h2o.mean_cosine_sim > 0.999
    assert m_sw.mean_cosine_sim < 0.35


def test_compression_and_flop_reduction(stream_full):
    logits, V, hh = stream_full
    m_128 = run_policy("H2O-HeavyHitter", logits, V, hh, budget=128)
    m_256 = run_policy("H2O-HeavyHitter", logits, V, hh, budget=256)
    assert m_128.compression_ratio_at_T == 16.0
    assert m_256.compression_ratio_at_T == 8.0
    assert m_128.cum_flop_reduction_x > 8.0
    assert m_256.cum_flop_reduction_x > 4.0


def test_incremental_score_update_tracks_dominant_token():
    # Construct a deterministic 3-step stream where token 0 dominates attention
    T, d = 16, 8
    rng = np.random.default_rng(42)
    V = rng.standard_normal((T, d))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    logits = np.zeros((T, T), dtype=np.float64)
    logits[:, 0] = 10.0  # Strong anchor at token 0
    hh = np.array([0])

    # With budget=4 (B_hh=2, B_rec=2), H2O must retain token 0 while Sliding-Window evicts it
    m_h2o = run_policy("H2O-HeavyHitter", logits, V, hh, budget=4)
    m_sw = run_policy("Sliding-Window-Only", logits, V, hh, budget=4)
    assert m_h2o.hh_recall_at_T == 1.0
    assert m_sw.hh_recall_at_T == 0.0
    assert m_h2o.mean_retained_mass > 0.99
    assert m_sw.mean_retained_mass < 0.05


def test_graveyard_staleness_decay_beats_unnormalized():
    st = run_graveyard_staleness_test(T=1024, d=64, budget=64)
    assert st["decayed_new_hh_recall"] > st["unnorm_new_hh_recall"]
    assert st["decayed_retained_mass"] > st["unnorm_retained_mass"]


def test_softmax_1d_invariance_and_normalization():
    x = np.array([1000.0, 1001.0, 999.0])
    p = softmax_1d(x)
    assert np.isclose(np.sum(p), 1.0, atol=1e-12)
    assert np.all(p > 0.0)


def test_lean4_proofs_compile_cleanly():
    proc = subprocess.run(
        [LEAN_BIN, str(ROOT / "proofs.lean")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
