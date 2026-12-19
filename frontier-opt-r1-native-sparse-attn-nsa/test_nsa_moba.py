"""Pytest suite for `frontier-opt-r1-native-sparse-attn-nsa`."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    NSAConfig,
    kv_hbm_read_comparison,
    full_causal_attention_decode,
    nsa_3branch_decode,
    moba_decode,
    run_needle_fidelity_benchmark,
    probe_graveyard_failures,
)


def test_kv_hbm_reduction_6x_to_12x_at_64k() -> None:
    rows = kv_hbm_read_comparison()
    r16k = [r for r in rows if r["N"] == 16384][0]
    r32k = [r for r in rows if r["N"] == 32768][0]
    r64k = [r for r in rows if r["N"] == 65536][0]
    assert r16k["nsa_hbm_reduction_x"] > 6.0
    assert r32k["nsa_hbm_reduction_x"] > 9.0
    assert 11.0 < r64k["nsa_hbm_reduction_x"] < 12.0


def test_gqa_shared_strictly_beats_unshared_all_contexts() -> None:
    for r in kv_hbm_read_comparison():
        assert r["nsa_shared_toks"] < r["nsa_unshared_toks"]
        assert r["nsa_hbm_reduction_x"] > r["unshared_hbm_reduction_x"]


def test_convex_gating_exact_constant_preservation() -> None:
    rng = np.random.default_rng(7)
    G, N, d_k = 4, 256, 32
    Q = rng.standard_normal((G, d_k))
    K = rng.standard_normal((N, d_k))
    const_v = rng.standard_normal(d_k)
    V = np.tile(const_v, (N, 1))
    out, diag = nsa_3branch_decode(Q, K, V, cmp_stride=16, slc_block_size=32, slc_top_k=2, window_size=64)
    assert diag["redundant_scoring_macs"] == 0
    assert np.max(np.abs(out - const_v)) < 1e-13


def test_zero_redundant_fine_scoring_and_needle_recall() -> None:
    fid = run_needle_fidelity_benchmark()
    assert fid["redundant_scoring_macs"] == 0
    assert fid["needle_recall"] == 1.0
    assert fid["nsa_cosine"] > 0.99
    assert fid["nsa_rel_l2"] < 0.15


def test_moba_high_fidelity_and_beats_window_only() -> None:
    fid = run_needle_fidelity_benchmark()
    assert fid["moba_cosine"] > 0.995
    assert fid["moba_rel_l2"] < fid["window_only_rel_l2"] * 0.1


def test_invalid_non_convex_gates_rejected() -> None:
    rng = np.random.default_rng(1)
    Q = rng.standard_normal((2, 16))
    K = rng.standard_normal((128, 16))
    V = rng.standard_normal((128, 16))
    with pytest.raises(AssertionError):
        nsa_3branch_decode(Q, K, V, gates=(0.5, 0.5, 0.5))


def test_graveyard_failure_modes_quantified() -> None:
    gv = probe_graveyard_failures()
    assert gv["G1_unshared_per_head_selection"]["hbm_bloat_x"] > 3.7
    assert gv["G2_redundant_fine_scoring"]["naive_rescore_macs_per_group"] > 8_000_000
    assert gv["G3_sliding_window_only_needle_miss"]["window_only_rel_l2"] > 1.3
    assert gv["G4_unaligned_token_level_topk"]["fetch_amplification_x"] == 64.0


def test_determinism_fixed_seed() -> None:
    assert run_needle_fidelity_benchmark(seed=20261218) == run_needle_fidelity_benchmark(seed=20261218)
