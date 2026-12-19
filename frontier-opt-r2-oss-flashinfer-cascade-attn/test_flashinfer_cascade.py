"""Pytest suite for FlashInfer Cascade Attention (`frontier-opt-r2-oss-flashinfer-cascade-attn`)."""

from __future__ import annotations

import pathlib
import subprocess

import numpy as np
import pytest

from sim import (
    attention_segment_fp64,
    cascade_2level_fp64,
    cascade_3level_fp64,
    merge_state_fp64,
    run_batch_sweep,
    verify_numerical_equivalence,
)


def test_2level_and_3level_fp64_exact_equivalence() -> None:
    """2-level and 3-level Cascade Attention match unified FP64 attention to <1e-12."""
    eq = verify_numerical_equivalence(seed=42)
    assert eq["max_err_2level_out"] < 1e-12
    assert eq["max_err_2level_lse"] < 1e-12
    assert eq["max_err_3level_out"] < 1e-12
    assert eq["max_err_3level_lse"] < 1e-12
    assert eq["max_err_assoc_lr"] < 1e-12


def test_merge_state_commutativity_and_extreme_logit_stability() -> None:
    """Base-2 LSE merge is commutative and overflow-free even at extreme logit scales (+/- 800)."""
    rng = np.random.default_rng(7)
    v_a = rng.standard_normal((4, 8, 16))
    v_b = rng.standard_normal((4, 8, 16))
    s_a = rng.uniform(500.0, 800.0, size=(4, 8))
    s_b = rng.uniform(500.0, 800.0, size=(4, 8))

    v_ab, s_ab = merge_state_fp64(v_a, s_a, v_b, s_b)
    v_ba, s_ba = merge_state_fp64(v_b, s_b, v_a, s_a)
    assert np.isfinite(v_ab).all() and np.isfinite(s_ab).all()
    assert np.max(np.abs(v_ab - v_ba)) < 1e-12
    assert np.max(np.abs(s_ab - s_ba)) < 1e-12


def test_empty_segment_identity_and_nan_guard() -> None:
    """Merging with an empty segment (`L=0`, `LSE=-inf`) is an exact identity without NaNs."""
    rng = np.random.default_rng(13)
    q = rng.standard_normal((4, 4, 16))
    k_sh = rng.standard_normal((32, 4, 16))
    v_sh = rng.standard_normal((32, 4, 16))
    k_empty = np.zeros((4, 0, 4, 16), dtype=np.float64)
    v_empty = np.zeros((4, 0, 4, 16), dtype=np.float64)

    ref_o, ref_lse = attention_segment_fp64(q, k_sh, v_sh)
    cas_o, cas_lse = cascade_2level_fp64(q, k_sh, v_sh, k_empty, v_empty)
    assert np.max(np.abs(ref_o - cas_o)) < 1e-12
    assert np.max(np.abs(ref_lse - cas_lse)) < 1e-12

    # Two empty states merged must stay 0.0 and -inf (no 0/0 NaN)
    o_e, s_e = attention_segment_fp64(q, k_empty, v_empty)
    m_o, m_s = merge_state_fp64(o_e, s_e, o_e, s_e)
    assert not np.isnan(m_o).any()
    assert np.all(m_o == 0.0)
    assert np.all(np.isneginf(m_s))


def test_3level_associativity_across_arbitrary_group_partition() -> None:
    """3-level left-to-right vs right-to-left merge matches unified attention with uneven groups."""
    rng = np.random.default_rng(99)
    b, h, d = 6, 4, 16
    q = rng.standard_normal((b, h, d))
    k_sys = rng.standard_normal((40, h, d))
    v_sys = rng.standard_normal((40, h, d))
    k_doc = rng.standard_normal((3, 30, h, d))
    v_doc = rng.standard_normal((3, 30, h, d))
    gids = np.array([0, 0, 0, 1, 2, 2], dtype=np.int64)
    k_u = rng.standard_normal((b, 12, h, d))
    v_u = rng.standard_normal((b, 12, h, d))

    ol, sl = cascade_3level_fp64(q, k_sys, v_sys, k_doc, v_doc, gids, k_u, v_u, merge_order="left")
    or_, sr = cascade_3level_fp64(q, k_sys, v_sys, k_doc, v_doc, gids, k_u, v_u, merge_order="right")
    assert np.max(np.abs(ol - or_)) < 1e-12
    assert np.max(np.abs(sl - sr)) < 1e-12


def test_hbm_traffic_reduction_and_speedup_monotonicity() -> None:
    """KV HBM reduction and latency speedup increase monotonically with batch size B=1..128."""
    sweep = run_batch_sweep()
    for prev, curr in zip(sweep, sweep[1:]):
        assert curr.cas2_hbm_reduction_x > prev.cas2_hbm_reduction_x
        assert curr.cas2_speedup_x > prev.cas2_speedup_x
        assert curr.cas3_hbm_reduction_x > prev.cas3_hbm_reduction_x

    b128 = sweep[-1]
    assert b128.cas2_hbm_reduction_x == pytest.approx(26.40, abs=0.05)
    assert b128.cas2_speedup_x >= 20.0
    assert b128.cas3_hbm_reduction_x == pytest.approx(20.31, abs=0.05)
    assert b128.cas3_speedup_x >= 15.0


def test_graveyard_overhead_cliffs_at_small_batch() -> None:
    """At B=1 (zero sharing) and B=4 G=4 (zero mid-level sharing), cascade loses to standard."""
    sweep = run_batch_sweep()
    assert sweep[0].cas2_speedup_x < 1.0
    assert sweep[0].cas3_speedup_x < 1.0
    assert sweep[2].batch_size == 4 and sweep[2].cas3_speedup_x < 1.0


def test_lean4_proofs_compile() -> None:
    """Pure Lean 4 Init proofs compile cleanly with exit code 0."""
    root = pathlib.Path(__file__).resolve().parent
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(root / "proofs.lean")],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 failed:\n{proc.stdout}\n{proc.stderr}"
