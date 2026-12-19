"""Pytest suite for `frontier-opt-r10-oss-ring-attn-double-buffer` (>= 8 tests)."""

from __future__ import annotations

import pathlib
import re
import subprocess
import numpy as np

from sim import (
    full_attention,
    ring_attention,
    simulate_ring_timeline,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def test_non_causal_ring_attention_exactness() -> None:
    """Both Contiguous and Striped non-causal Ring Attention match full O(S^2) attention < 1e-11."""
    rng = np.random.default_rng(1)
    Q, K, V = rng.standard_normal((256, 64)), rng.standard_normal((256, 64)), rng.standard_normal((256, 64))
    ref = full_attention(Q, K, V, causal=False)
    for P in (4, 8):
        c = ring_attention(Q, K, V, P=P, causal=False, striped=False)
        s = ring_attention(Q, K, V, P=P, causal=False, striped=True)
        assert float(np.max(np.abs(c.out - ref))) < 1e-11
        assert float(np.max(np.abs(s.out - ref))) < 1e-11


def test_causal_ring_attention_exactness() -> None:
    """Both Contiguous and Striped causal Ring Attention match full causal attention < 1e-11."""
    rng = np.random.default_rng(2)
    Q, K, V = rng.standard_normal((512, 64)), rng.standard_normal((512, 64)), rng.standard_normal((512, 64))
    ref = full_attention(Q, K, V, causal=True)
    for P in (4, 8):
        c = ring_attention(Q, K, V, P=P, causal=True, striped=False)
        s = ring_attention(Q, K, V, P=P, causal=True, striped=True)
        assert float(np.max(np.abs(c.out - ref))) < 1e-11
        assert float(np.max(np.abs(s.out - ref))) < 1e-11


def test_striped_vs_contiguous_causal_work_variance() -> None:
    """Striped Ring Attention equalizes active causal blocks across ranks and crushes work variance."""
    rng = np.random.default_rng(3)
    Q, K, V = rng.standard_normal((512, 64)), rng.standard_normal((512, 64)), rng.standard_normal((512, 64))
    P = 8
    contig = ring_attention(Q, K, V, P=P, causal=True, striped=False)
    stripe = ring_attention(Q, K, V, P=P, causal=True, striped=True)

    # Contiguous rank r has r+1 active blocks (1..P); Striped has P active blocks on every rank
    assert contig.per_rank_active_blocks == list(range(1, P + 1))
    assert stripe.per_rank_active_blocks == [P] * P
    assert np.var(stripe.per_rank_active_pairs) < np.var(contig.per_rank_active_pairs) * 1e-3
    assert contig.load_imbalance_ratio > 1.80
    assert stripe.load_imbalance_ratio < 1.02


def test_ring_visit_completeness_bijection() -> None:
    """Each rank visits every KV shard [0..P-1] exactly once across P ring steps."""
    rng = np.random.default_rng(4)
    Q, K, V = rng.standard_normal((128, 32)), rng.standard_normal((128, 32)), rng.standard_normal((128, 32))
    for P in (4, 8):
        st = ring_attention(Q, K, V, P=P, causal=True, striped=True)
        for r in range(P):
            assert len(st.visit_history[r]) == P
            assert sorted(st.visit_history[r]) == list(range(P))


def test_double_buffer_overlap_formula_and_comm_hiding() -> None:
    """Double buffering achieves P * max(T_comp, T_comm) and 100% comm hiding when T_comp >= T_comm."""
    rng = np.random.default_rng(5)
    Q, K, V = rng.standard_normal((256, 64)), rng.standard_normal((256, 64)), rng.standard_normal((256, 64))
    P = 4
    st = ring_attention(Q, K, V, P=P, causal=False, striped=True)

    # Compute-bound: T_comp = 1.0 >= T_comm = 0.6 -> 100% hidden
    tl_comp = simulate_ring_timeline(st, t_comp_full_block=1.0, t_comm_kv_block=0.6)
    assert abs(tl_comp.serialized_time - P * 1.6) < 1e-12
    assert abs(tl_comp.double_buffered_time - P * 1.0) < 1e-12
    assert abs(tl_comp.comm_hidden_pct - 100.0) < 1e-12

    # Comm-bound: T_comp = 0.5 < T_comm = 1.2 -> partial hiding, still strictly faster than serialized
    tl_comm = simulate_ring_timeline(st, t_comp_full_block=0.5, t_comm_kv_block=1.2)
    assert abs(tl_comm.serialized_time - P * 1.7) < 1e-12
    assert abs(tl_comm.double_buffered_time - P * 1.2) < 1e-12
    assert tl_comm.double_buffered_time < tl_comm.serialized_time


def test_numerical_stability_large_logits_pm50() -> None:
    """Online LSE merging remains exact (< 1e-11) and finite when QK^T / sqrt(d) reaches +-50."""
    rng = np.random.default_rng(6)
    S, d, P = 256, 64, 8
    # Construct inputs whose scaled dot products span +-50
    Q = rng.uniform(-1.0, 1.0, size=(S, d)) * 6.0
    K = rng.uniform(-1.0, 1.0, size=(S, d)) * 6.0
    V = rng.standard_normal((S, d))
    raw_scores = (Q @ K.T) / np.sqrt(d)
    assert float(np.max(np.abs(raw_scores))) > 40.0

    ref = full_attention(Q, K, V, causal=True)
    st = ring_attention(Q, K, V, P=P, causal=True, striped=True)
    assert np.all(np.isfinite(st.out))
    assert float(np.max(np.abs(st.out - ref))) < 1e-11


def test_per_rank_kv_memory_reduction() -> None:
    """Per-rank KV memory is strictly P x smaller than AllGather-KV."""
    rng = np.random.default_rng(7)
    Q, K, V = rng.standard_normal((512, 64)), rng.standard_normal((512, 64)), rng.standard_normal((512, 64))
    for P in (4, 8):
        st = ring_attention(Q, K, V, P=P, causal=True, striped=True)
        assert st.allgather_kv_elements == P * st.per_rank_kv_elements
        assert st.per_rank_kv_elements == 2 * (512 // P) * 64


def test_striped_wall_clock_beats_contiguous_causal() -> None:
    """Striped double-buffered causal ring beats contiguous causal ring by >1.7x wall clock."""
    rng = np.random.default_rng(8)
    Q, K, V = rng.standard_normal((512, 64)), rng.standard_normal((512, 64)), rng.standard_normal((512, 64))
    contig = ring_attention(Q, K, V, P=8, causal=True, striped=False)
    stripe = ring_attention(Q, K, V, P=8, causal=True, striped=True)
    tl_c = simulate_ring_timeline(contig, t_comp_full_block=1.0, t_comm_kv_block=0.45)
    tl_s = simulate_ring_timeline(stripe, t_comp_full_block=1.0, t_comm_kv_block=0.45)
    assert tl_c.double_buffered_time / tl_s.double_buffered_time > 1.75


def test_lean_proofs_pure_init_compile() -> None:
    """proofs.lean compiles cleanly in pure Lean 4 Init (>= 12 theorems, no Mathlib/sorry/axiom)."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in text
    assert not re.search(r"\bsorry\b", text)
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE)
    assert len(re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", text, re.MULTILINE)) >= 12

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
