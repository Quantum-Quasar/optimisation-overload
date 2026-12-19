"""Pytest suite for `frontier-opt-r2-oss-zigzag-ring-attn/` (Zig-Zag Striped Causal Ring Attention)."""

from __future__ import annotations

import pathlib
import subprocess

import numpy as np
import pytest

from sim import (
    contiguous_ring_attention_fp64,
    full_causal_attention_fp64,
    run_numerical_parity_suite,
    simulate_cluster_scaling,
    zigzag_ring_attention_fp64,
)

ROOT = pathlib.Path(__file__).resolve().parent


@pytest.mark.parametrize("p,n,d", [(2, 48, 16), (4, 96, 32), (8, 128, 16), (16, 256, 16)])
def test_zigzag_exact_fp64_parity_vs_full_causal(p: int, n: int, d: int) -> None:
    rng = np.random.default_rng(100 + p)
    q = rng.standard_normal((n, d), dtype=np.float64)
    k = rng.standard_normal((n, d), dtype=np.float64)
    v = rng.standard_normal((n, d), dtype=np.float64)

    ref = full_causal_attention_fp64(q, k, v)
    res_z = zigzag_ring_attention_fp64(q, k, v, p, ref_out=ref)
    res_c = contiguous_ring_attention_fp64(q, k, v, p, ref_out=ref)

    assert res_z.max_abs_err_vs_full < 1e-12
    assert res_c.max_abs_err_vs_full < 1e-12
    assert res_z.total_causal_pairs == (n * (n + 1)) // 2
    assert res_c.total_causal_pairs == (n * (n + 1)) // 2


def test_zigzag_strictly_constant_per_rank_work() -> None:
    rng = np.random.default_rng(42)
    p, n, d = 8, 256, 32
    q = rng.standard_normal((n, d), dtype=np.float64)
    k = rng.standard_normal((n, d), dtype=np.float64)
    v = rng.standard_normal((n, d), dtype=np.float64)

    res_z = zigzag_ring_attention_fp64(q, k, v, p)
    assert len(set(res_z.per_rank_causal_pairs)) == 1
    assert res_z.load_imbalance_max_over_avg == pytest.approx(1.0)
    assert res_z.load_imbalance_max_over_min == pytest.approx(1.0)
    # Off-diagonal steps (step 1..P-1) must all have identical 2*c^2 work
    c = n // (2 * p)
    assert all(sp == 2 * c * c for sp in res_z.per_step_max_pairs[1:])


def test_contiguous_ring_severe_straggler_imbalance() -> None:
    rng = np.random.default_rng(42)
    p, n, d = 16, 256, 16
    q = rng.standard_normal((n, d), dtype=np.float64)
    k = rng.standard_normal((n, d), dtype=np.float64)
    v = rng.standard_normal((n, d), dtype=np.float64)

    res_c = contiguous_ring_attention_fp64(q, k, v, p)
    # Rank 0 has minimum work, rank P-1 has maximum work
    assert res_c.per_rank_causal_pairs[0] == min(res_c.per_rank_causal_pairs)
    assert res_c.per_rank_causal_pairs[-1] == max(res_c.per_rank_causal_pairs)
    # Strictly increasing across ranks
    assert list(res_c.per_rank_causal_pairs) == sorted(res_c.per_rank_causal_pairs)
    assert res_c.load_imbalance_max_over_avg > 1.90
    assert res_c.load_imbalance_max_over_min > 28.0


def test_zero_extra_ring_communication() -> None:
    rng = np.random.default_rng(99)
    for p in (2, 4, 8):
        n, d = p * 32, 16
        q = rng.standard_normal((n, d), dtype=np.float64)
        k = rng.standard_normal((n, d), dtype=np.float64)
        v = rng.standard_normal((n, d), dtype=np.float64)
        rc = contiguous_ring_attention_fp64(q, k, v, p)
        rz = zigzag_ring_attention_fp64(q, k, v, p)
        assert rz.ring_kv_tokens_sent_per_rank == rc.ring_kv_tokens_sent_per_rank


def test_cluster_scaling_p2_to_p64_approaches_2x_speedup() -> None:
    rows = simulate_cluster_scaling()
    assert [r.world_size for r in rows] == [2, 4, 8, 16, 32, 64]
    for r in rows:
        assert r.zigzag_imbalance_max_avg == pytest.approx(1.0)
        assert r.zigzag_imbalance_max_min == pytest.approx(1.0)
        assert r.comm_ratio_zigzag_over_contig == pytest.approx(1.0)
    assert rows[0].step_time_speedup == pytest.approx(1.5, rel=1e-2)
    assert rows[-1].step_time_speedup > 1.98
    assert rows[-1].contig_compute_waste_pct > 49.0


def test_extreme_logit_scale_numerical_stability() -> None:
    """Verify PR #34 stable sigmoid/logsigmoid LSE merge under large logit magnitudes."""
    rng = np.random.default_rng(123)
    p, n, d = 4, 64, 16
    q = rng.standard_normal((n, d), dtype=np.float64) * 8.0
    k = rng.standard_normal((n, d), dtype=np.float64) * 8.0
    v = rng.standard_normal((n, d), dtype=np.float64)
    ref = full_causal_attention_fp64(q, k, v)
    rz = zigzag_ring_attention_fp64(q, k, v, p, ref_out=ref)
    assert np.all(np.isfinite(rz.output))
    assert rz.max_abs_err_vs_full < 1e-12


def test_parity_suite_all_pass() -> None:
    results = run_numerical_parity_suite(seed=2026)
    assert len(results) == 4
    for _, _, _, err_c, err_z, imb_c, imb_z in results:
        assert err_c < 1e-12
        assert err_z < 1e-12
        assert imb_c > 1.45
        assert imb_z == pytest.approx(1.0)


def test_lean4_proofs_compile_zero_warnings() -> None:
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(ROOT / "proofs.lean")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""
    assert proc.stderr.strip() == ""
