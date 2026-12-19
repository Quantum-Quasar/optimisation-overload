"""Unit and parity tests for `dit-ada-ln-zero-fused-kernel`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import _fused_adaln_block, _unfused_adaln_block, run_all_benchmarks, run_dit_workload


def test_fused_single_pass_exact_fp64_parity():
    rng = np.random.default_rng(13)
    x = rng.standard_normal((128, 64))
    sub = rng.standard_normal((128, 64))
    gamma = rng.standard_normal(64) * 0.2
    beta = rng.standard_normal(64) * 0.2
    alpha = rng.standard_normal(64) * 0.2
    h_u, xn_u = _unfused_adaln_block(x, sub, gamma, beta, alpha)
    h_f, xn_f = _fused_adaln_block(x, sub, gamma, beta, alpha)
    assert float(np.max(np.abs(h_u - h_f))) < 1e-13
    assert float(np.max(np.abs(xn_u - xn_f))) < 1e-13


def test_zero_gate_init_exact_identity():
    rng = np.random.default_rng(17)
    x = rng.standard_normal((64, 32))
    sub = rng.standard_normal((64, 32))
    zeros = np.zeros(32)
    _, xn = _fused_adaln_block(x, sub, zeros, zeros, zeros)
    assert np.array_equal(xn, x)


def test_timestep_cache_zero_tol_exact():
    r = run_dit_workload("exact", num_tokens=128, hidden_dim=64, num_steps=20, cache_rel_tol=0.0, seed=42)
    assert r["alg2"].max_rel_l2_error < 1e-13
    assert r["alg2"].recomputed_steps == 20


def test_timestep_cache_saves_over_50pct_with_certified_bound():
    r = run_dit_workload("DiT-XL", num_tokens=512, hidden_dim=128, num_steps=50, cache_rel_tol=0.015, seed=42)
    a2 = r["alg2"]
    assert a2.mod_mlp_flops_savings_pct >= 50.0
    assert a2.max_rel_l2_error <= a2.certified_lipschitz_bound + 1e-12
    assert a2.max_rel_l2_error < 0.02


def test_dead_end_d2_unguarded_stride8_drifts():
    r = run_dit_workload("DiT-XL", num_tokens=256, hidden_dim=128, num_steps=50, seed=42)
    assert r["d2"].max_rel_l2_error > 0.15
    assert r["d2"].max_rel_l2_error > 10.0 * r["alg2"].max_rel_l2_error


def test_dead_end_d3_broadcast_first_blowup():
    rows = run_all_benchmarks(seed=42)
    for r in rows:
        d1, d3 = r["d1"], r["d3"]
        assert d3.mod_mlp_flops_total == d1.mod_mlp_flops_total * d3.num_tokens
        assert r["alg1"].hbm_reduction_ratio == 3.0
