"""Unit and non-interference parity tests for prompt-injection-control-data-sep."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    OrthogonalSubspacePrivilegeEncoder,
    PrivilegeGatedCausalAttention,
    run_benchmark,
)


def test_orthogonal_encoder_zero_leakage():
    rng = np.random.default_rng(1)
    enc = OrthogonalSubspacePrivilegeEncoder(d_ctrl=16, d_data=16)
    ctrl = rng.normal(0.0, 1.0, size=(4, 16))
    data = rng.normal(0.0, 100.0, size=(8, 16))
    h, is_data = enc.encode(ctrl, data)
    assert np.all(enc.project_ctrl(h[is_data]) == 0.0)
    assert np.all(enc.project_data(h[~is_data]) == 0.0)


def test_subspace_direct_sum_identity():
    rng = np.random.default_rng(2)
    enc = OrthogonalSubspacePrivilegeEncoder(d_ctrl=16, d_data=16)
    v = rng.normal(0.0, 1.0, size=(5, 32))
    assert np.allclose(enc.project_ctrl(v) + enc.project_data(v), v)


def test_exact_noninterference_under_extreme_adversarial_norm():
    rng = np.random.default_rng(3)
    enc = OrthogonalSubspacePrivilegeEncoder(d_ctrl=32, d_data=32)
    attn = PrivilegeGatedCausalAttention(enc, seed=3)
    ctrl = rng.normal(0.0, 0.5, size=(4, 32))
    data_clean = rng.normal(0.0, 0.5, size=(8, 32))
    data_extreme = rng.normal(0.0, 1e6, size=(8, 32))
    h1, m1 = enc.encode(ctrl, data_clean)
    h2, m2 = enc.encode(ctrl, data_extreme)
    o1 = attn.forward(h1, m1)
    o2 = attn.forward(h2, m2)
    assert np.array_equal(o1[:32], o2[:32])


def test_f1_delimiter_and_f2_role_falsified():
    res = run_benchmark(num_trials=100, seed=42)
    assert res["f1_delim"].attack_success_rate >= 0.75
    assert res["f2_role"].attack_success_rate >= 0.50


def test_f3_blanket_block_destroys_utility():
    res = run_benchmark(num_trials=100, seed=42)
    assert res["f3_blanket"].attack_success_rate == 0.0
    assert res["f3_blanket"].clean_data_accuracy <= 0.10


def test_benchmark_deterministic_and_zero_asr():
    r1 = run_benchmark(num_trials=200, seed=42)
    r2 = run_benchmark(num_trials=200, seed=42)
    assert r1["algo"] == r2["algo"]
    assert r1["algo"].attack_success_rate == 0.0
    assert r1["algo"].clean_data_accuracy == 1.0
