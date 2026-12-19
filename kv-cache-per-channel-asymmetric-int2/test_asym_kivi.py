"""Thorough pytest suite for `kv-cache-per-channel-asymmetric-int2` (Wave 24)."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    _quantize_asymmetric_grouped,
    apply_kv_quant,
    compute_effective_bits_and_compression,
    generate_realistic_kv_head,
    run_simulation,
)


def test_exact_compression_formula_and_monotonicity():
    ratios = []
    for L in (4096, 16384, 32768, 65536, 131072):
        bits, ratio = compute_effective_bits_and_compression(L, 2, 32, 64, 128)
        assert 2.5 < bits < 3.0
        ratios.append(ratio)
    # Residual buffer R=128 amortizes monotonically with context length
    assert ratios == sorted(ratios)
    assert ratios[-1] > 6.35


def test_zero_point_shift_invariance_numerical():
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 1.0, size=(256, 64))
    bias = 15.0
    q1 = _quantize_asymmetric_grouped(x, bits=2, group_size=64, axis=0)
    q2 = _quantize_asymmetric_grouped(x + bias, bits=2, group_size=64, axis=0) - bias
    assert np.max(np.abs(q1 - q2)) < 1e-12


def test_residual_fp16_window_bit_exact():
    _, K, V = generate_realistic_kv_head(seq_len=1024, head_dim=128, num_queries=8, seed=7)
    K_hat, V_hat = apply_kv_quant(K, V, scheme="asym_kivi_int2", group_size=64, residual_len=128)
    assert np.array_equal(K_hat[-128:], K[-128:])
    assert np.array_equal(V_hat[-128:], V[-128:])


def test_asym_kivi_beats_pertoken_and_sym_int2_on_outliers():
    res = run_simulation(seed=42)
    by_name = {m["method_name"]: m for m in res["methods"]}
    kivi = by_name["AsymKIVI-INT2"]
    pt2 = by_name["PerToken-Key-INT2"]
    sym2 = by_name["Sym-INT2-KV"]
    int4 = by_name["Sym-INT4-KV"]

    assert kivi["logit_mae"] < int4["logit_mae"]
    assert pt2["logit_mae"] > 8.0 * kivi["logit_mae"]
    assert sym2["logit_mae"] > 6.0 * kivi["logit_mae"]
    assert kivi["attn_output_cos_sim"] > 0.90
    assert pt2["attn_output_cos_sim"] < 0.65


def test_graveyard_g3_zero_residual_degrades_fidelity():
    res = run_simulation(seed=42)
    g3 = res["graveyard_probes"]["G3_zero_residual_buffer"]
    assert g3["r0_logit_mae"] > g3["r128_logit_mae"]
    assert g3["r0_tvd"] > g3["r128_tvd"]
    assert g3["r0_rel_l2"] > g3["r128_rel_l2"]


def test_graveyard_g4_tiny_group_metadata_bloat():
    b_g4, r_g4 = compute_effective_bits_and_compression(131072, 2, 32, 4, 128)
    b_int4, r_int4 = compute_effective_bits_and_compression(131072, 4, 16, 64, 128)
    assert b_g4 > 10.0
    assert r_g4 < 1.65
    assert r_g4 < r_int4


def test_asymmetric_quant_rounding_step_bound_empirical():
    rng = np.random.default_rng(99)
    x = rng.uniform(-5.0, 12.0, size=(256, 128))
    deq = _quantize_asymmetric_grouped(x, bits=2, group_size=64, axis=0)
    # Check max error per (group, channel) <= (max - min) / (2 * 3) + eps
    xg = x.reshape(4, 64, 128)
    dg = deq.reshape(4, 64, 128)
    step = (np.max(xg, axis=1) - np.min(xg, axis=1)) / 3.0
    max_err = np.max(np.abs(xg - dg), axis=1)
    assert np.all(max_err <= 0.5 * step + 1e-12)


def test_lean_proofs_hygiene_and_theorem_count():
    raw = (LAB_DIR / "proofs.lean").read_text()
    clean = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    clean = re.sub(r"--.*", "", clean)
    assert "sorry" not in clean
    assert "import Mathlib" not in clean
    assert "axiom " not in clean
    theorems = re.findall(r"\btheorem\s+\w+", clean)
    assert len(theorems) >= 8
