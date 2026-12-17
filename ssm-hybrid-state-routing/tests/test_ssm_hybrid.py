"""Pytest suite for ssm-hybrid-state-routing."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verify import verify_exact_identities
from benchmarks import (
    benchmark_hybrid_placement,
    benchmark_long_range_niah,
    benchmark_mqar_capacity,
    benchmark_trained_mqar,
    benchmark_variable_overwrite,
)
from roofline import evaluate_roofline_sweep, memory_crossover_length, state_capacity_walls


def test_exact_algebraic_equivalences():
    errs = verify_exact_identities()
    for name, val in errs.items():
        assert val < 1e-12, f"{name} exceeded 1e-12: {val}"


def test_mqar_capacity_wall_and_sir():
    res = benchmark_mqar_capacity(n_trials=12, seed=42)
    assert res["by_M"][32]["gated_deltanet_ortho_acc"] == 1.0
    assert res["by_M"][128]["exact_softmax_attn_acc"] == 1.0
    assert res["by_M"][128]["hybrid_25pct_attn_acc"] == 1.0
    assert res["by_M"][128]["mamba2_ssd_a100_acc"] < 0.80
    assert res["by_M"][128]["gated_deltanet_b100_acc"] < 0.45
    for r in res["sir_validation"]:
        if r["M"] >= 16:
            assert r["rel_err"] < 0.08


def test_trained_mqar_overcapacity_wall():
    res = benchmark_trained_mqar(seed=7)
    r32 = res["regimes"][32]
    assert r32["exact_softmax_attn"]["val_acc"] >= 0.99
    assert r32["hybrid_deltanet_attn"]["val_acc"] >= 0.95
    assert r32["mamba2_ssd"]["val_acc"] < 0.85
    assert r32["gated_deltanet"]["val_acc"] < 0.60


def test_variable_overwrite_deltanet_vs_scalar_decay():
    res = benchmark_variable_overwrite(n_trials=12, seed=123)
    ow8 = res["by_overwrites"][8]
    assert ow8["gated_deltanet_exact"]["overall"] == 1.0
    assert ow8["mamba2_ssd_a100"]["hot"] < 0.35
    assert ow8["mamba2_ssd_a090"]["cold"] == 0.0
    assert ow8["deltanet_no_overwrite_a098"]["hot"] < 0.85


def test_niah_and_hybrid_placement():
    niah = benchmark_long_range_niah(n_trials=6, seed=2026)
    assert niah["by_needle_len"][16][8192]["swa_256"] == 0.0
    assert niah["by_needle_len"][16][8192]["gated_deltanet_selective"] == 1.0
    assert niah["by_needle_len"][64][8192]["jamba_12_5pct_hybrid"] == 1.0
    assert niah["by_needle_len"][64][8192]["zamba_shared_kv_hybrid"] == 1.0
    assert niah["by_needle_len"][64][8192]["gated_deltanet_selective"] < 0.70

    plc = benchmark_hybrid_placement(n_trials=15, seed=99)["placements"]
    assert plc["uniform"]["hop2_acc"] == 1.0
    assert plc["all"]["hop2_acc"] == 1.0
    assert plc["final"]["hop2_acc"] < 0.65
    assert plc["early"]["hop2_acc"] < 0.65


def test_roofline_and_crossover():
    assert memory_crossover_length(n_heads=32, d_state=128, n_kv_heads=8) == 256.0
    walls = state_capacity_walls(d_head=32, d_state=32, n_heads=1, vocab_classes=32)
    assert walls["M_exact_per_head"] == 32.0
    assert walls["M_additive_reliable"] < 10.0

    rows = evaluate_roofline_sweep(seq_lens=[4096, 131072, 1048576])
    r1m = {r["arch"]: r for r in rows if r["seq_len"] == 1048576}
    assert r1m["Full-Attention-100pct (GQA-8)"]["fits_h100_80gb"] is False
    assert r1m["Jamba-12.5pct (Uniform 1:7)"]["fits_h100_80gb"] is True
    assert r1m["Zamba-SharedKV (25% Attn, 1 Shared KV)"]["mem_reduction_vs_full"] > 30.0
