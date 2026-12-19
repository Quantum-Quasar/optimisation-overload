"""Unit and parity tests for `model-extraction-query-rate-guard/`."""

from __future__ import annotations

import os
import random
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from simulator import (
    AdaptiveOODTarpit,
    TeacherModel,
    _argmax,
    guard_algo1_argmax_preserving,
    run_full_benchmark,
)


def test_algo1_exact_argmax_preservation():
    teacher = TeacherModel(n_classes=8, dim=16, seed=99)
    queries = teacher.sample_id_queries(100, seed=100)
    for x in queries:
        raw = teacher.logits(x)
        guarded = guard_algo1_argmax_preserving(raw, margin_cap=0.2)
        assert _argmax(raw) == _argmax(guarded)


def test_algo2_sprt_zero_false_trigger_on_id():
    teacher = TeacherModel(n_classes=8, dim=16, seed=42)
    tarpit = AdaptiveOODTarpit(teacher, llr_threshold=8.0)
    rng = random.Random(7)
    for x in teacher.sample_id_queries(100, seed=43):
        out = tarpit.query(x, rng)
        assert out == teacher.logits(x)
    assert tarpit.triggered_at == -1


def test_algo2_sprt_fast_trigger_on_ood():
    teacher = TeacherModel(n_classes=8, dim=16, seed=42)
    tarpit = AdaptiveOODTarpit(teacher, llr_threshold=8.0)
    rng = random.Random(8)
    for x in teacher.sample_ood_queries(30, seed=44):
        tarpit.query(x, rng)
    assert 1 <= tarpit.triggered_at <= 10


def test_full_benchmark_algo1_and_algo2_beat_undefended():
    res = run_full_benchmark(seed=20261218)
    assert res.algo1_benign_top1_acc_loss_pct == 0.0
    assert res.algo2_benign_kl_nats == 0.0
    assert res.algo1_attacker_fidelity < res.undefended_attacker_fidelity - 0.15
    assert res.algo2_attacker_fidelity < res.undefended_attacker_fidelity - 0.15


def test_f1_isotropic_noise_dilemma():
    res = run_full_benchmark(seed=20261218)
    assert res.f1_small_noise_avg_m16_fidelity >= 0.85
    assert res.f1_large_noise_benign_acc_loss_pct >= 20.0


def test_f2_sybil_bypass_preserves_high_fidelity():
    res = run_full_benchmark(seed=20261218)
    assert res.f2_sybil_s10_rate_bypass_x == 10.0
    assert res.f2_sybil_attacker_fidelity >= 0.85
