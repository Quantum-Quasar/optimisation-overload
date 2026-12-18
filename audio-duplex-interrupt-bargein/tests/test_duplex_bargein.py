"""Unit, DSP ERLE, Neyman-Pearson ROC, exact KV rollback parity, and dead-end tests."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from src.aec_dsp import (
    SAMPLE_RATE_HZ,
    HybridSubbandAEC,
    make_room_impulse_response,
    simulate_mic_capture,
    synthesize_voiced_speech,
)
from src.barge_classifier import (
    AECAcoustic120msVAD,
    Aggressive50msVAD,
    DualStreamBargeGuard,
    EnergyVADNoAEC,
    HalfDuplexTurnLocked,
    evaluate_classifier,
    generate_duplex_eval_suite,
)
from src.kv_ring_buffer import (
    ZeroCopyKVRingBuffer,
    causal_attention_step,
    verify_exact_kv_rollback_parity,
)
from src.benchmark import run_full_benchmark


def test_hybrid_aec_erle_and_double_talk_preservation() -> None:
    rng = np.random.default_rng(1234)
    n_samples = int(1.5 * SAMPLE_RATE_HZ)
    rir = make_room_impulse_response(rng, n_taps=192, erl_db=8.0, delay_samples=24)
    far_end = synthesize_voiced_speech(rng, n_samples, f0_hz=145.0, amplitude=0.40)

    near_end = np.zeros(n_samples, dtype=np.float64)
    dt0, dt1 = int(0.9 * SAMPLE_RATE_HZ), int(1.35 * SAMPLE_RATE_HZ)
    near_end[dt0:dt1] = synthesize_voiced_speech(rng, dt1 - dt0, f0_hz=215.0, amplitude=0.32)

    mic, echo = simulate_mic_capture(far_end, near_end, rir, rng)
    aec = HybridSubbandAEC()
    res = aec.process(far_end, mic, echo_ref_for_eval=echo, near_end_for_eval=near_end)

    assert res.erle_linear_db >= 20.0
    assert res.erle_total_db >= 30.0
    assert res.erle_total_db > res.erle_linear_db + 8.0
    assert res.near_end_preservation_db >= 4.0


def test_kv_ring_buffer_exact_rollback_and_eot_branch() -> None:
    tok_mismatches, max_err, leaked = verify_exact_kv_rollback_parity(seed=2026, n_trials=64)
    assert tok_mismatches == 0
    assert max_err < 1e-13
    assert leaked == 0


def test_kv_ring_soft_duck_zero_mutation() -> None:
    rng = np.random.default_rng(7)
    ring = ZeroCopyKVRingBuffer(max_seq_len=256, head_dim=32, ring_window=32)
    for i in range(10):
        ring.append_committed(i, rng.standard_normal(32), rng.standard_normal(32), (i + 1) * 80.0)
    for i in range(10, 14):
        ring.append_speculative_agent_token(i, rng.standard_normal(32), rng.standard_normal(32), (i + 1) * 80.0)

    K_before, V_before, ids_before = ring.active_kv()
    K_snap, V_snap, ids_snap = K_before.copy(), V_before.copy(), ids_before.copy()

    # Soft-duck -> unduck touches gain only; KV ring must remain bit-for-bit identical
    q = rng.standard_normal(32)
    out_before = causal_attention_step(q, K_snap, V_snap)
    K_after, V_after, ids_after = ring.active_kv()
    out_after = causal_attention_step(q, K_after, V_after)

    assert np.array_equal(ids_snap, ids_after)
    assert np.max(np.abs(out_before - out_after)) == 0.0


def test_kv_ring_overflow_guard() -> None:
    rng = np.random.default_rng(9)
    ring = ZeroCopyKVRingBuffer(max_seq_len=64, head_dim=16, ring_window=4)
    for i in range(4):
        ring.append_speculative_agent_token(i, rng.standard_normal(16), rng.standard_normal(16), (i + 1) * 80.0)
    with pytest.raises(AssertionError, match="Ring window capacity exceeded"):
        ring.append_speculative_agent_token(4, rng.standard_normal(16), rng.standard_normal(16), 400.0)


def test_neyman_pearson_bargeguard_bounds_and_dead_ends() -> None:
    events = generate_duplex_eval_suite(seed=2026, measured_erle_db=44.1)

    bg = evaluate_classifier(DualStreamBargeGuard(), events)
    assert bg["echo_fpr_pct"] <= 1.5
    assert bg["backchannel_fpr_pct"] <= 1.5
    assert bg["combined_fpr_pct"] < 2.0
    assert bg["interrupt_recall_pct"] >= 95.0
    assert bg["pause_truncation_pct"] < 5.0

    # Dead End #1: Energy VAD without AEC
    de1 = evaluate_classifier(EnergyVADNoAEC(), events)
    assert de1["echo_fpr_pct"] > 60.0

    # Dead End #2: Aggressive 50 ms VAD
    de2 = evaluate_classifier(Aggressive50msVAD(), events)
    assert de2["backchannel_fpr_pct"] > 50.0
    assert de2["pause_truncation_pct"] > 35.0

    # Strong Baseline (MIXED): AEC + 120 ms acoustic-only hangover
    mix = evaluate_classifier(AECAcoustic120msVAD(), events)
    assert mix["echo_fpr_pct"] <= 1.5
    assert mix["backchannel_fpr_pct"] > 50.0

    # Dead End #4: Half-duplex turn-locked
    de4 = evaluate_classifier(HalfDuplexTurnLocked(750.0), events)
    assert de4["interrupt_recall_pct"] == 0.0


def test_full_benchmark_determinism_and_slo() -> None:
    r1 = run_full_benchmark(seed=2026)
    r2 = run_full_benchmark(seed=2026)
    assert r1 == r2

    by_name = {m["name"]: m for m in r1["methods"]}
    assert by_name["dualstream_bargeguard_kvring"]["p95_response_ms"] < 180.0
    assert by_name["naive_full_prefill_rollback"]["p95_response_ms"] > 500.0
    assert by_name["half_duplex_turn_locked"]["p95_response_ms"] > 700.0
