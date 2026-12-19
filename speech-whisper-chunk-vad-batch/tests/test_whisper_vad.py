"""Unit and parity tests for `speech-whisper-chunk-vad-batch`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    run_all_benchmarks,
    verify_zero_silence_exact_parity,
)


def test_zero_silence_exact_parity() -> None:
    p = verify_zero_silence_exact_parity(seed=42)
    assert p["alg1_recall"] == 1.0
    assert p["alg2_recall"] == 1.0
    assert p["alg1_flops_diff"] < 1e-12


def test_vad_binpack_beats_dynamic_chunk_and_baseline() -> None:
    for r in run_all_benchmarks():
        assert r["alg1"].flops_speedup >= 1.30
        assert r["alg2"].flops_speedup >= 1.45
        assert r["alg2"].flops_speedup > r["alg1"].flops_speedup


def test_hangover_preserves_speech_and_boundaries() -> None:
    for r in run_all_benchmarks():
        assert r["alg1"].speech_recall >= 0.99
        assert r["alg1"].boundary_recall >= 0.99
        assert r["alg2"].speech_recall >= 0.99
        assert r["alg2"].boundary_recall >= 0.99


def test_zero_silence_hallucinations() -> None:
    for r in run_all_benchmarks():
        assert r["alg1"].hallucination_windows == 0
        assert r["alg2"].hallucination_windows == 0


def test_zero_hangover_vad_falsified() -> None:
    for r in run_all_benchmarks():
        assert r["d2"].boundary_recall < 0.15


def test_unbucketed_30s_batching_falsified() -> None:
    for r in run_all_benchmarks():
        assert r["d3"].silent_waste_pct >= 70.0
        assert r["d3"].flops_speedup < r["alg2"].flops_speedup * 0.5
