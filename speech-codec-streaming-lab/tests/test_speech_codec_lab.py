"""Deterministic verification test suite for speech-codec-streaming-lab."""

from __future__ import annotations

import pytest

from src.benchmark import run_all_benchmarks
from src.duplex_simulator import DuplexProfile, simulate_duplex_pipeline
from src.kv_budget import HardwareSpec, compute_kv_budget_row
from src.rvq_codec import exact_dct_roundtrip_check
from src.signals import generate_clean_speech


@pytest.fixture(scope="module")
def bench_data() -> dict:
    return run_all_benchmarks(seed=2026)


def _find_codec(data: dict, name: str, regime: str) -> dict:
    for r in data["codec_results"]:
        if r["codec_name"] == name and r["regime"] == regime:
            return r
    raise KeyError(f"Missing codec result: {name} / {regime}")


def _find_duplex(data: dict, name: str) -> dict:
    for r in data["duplex_results"]:
        if r["profile_name"] == name:
            return r
    raise KeyError(f"Missing duplex result: {name}")


def test_exact_causal_dct_roundtrip_parity() -> None:
    """Unquantized causal frame DCT-II -> IDCT-II must be numerically exact."""
    ds = generate_clean_speech(duration_s=1.0, seed=2026)
    for stride in (1920, 960, 480, 320):
        si_sdr, mel_lsd = exact_dct_roundtrip_check(ds.waveform, stride)
        assert si_sdr > 100.0, f"Expected >100 dB SI-SDR at stride={stride}, got {si_sdr}"
        assert mel_lsd < 1e-6, f"Expected <1e-6 dB Mel-LSD at stride={stride}, got {mel_lsd}"


def test_deterministic_reproducibility(bench_data: dict) -> None:
    """Re-running the duplex simulator with the same seed yields bit-identical metrics."""
    prof = DuplexProfile(
        name="det_check",
        frame_rate_hz=12.5,
        num_codebooks=8,
        decoding_mode="depth_tau1",
    )
    r1 = simulate_duplex_pipeline(prof, n_packets=1000, seed=42)
    r2 = simulate_duplex_pipeline(prof, n_packets=1000, seed=42)
    assert r1.m2e_p95_ms == r2.m2e_p95_ms
    assert r1.jitter_buffer_ms == r2.jitter_buffer_ms
    assert bench_data["elapsed_s"] < 15.0


def test_mimi_split_semantic_rvq1_separability(bench_data: dict) -> None:
    """Mimi split semantic-acoustic RVQ-1 achieves high phoneme separability vs acoustic-only."""
    mimi = _find_codec(bench_data, "mimi_12.5hz_q8_split", "clean_speech")
    dac = _find_codec(bench_data, "dac_50hz_q8", "clean_speech")
    enc = _find_codec(bench_data, "encodec_dac_75hz_q9", "clean_speech")
    assert mimi["rvq1_phoneme_acc_pct"] >= 85.0
    assert mimi["rvq1_phoneme_acc_pct"] > dac["rvq1_phoneme_acc_pct"] + 40.0
    assert mimi["rvq1_phoneme_acc_pct"] > enc["rvq1_phoneme_acc_pct"] + 40.0
    assert mimi["nominal_bitrate_kbps"] == pytest.approx(1.10, abs=1e-6)
    assert mimi["token_rate_hz"] == pytest.approx(100.0, abs=1e-6)


def test_dead_end_dropping_semantic_distillation_causes_collapse(bench_data: dict) -> None:
    """Dropping semantic distillation & EMA reset collapses utilization and RVQ-1 accuracy."""
    mimi = _find_codec(bench_data, "mimi_12.5hz_q8_split", "clean_speech")
    collapsed = _find_codec(bench_data, "mimi_12.5hz_q8_no_distill_collapse", "clean_speech")
    assert collapsed["codebook_util_pct"] < 25.0
    assert mimi["codebook_util_pct"] - collapsed["codebook_util_pct"] > 35.0
    assert collapsed["rvq1_phoneme_acc_pct"] < 30.0
    assert collapsed["si_sdr_db"] < mimi["si_sdr_db"] - 1.5


def test_dead_end_zero_delay_parallel_loses_coherence(bench_data: dict) -> None:
    """Zero-delay parallel codebook prediction without Depth Transformer degrades SI-SDR & coherence."""
    depth = _find_codec(bench_data, "mimi_12.5hz_q8_split", "clean_speech")
    parallel = _find_codec(bench_data, "mimi_12.5hz_q8_parallel_no_depth", "clean_speech")
    assert parallel["inter_codebook_coherence"] < depth["inter_codebook_coherence"] - 0.05
    assert parallel["si_sdr_db"] < depth["si_sdr_db"] - 1.0
    assert parallel["mel_lsd_db"] > depth["mel_lsd_db"] + 0.5


def test_rate_distortion_and_sub1kbps_nonspeech_degradation(bench_data: dict) -> None:
    """Sub-1 kbps low-frame-rate RVQ degrades sharply on non-speech/transients vs high-rate DAC/EnCodec."""
    mimi_q8_clean = _find_codec(bench_data, "mimi_12.5hz_q8_split", "clean_speech")
    mimi_q4_non = _find_codec(bench_data, "mimi_12.5hz_q4_sub1kbps", "multispeaker_nonspeech")
    mimi_q4_trans = _find_codec(bench_data, "mimi_12.5hz_q4_sub1kbps", "rapid_transients")
    enc_75_clean = _find_codec(bench_data, "encodec_dac_75hz_q9", "clean_speech")
    enc_75_non = _find_codec(bench_data, "encodec_dac_75hz_q9", "multispeaker_nonspeech")

    assert enc_75_clean["si_sdr_db"] > mimi_q8_clean["si_sdr_db"] + 5.0
    assert mimi_q4_non["si_sdr_db"] < mimi_q8_clean["si_sdr_db"] - 10.0
    assert mimi_q4_trans["si_sdr_db"] < mimi_q8_clean["si_sdr_db"] - 6.0
    assert enc_75_non["si_sdr_db"] > mimi_q4_non["si_sdr_db"] + 15.0


def test_exact_kv_cache_and_rtf_scaling() -> None:
    """Verify exact closed-form KV-cache ratios and RTF boundaries on 7B GQA H100."""
    hw = HardwareSpec()
    assert hw.kv_bytes_per_token == 131072  # Exact 128 KiB/token

    mimi_depth = compute_kv_budget_row(12.5, 8, "moshi_temporal_depth", hw=hw)
    mimi_flat = compute_kv_budget_row(12.5, 8, "flattened_ar", hw=hw)
    enc75_flat = compute_kv_budget_row(75.0, 9, "flattened_ar", hw=hw)
    dac50_flat = compute_kv_budget_row(50.0, 8, "flattened_ar", hw=hw)

    # Exact integer compression ratios
    assert mimi_flat.kv_mib_per_min / mimi_depth.kv_mib_per_min == pytest.approx(8.0, rel=1e-9)
    assert enc75_flat.kv_mib_per_min / mimi_depth.kv_mib_per_min == pytest.approx(54.0, rel=1e-9)
    assert dac50_flat.kv_mib_per_min / mimi_depth.kv_mib_per_min == pytest.approx(32.0, rel=1e-9)

    # Exact KV MiB/min values
    assert mimi_depth.kv_mib_per_min == pytest.approx(93.75, abs=1e-6)
    assert enc75_flat.kv_mib_per_min == pytest.approx(5062.50, abs=1e-6)

    # Real-time feasibility boundaries
    assert mimi_depth.realtime_feasible_b1 and mimi_depth.realtime_feasible_b4
    assert not enc75_flat.realtime_feasible_b1
    assert not dac50_flat.realtime_feasible_b1


def test_full_duplex_slo_pass_and_dead_end_failures(bench_data: dict) -> None:
    """Verify which duplex pipelines meet vs blow past the 200-300 ms turn-taking SLO."""
    mimi_tau0 = _find_duplex(bench_data, "mimi_12.5hz_q8_depth_tau0_causal")
    mimi_tau1 = _find_duplex(bench_data, "mimi_12.5hz_q8_depth_tau1_causal")
    hybrid_25 = _find_duplex(bench_data, "hybrid_25hz_q8_depth_tau0_causal")

    assert mimi_tau0["passes_300ms_slo_p95"] and mimi_tau0["passes_200ms_stretch_p50"]
    assert mimi_tau1["passes_300ms_slo_p95"]
    assert hybrid_25["passes_300ms_slo_p95"] and hybrid_25["passes_200ms_stretch_p50"]

    # Dead ends that blow past the 300 ms SLO
    enc75_flat = _find_duplex(bench_data, "encodec_dac_75hz_q9_flattened_ar")
    dac50_flat = _find_duplex(bench_data, "dac_50hz_q8_flattened_ar")
    noncausal = _find_duplex(bench_data, "mimi_12.5hz_q8_noncausal_lookahead_160ms")
    musicgen = _find_duplex(bench_data, "mimi_12.5hz_q8_musicgen_linear_delay")

    for bad in (enc75_flat, dac50_flat, noncausal, musicgen):
        assert not bad["passes_300ms_slo_p95"], f"Expected {bad['profile_name']} to fail 300 ms SLO"
        assert bad["m2e_p95_ms"] > 350.0
    assert enc75_flat["rtf"] > 3.5
    assert musicgen["delay_pattern_ms"] == pytest.approx(560.0, abs=1e-6)
