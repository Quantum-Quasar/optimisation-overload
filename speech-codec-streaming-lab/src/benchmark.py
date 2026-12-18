"""Master reproducible benchmark for speech-codec-streaming-lab.

Runs:
  1. Multi-Stage RVQ & Split Semantic-Acoustic Codec benchmark across 3 regimes:
     (a) clean_speech, (b) rapid_transients, (c) multispeaker_nonspeech
  2. Exact LLM KV-Cache Growth & Decode-Step RTF Stress Test across
     f in {12.5, 25, 50, 75} Hz and Q in {1, 4, 8, 12}
  3. Full-Duplex End-to-End Mouth-to-Ear Latency & Jitter Budget Simulation
     against the 200-300 ms conversational turn-taking SLO.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from .duplex_simulator import default_duplex_profiles, simulate_duplex_pipeline
from .kv_budget import HardwareSpec, compute_kv_budget_row, run_kv_budget_sweep
from .rvq_codec import CausalRVQCodec, default_codec_suite
from .signals import (
    generate_clean_speech,
    generate_multispeaker_nonspeech,
    generate_rapid_transients,
)


def run_all_benchmarks(seed: int = 2026) -> dict:
    """Execute all 3 benchmark suites deterministically and return structured results."""
    t0 = time.perf_counter()

    # 1. Synthetic 24 kHz datasets (train on clean speech, eval on 3 regimes)
    train_speech = generate_clean_speech(duration_s=16.0, seed=seed)
    eval_datasets = [
        generate_clean_speech(duration_s=6.0, seed=seed + 10),
        generate_rapid_transients(duration_s=6.0, seed=seed + 20),
        generate_multispeaker_nonspeech(duration_s=6.0, seed=seed + 30),
    ]

    codec_results = []
    for cfg in default_codec_suite():
        codec = CausalRVQCodec(cfg, seed=seed).fit(train_speech)
        for ds in eval_datasets:
            res = codec.evaluate(ds)
            codec_results.append(asdict(res))

    # 2. KV-cache & decode-step budget sweep
    hw = HardwareSpec()
    kv_rows = [asdict(r) for r in run_kv_budget_sweep(hw=hw)]
    # Also include 75 Hz x 9 (EnCodec/DAC-9) explicitly
    kv_75_q9_flat = asdict(compute_kv_budget_row(75.0, 9, "flattened_ar", hw=hw))
    kv_75_q9_depth = asdict(compute_kv_budget_row(75.0, 9, "moshi_temporal_depth", hw=hw))

    # 3. Full-duplex mouth-to-ear latency & jitter simulator
    duplex_results = []
    for prof in default_duplex_profiles():
        res = simulate_duplex_pipeline(prof, hw=hw, n_packets=2000, seed=seed)
        duplex_results.append(asdict(res))

    elapsed_s = time.perf_counter() - t0
    return {
        "seed": seed,
        "elapsed_s": round(elapsed_s, 3),
        "hardware_spec": asdict(hw),
        "codec_results": codec_results,
        "kv_budget_sweep": kv_rows,
        "kv_75hz_q9_flattened": kv_75_q9_flat,
        "kv_75hz_q9_depth": kv_75_q9_depth,
        "duplex_results": duplex_results,
    }


def print_summary(data: dict) -> None:
    """Pretty-print benchmark tables to stdout."""
    print(f"=== Speech Codec & Full-Duplex Streaming Lab (elapsed: {data['elapsed_s']:.2f}s) ===\n")

    print("1. RVQ CODEC RECONSTRUCTION & SEMANTIC PROBE BENCHMARK (24 kHz)")
    header = (
        f"{'Codec':<36} {'Regime':<22} {'Hz':>5} {'Q':>2} {'kbps':>5} {'tok/s':>5} "
        f"{'SI-SDR':>7} {'MelLSD':>7} {'Util%':>6} {'Perp%':>6} {'RVQ1Acc':>7} {'Coh':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in data["codec_results"]:
        print(
            f"{r['codec_name']:<36} {r['regime']:<22} {r['frame_rate_hz']:>5.1f} "
            f"{r['num_codebooks']:>2d} {r['nominal_bitrate_kbps']:>5.2f} {r['token_rate_hz']:>5.0f} "
            f"{r['si_sdr_db']:>7.2f} {r['mel_lsd_db']:>7.2f} {r['codebook_util_pct']:>6.1f} "
            f"{r['codebook_perplexity_pct']:>6.1f} {r['rvq1_phoneme_acc_pct']:>7.1f} "
            f"{r['inter_codebook_coherence']:>6.3f}"
        )

    print("\n2. KEY LLM KV-CACHE & DECODE-STEP BUDGET (7B GQA BF16, 128 KiB/tok, H100)")
    kheader = (
        f"{'Arch':<21} {'Hz':>5} {'Q':>2} {'Temp/s':>6} {'Tok/min':>8} "
        f"{'KV MiB/m':>9} {'32K min':>8} {'RTF B1':>7} {'RTF B4':>7}"
    )
    print(kheader)
    print("-" * len(kheader))
    all_kv = data["kv_budget_sweep"] + [data["kv_75hz_q9_flattened"], data["kv_75hz_q9_depth"]]
    for r in all_kv:
        if r["num_codebooks"] in (1, 8, 9, 12) and r["frame_rate_hz"] in (12.5, 25.0, 50.0, 75.0):
            print(
                f"{r['architecture']:<21} {r['frame_rate_hz']:>5.1f} {r['num_codebooks']:>2d} "
                f"{r['temporal_steps_per_sec']:>6.1f} {r['kv_tokens_per_min']:>8.0f} "
                f"{r['kv_mib_per_min']:>9.2f} {r['max_audio_min_32k_ctx']:>8.2f} "
                f"{r['rtf_b1']:>7.3f} {r['rtf_b4']:>7.3f}"
            )

    print("\n3. FULL-DUPLEX MOUTH-TO-EAR LATENCY & JITTER SLO (200-300 ms Target)")
    dheader = (
        f"{'Profile':<42} {'Stride':>6} {'Look':>5} {'Delay':>6} {'LLM':>6} "
        f"{'JB95':>5} {'RTF':>6} {'p50':>7} {'p95':>7} {'SLO300':>6}"
    )
    print(dheader)
    print("-" * len(dheader))
    for r in data["duplex_results"]:
        slo_str = "PASS" if r["passes_300ms_slo_p95"] else "FAIL"
        print(
            f"{r['profile_name']:<42} {r['frame_stride_ms']:>6.1f} {r['lookahead_total_ms']:>5.1f} "
            f"{r['delay_pattern_ms']:>6.1f} {r['llm_compute_per_frame_ms']:>6.2f} "
            f"{r['jitter_buffer_ms']:>5.1f} {r['rtf']:>6.3f} {r['m2e_p50_ms']:>7.1f} "
            f"{r['m2e_p95_ms']:>7.1f} {slo_str:>6}"
        )


def main() -> None:
    data = run_all_benchmarks(seed=2026)
    print_summary(data)
    out_path = Path(__file__).resolve().parent.parent / "results.json"
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
