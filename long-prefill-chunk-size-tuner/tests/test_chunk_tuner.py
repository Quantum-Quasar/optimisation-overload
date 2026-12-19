"""Unit and invariant tests for Lab 5: long-prefill-chunk-size-tuner."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    ChunkHWConfig,
    closed_form_quad_chunk,
    ridge_pinned_slack_chunk,
    run_benchmark,
    step_latency_ms,
)


def test_exact_token_conservation_all_tuners():
    res = run_benchmark(seed=42)
    for m in res.values():
        assert m.token_conservation_exact


def test_closed_form_tapers_with_prefix_and_respects_slo():
    cfg = ChunkHWConfig()
    prefixes = [0, 4096, 8192, 16384, 24576]
    chunks = [closed_form_quad_chunk(p, cfg.decode_batch, cfg) for p in prefixes]
    for i in range(len(chunks) - 1):
        assert chunks[i] >= chunks[i + 1]
    assert chunks[0] > chunks[-1]
    for p, c in zip(prefixes, chunks):
        assert step_latency_ms(c, p, cfg.decode_batch, cfg) <= cfg.itl_slo_ms


def test_ridge_pinned_tuner_respects_slo_across_prefixes():
    cfg = ChunkHWConfig()
    for p in (0, 6000, 12000, 20000):
        c = ridge_pinned_slack_chunk(p, cfg.decode_batch, cfg)
        assert step_latency_ms(c, p, cfg.decode_batch, cfg) <= cfg.itl_slo_ms


def test_novel_tuners_dominate_tiny_and_large_baselines():
    res = run_benchmark(seed=42)
    quad = res["ClosedForm-PrefixAware-QuadTuner"]
    ridge = res["RidgePinned-SlackAware-Tuner"]
    assert quad.itl_slo_violation_pct == 0.0
    assert ridge.itl_slo_violation_pct == 0.0
    assert quad.mean_prefill_ttft_ms < res["Fixed-Tiny-Chunk-128"].mean_prefill_ttft_ms / 3.5
    assert quad.itl_jitter_std_ms < res["Fixed-Large-Chunk-2048"].itl_jitter_std_ms / 4.0


def test_falsified_baselines_fail_gates():
    res = run_benchmark(seed=42)
    assert res["Fixed-Large-Chunk-2048"].itl_slo_violation_pct > 90.0
    assert res["Fixed-Tiny-Chunk-128"].mean_tc_utilization_pct < 30.0
    assert res["NonChunked-Atomic-Prefill"].p99_itl_ms > 900.0


def test_deterministic_replay():
    r1 = run_benchmark(seed=42)
    r2 = run_benchmark(seed=42)
    assert r1["ClosedForm-PrefixAware-QuadTuner"].mean_prefill_ttft_ms == r2["ClosedForm-PrefixAware-QuadTuner"].mean_prefill_ttft_ms
