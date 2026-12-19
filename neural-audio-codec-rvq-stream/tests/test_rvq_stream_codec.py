"""Unit and numerical-parity tests for `neural-audio-codec-rvq-stream/`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from rvq_stream_codec import (  # noqa: E402
    CausalConv1DStream,
    ResidualVectorQuantizer,
    StreamingCodecConfig,
    run_full_benchmark,
    verify_causal_streaming_equivalence,
)


def test_causal_conv_streaming_exact_parity():
    cfg = StreamingCodecConfig()
    res = verify_causal_streaming_equivalence(cfg, seed=77)
    assert res["stream_offline_max_abs_err"] < 1e-13
    assert res["codebook_index_mismatches"] == 0.0
    assert res["rvq_telescoping_max_err"] < 1e-13
    assert res["monotonic_distortion_violations"] == 0.0


def test_causal_conv_dilated_ring_buffer_parity():
    rng = np.random.default_rng(13)
    w = rng.standard_normal((4, 4, 5)) * 0.3
    x = rng.standard_normal((4, 160))
    conv = CausalConv1DStream(w, dilation=3)
    assert conv.pad == (5 - 1) * 3
    y_off = conv.offline_forward(x)
    conv.reset()
    chunks = [conv.stream_step(x[:, i : i + 16]) for i in range(0, 160, 16)]
    y_str = np.concatenate(chunks, axis=1)
    assert float(np.max(np.abs(y_off - y_str))) < 1e-13


def test_rvq_telescoping_and_monotonic_distortion():
    rvq = ResidualVectorQuantizer(num_stages=8, codebook_size=128, dim=4, seed=9)
    z = np.array([0.45, -0.32, 0.71, -0.18], dtype=np.float64)
    z_hat, idxs, res, stage_mse = rvq.quantize_frame(z)
    assert len(idxs) == 8
    assert float(np.max(np.abs((z_hat + res) - z))) < 1e-14
    for q in range(1, len(stage_mse)):
        assert stage_mse[q] <= stage_mse[q - 1] + 1e-15


def test_sub10ms_pareto_dominance_and_dead_ends():
    bench = run_full_benchmark(seed=42)
    dp = bench["CausalRVQ-DelayedParallel"]
    pa = bench["ParetoBitrate-RVQ-Allocator"]
    nc = bench["NonCausal-Lookahead-Codec"]
    fa = bench["Flattened-AR-Sequential-RVQ"]
    zd = bench["ZeroDelay-Independent-Parallel-RVQ"]

    assert dp["latency_ms"] == 9.0 and pa["latency_ms"] == 9.0
    assert pa["bitrate_kbps"] < dp["bitrate_kbps"]
    assert pa["bitrate_savings_pct"] > 30.0
    assert nc["latency_ms"] > 20.0
    assert fa["rtf"] > 1.0 and fa["latency_ms"] > 10.0
    assert dp["snr_db"] - zd["snr_db"] > 40.0


def test_determinism_repeated_runs():
    b1 = run_full_benchmark(seed=101)
    b2 = run_full_benchmark(seed=101)
    for k in b1:
        for mk, mv in b1[k].items():
            assert np.isclose(mv, b2[k][mk], rtol=0.0, atol=0.0)
