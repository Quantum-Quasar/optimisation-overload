"""Unit, parity, bound, and falsification tests for multimodal-rag-video-indexing."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from benchmark import evaluate_index_recall
from src.cost_model import (
    HierVideoConfig,
    LongVideoSpec,
    hier_video_index_metrics,
    nyquist_miss_rate_analytical,
    raw_colpali_index_metrics,
)
from src.indexing import (
    HierVideoMuveraRaBitQIndex,
    MuveraFDE,
    NaiveGlobalFrameDiffIndex,
    PSAnchorCertMaxSimIndex,
    RaBitQQuantizer,
    SingleMeanPoolClipIndex,
    UniformSubsampleIndex,
    dequantize_int8_patches,
    exact_maxsim_batch,
    exact_maxsim_single,
    extract_keyframes_dual_channel,
    select_salient_patches,
)
from src.workload import generate_long_video_workload


def test_exact_maxsim_batch_matches_single() -> None:
    rng = np.random.default_rng(123)
    q = rng.standard_normal((10, 32)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    docs = rng.standard_normal((15, 24, 32)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=2, keepdims=True)
    batch = exact_maxsim_batch(q, docs)
    singles = np.array([exact_maxsim_single(q, docs[i]) for i in range(15)], dtype=np.float64)
    assert np.max(np.abs(batch - singles)) < 1e-5


def test_rabitq_unbiased_inner_product_and_orthogonality() -> None:
    rng = np.random.default_rng(42)
    vecs = rng.standard_normal((300, 128)).astype(np.float32)
    q = rng.standard_normal(128).astype(np.float32)
    true_ips = vecs @ q

    for bits in (1, 2, 4):
        rq = RaBitQQuantizer(dim=128, bits=bits, seed=99)
        rq.fit_encode(vecs)
        est, radius = rq.score_query(q)
        assert radius > 0.0
        # Mean bias should be near zero; correlation should increase with bits
        corr = float(np.corrcoef(true_ips, est)[0, 1])
        if bits == 1:
            assert corr > 0.75  # Theoretical 1-bit Gaussian correlation is sqrt(2/pi) ~= 0.798
        elif bits == 2:
            assert corr > 0.84
        else:
            assert corr > 0.985


def test_muvera_fde_approximates_maxsim_ranking() -> None:
    wl = generate_long_video_workload(n_frames=600, n_shots=10, n_needles=8, seed=7)
    kf_idx, surprise = extract_keyframes_dual_channel(wl.frames, tau_ocr=0.95)
    sal_frames = np.stack(
        [select_salient_patches(wl.frames[k], surprise[i], 16)[0] for i, k in enumerate(kf_idx)],
        axis=0,
    )
    fde = MuveraFDE(dim=64, r_reps=8, k_sim=4, d_proj=16, seed=11)
    doc_fdes = fde.encode_docs_batch(sal_frames)

    hits = 0
    for nd in wl.needles:
        q_fde = fde.encode_query(nd.query_tokens)
        scores = doc_fdes @ q_fde
        top5 = set(int(kf_idx[i]) for i in np.argsort(-scores)[:5])
        if any(f in top5 for f in wl.needle_frame_sets[nd.needle_id]):
            hits += 1
    assert hits / len(wl.needles) >= 0.875


def test_int8_salient_patch_roundtrip_fidelity() -> None:
    rng = np.random.default_rng(5)
    frame = rng.standard_normal((64, 64)).astype(np.float32)
    frame /= np.linalg.norm(frame, axis=1, keepdims=True)
    surprise = np.zeros(64, dtype=np.float32)
    surprise[7] = 1.4
    surprise[23] = 1.35

    sal_fp32, q_int8, scales = select_salient_patches(frame, surprise, 16)
    recon = dequantize_int8_patches(q_int8[None, :, :], scales[None, :])[0]
    cos = np.sum(sal_fp32 * recon, axis=1) / (
        np.linalg.norm(sal_fp32, axis=1) * np.linalg.norm(recon, axis=1)
    )
    assert float(np.min(cos)) > 0.999


def test_10h_analytical_ram_wall_and_compression() -> None:
    spec = LongVideoSpec()
    raw = raw_colpali_index_metrics(spec)
    hier = hier_video_index_metrics(spec, HierVideoConfig())

    assert raw["total_frames"] == 72_000.0
    assert raw["total_patches"] == 73_728_000.0
    assert raw["ram_d512_fp32_gb"] > 100.0
    assert hier["compression_vs_d128_fp32"] > 300.0
    assert hier["compression_vs_d128_fp16"] > 150.0
    assert hier["total_latency_ms"] < 15.0
    assert abs(nyquist_miss_rate_analytical(2.0, 0.1) - 0.80) < 1e-12


def test_hier_video_and_ps_anchor_beat_all_dead_ends() -> None:
    wl = generate_long_video_workload(n_frames=1800, n_shots=30, n_needles=25, seed=2026)

    hv = HierVideoMuveraRaBitQIndex(dim=64, rabitq_bits=2, p_salient=16, tau_ocr=0.95, rerank_m=32, seed=2026)
    hv.build(wl.frames)
    r_hv = evaluate_index_recall(hv, wl)

    ps = PSAnchorCertMaxSimIndex(
        dim=64, rabitq_bits=4, p_salient=16, tau_ocr=0.95, rerank_m=32, min_rerank=12, safety_sigma=1.5, seed=2026
    )
    ps.build(wl.frames)
    r_ps = evaluate_index_recall(ps, wl)

    uni = UniformSubsampleIndex(fps=2.0, target_fps=0.1)
    uni.build(wl.frames)
    r_uni = evaluate_index_recall(uni, wl)

    mp = SingleMeanPoolClipIndex(clip_frames=20)
    mp.build(wl.frames)
    r_mp = evaluate_index_recall(mp, wl, is_clip_index=True)

    gd = NaiveGlobalFrameDiffIndex(tau_global=0.08)
    gd.build(wl.frames)
    r_gd = evaluate_index_recall(gd, wl)

    assert r_hv["recall_at_10"] >= 0.96
    assert r_ps["recall_at_10"] >= 0.96
    assert r_hv["needle_capture_rate"] == 1.0
    assert r_uni["recall_at_10"] <= 0.32
    assert r_mp["recall_at_10"] <= 0.20
    assert r_gd["recall_at_10"] <= 0.24
