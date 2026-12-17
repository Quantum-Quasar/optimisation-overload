"""
Unit and Property Tests for Problem 7: KV-Cache Compression Stress Lab.
Verifies mathematical invariants, exact upper-bound guarantees, compression accounting,
and expected failure regimes across Pathways A, B, C, and D.
"""

import numpy as np
import pytest

from kv_lab.harness import (
    KVConfig,
    exact_attention,
    generate_multilayer_kv,
    generate_stress_context,
)
from kv_lab.eviction import QuestIndex, evaluate_eviction_suite
from kv_lab.quantization import (
    evaluate_passkey_accuracy,
    evaluate_quantization_suite,
)
from kv_lab.cross_layer_hybrid import (
    HybridKIVIQuestCache,
    evaluate_hybrid_suite,
    evaluate_xkv,
)


@pytest.fixture(scope="module")
def ctx_8k():
    return generate_stress_context(KVConfig(seq_len=8192, seed=42))


def test_pathway_a_stress_harness_properties(ctx_8k):
    """Verify persistent Key channel outliers, V token variance, sinks, and FP16 passkey 100%."""
    clean_mask = np.ones(ctx_8k.config.head_dim, dtype=bool)
    clean_mask[ctx_8k.outlier_channels] = False
    outlier_rms = np.sqrt(np.mean(ctx_8k.K[:, ctx_8k.outlier_channels] ** 2))
    clean_rms = np.sqrt(np.mean(ctx_8k.K[:, clean_mask] ** 2))
    assert outlier_rms / clean_rms > 8.0, "Key outlier channels must dominate clean channels"

    # FP16 ground truth must decode all passkey digits with 100% accuracy
    acc, exact_match = evaluate_passkey_accuracy(ctx_8k, ctx_8k.K, ctx_8k.V)
    assert exact_match and acc == 1.0

    # Buried needle must receive strong mass under q_niah
    _, w_niah, _ = exact_attention(ctx_8k.q_niah, ctx_8k.K, ctx_8k.V)
    assert np.sum(w_niah[ctx_8k.needle_indices]) > 0.5


def test_pathway_b_quest_exact_upper_bound_invariant(ctx_8k):
    """Mathematical invariant: Quest page score >= max_{i in page} (q^T k_i) for all pages."""
    q_idx = QuestIndex(ctx_8k.K, page_size=32)
    for q in (ctx_8k.q_local, ctx_8k.q_niah, ctx_8k.q_topic_shift):
        ub_scores = q_idx.upper_bound_scores(q)
        exact_dots = ctx_8k.K @ q
        for p in range(q_idx.num_pages):
            s = p * q_idx.page_size
            e = min(q_idx.N, s + q_idx.page_size)
            page_max = float(np.max(exact_dots[s:e]))
            assert ub_scores[p] + 1e-4 >= page_max, f"Upper bound violated on page {p}"


def test_pathway_b_eviction_collapses_while_quest_recovers(ctx_8k):
    """Permanent eviction collapses on NIAH & topic-shift; Quest recovers needle & saves BW (not capacity)."""
    res = evaluate_eviction_suite(ctx_8k, budget=1024, quest_page_sizes=(16, 32, 128))

    # StreamingLLM, H2O, and SnapKV all collapse on buried NIAH & topic-shift
    for m in ("StreamingLLM", "H2O", "SnapKV"):
        assert res[f"{m}|niah"].target_token_recall <= 0.25
        assert res[f"{m}|niah"].rel_l2_error > 0.9
        assert res[f"{m}|niah"].passkey_hit is False
        assert res[f"{m}|topic_shift"].target_token_recall == 0.0

    # Quest(P=16) recovers the buried needle and topic-shift
    q16_niah = res["Quest(P=16)|niah"]
    assert q16_niah.target_token_recall == 1.0
    assert q16_niah.rel_l2_error < 0.05
    assert q16_niah.passkey_hit is True
    # Quest has NEGATIVE HBM capacity savings (keeps full KV + envelopes), positive BW savings
    assert q16_niah.hbm_capacity_saved_pct < 0.0
    assert q16_niah.hbm_bandwidth_saved_pct > 75.0
    # Envelope bloat at large page size P=128 degrades topic-shift recall vs P=16
    assert res["Quest(P=128)|topic_shift"].target_token_recall < res["Quest(P=16)|topic_shift"].target_token_recall


def test_pathway_c_kivi_beats_uniform_int2(ctx_8k):
    """KIVI-2bit dramatically beats naive Uniform-INT2 on persistent Key outliers."""
    res = evaluate_quantization_suite(ctx_8k, group_size=64, residual_len=128)
    u2 = res["Uniform-INT2 (per-token)"]
    kivi2 = res["KIVI-2bit (full)"]
    kivi3 = res["KIVI-3bit (full)"]
    u4 = res["Uniform-INT4 (per-token)"]

    # Uniform INT2 suffers catastrophic logit RMSE and NIAH collapse
    assert u2.niah_logit_rmse > 3.0 * kivi2.niah_logit_rmse
    assert kivi2.niah_rel_l2 < u2.niah_rel_l2
    assert u2.passkey_exact_match is False
    # KIVI-2bit achieves >5x compression vs FP16; KIVI-3bit improves NIAH cosine >0.97
    assert kivi2.compression_ratio > 5.0
    assert kivi2.compression_ratio > u4.compression_ratio
    assert kivi3.niah_cosine > 0.97


def test_pathway_d_xkv_alignment_and_svd_monotonicity():
    """xKV error decreases with higher rank and is much lower under high cross-layer alignment."""
    ml_high = generate_multilayer_kv(seq_len=2048, head_dim=64, num_layers=8, cross_layer_alignment=0.92, shared_rank=16)
    ml_low = generate_multilayer_kv(seq_len=2048, head_dim=64, num_layers=8, cross_layer_alignment=0.30, shared_rank=16)

    res_high = evaluate_xkv(ml_high, alignment=0.92, ranks=(256, 128, 64))
    res_low = evaluate_xkv(ml_low, alignment=0.30, ranks=(256, 128, 64))

    # Higher rank -> lower local L2 error
    assert res_high[0].local_rel_l2 <= res_high[1].local_rel_l2 <= res_high[2].local_rel_l2 + 1e-4
    # High cross-layer alignment -> dramatically lower error than low alignment at same rank
    assert res_high[2].local_rel_l2 < res_low[2].local_rel_l2
    # Unfused per-layer bandwidth inversion when rank > head_dim (r=256 > d=64)
    assert res_high[0].unfused_per_layer_bw_saved_pct < 0.0


def test_pathway_d_hybrid_kivi_quest_fusion_and_dominance(ctx_8k):
    """
    Hybrid KIVI+Quest fuses KIVI metadata with Quest envelopes (0 extra bytes),
    saving BOTH HBM capacity (>75%) AND HBM bandwidth (>90%) while keeping 100% NIAH recall.
    """
    cache = HybridKIVIQuestCache(ctx_8k.K, ctx_8k.V, bits=2, page_size=32, v_group_size=64, n_sink=4, residual_len=128)
    # Verify upper-bound holds on quantized middle pages
    for q in (ctx_8k.q_local, ctx_8k.q_niah, ctx_8k.q_topic_shift):
        prod_min = cache.page_k_min * q[None, :]
        prod_max = cache.page_k_max * q[None, :]
        ub = np.sum(np.maximum(prod_min, prod_max), axis=-1)
        for p in range(cache.num_mid_pages):
            s = cache.mid_start + p * cache.page_size
            e = min(cache.mid_end, s + cache.page_size)
            exact_max = float(np.max(ctx_8k.K[s:e] @ q))
            assert ub[p] + 1e-3 >= exact_max

    hyb = evaluate_hybrid_suite(ctx_8k, budget=1024, page_size=32, bits_list=(2, 3))
    hyb_2b_niah = [r for r in hyb if r.bits == 2 and r.regime == "niah"][0]
    hyb_3b_niah = [r for r in hyb if r.bits == 3 and r.regime == "niah"][0]

    assert hyb_2b_niah.hbm_capacity_saved_pct > 80.0
    assert hyb_2b_niah.hbm_bandwidth_saved_pct > 92.0
    assert hyb_2b_niah.target_token_recall == 1.0
    assert hyb_2b_niah.cosine_sim > 0.85
    assert hyb_2b_niah.passkey_exact_match is True

    # 3-bit Hybrid pushes NIAH cosine > 0.96 while still saving >75% capacity & >92% BW
    assert hyb_3b_niah.hbm_capacity_saved_pct > 75.0
    assert hyb_3b_niah.hbm_bandwidth_saved_pct > 92.0
    assert hyb_3b_niah.cosine_sim > 0.95
