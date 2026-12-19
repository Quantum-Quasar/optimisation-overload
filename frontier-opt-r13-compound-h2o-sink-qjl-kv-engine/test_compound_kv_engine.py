"""
frontier-opt-r13-compound-h2o-sink-qjl-kv-engine/test_compound_kv_engine.py
Unit tests covering 3-tier disjointness, sink permanence, RoPE position bounding,
H2O heavy-hitter retention, QJL 1-bit unbiasedness & bit-packing, and compounded
compression ratio (>30x-60x) + attention fidelity (>0.95 cosine sim).
"""

import numpy as np
import pytest

from sim import (
    CompoundKVEngine,
    QJLProjector,
    apply_rope_single,
    run_benchmark,
    synthesize_long_context_head,
    verify_qjl_unbiasedness,
)


def test_tier_disjointness_and_zero_duplicates():
    K, V, _, _, h2o_scores = synthesize_long_context_head(seq_len=1024, head_dim=128, seed=11)
    engine = CompoundKVEngine(s_sink=4, b_hh=64, b_rec=32, head_dim=128, seed=99)
    engine.ingest(K, V, h2o_scores)
    assert engine.check_disjoint_tiers()
    all_idx = np.concatenate([engine.sink_idx, engine.hh_idx, engine.rec_idx])
    assert len(all_idx) == len(set(all_idx.tolist())) == 4 + 64 + 32


def test_sink_permanence_across_long_context():
    for T in (512, 2048, 4096):
        K, V, _, _, h2o_scores = synthesize_long_context_head(seq_len=T, head_dim=128, s_sink=4, seed=13)
        engine = CompoundKVEngine(s_sink=4, b_hh=64, b_rec=60, head_dim=128, seed=21)
        engine.ingest(K, V, h2o_scores)
        assert engine.sink_idx.tolist() == [0, 1, 2, 3]
        assert np.array_equal(engine.K_sink, K[:4])


def test_rope_cache_position_bounding_o1():
    K, V, _, _, h2o_scores = synthesize_long_context_head(seq_len=4096, head_dim=128, seed=17)
    engine = CompoundKVEngine(s_sink=4, b_hh=128, b_rec=60, head_dim=128, seed=23)
    engine.ingest(K, V, h2o_scores)
    assert int(engine.rope_cache_positions.max()) == 4 + 128 + 60 - 1
    assert int(engine.rope_cache_positions.max()) < 256  # strictly bounded despite T=4096
    # Verify RoPE norm preservation on bounded positions
    v = np.ones(128, dtype=np.float64)
    v_rot = apply_rope_single(v, int(engine.rope_cache_positions[-1]))
    assert abs(np.linalg.norm(v_rot) - np.linalg.norm(v)) < 1e-12


def test_h2o_heavy_hitter_retention_recall():
    K, V, _, true_hh, h2o_scores = synthesize_long_context_head(
        seq_len=2048, head_dim=128, s_sink=4, n_true_hh=32, b_rec=60, seed=31
    )
    engine = CompoundKVEngine(s_sink=4, b_hh=64, b_rec=60, head_dim=128, seed=33)
    engine.ingest(K, V, h2o_scores)
    retained = set(engine.hh_idx.tolist())
    hits = sum(1 for idx in true_hh if idx in retained)
    recall = hits / len(true_hh)
    assert recall >= 0.90, f"Expected >=90% H2O heavy-hitter recall, got {recall:.2%}"


def test_qjl_1bit_bit_packing_exact_size():
    qjl = QJLProjector(d=128, seed=55)
    rng = np.random.default_rng(56)
    keys = rng.standard_normal((128, 128))
    packed = qjl.quantize_keys(keys, use_residual=True)
    # 128 bits = 16 uint8 bytes per key + 16 bits FP16 norm -> 144 bits/key
    assert packed.packed_bits.dtype == np.uint8
    assert packed.packed_bits.shape == (128, 16)
    assert packed.norms_fp16.dtype == np.float16
    assert packed.per_key_bits == 128 + 16
    assert packed.total_key_bits == 128 * (128 + 16)


def test_qjl_unbiased_inner_product_vs_biased_naive():
    mean_err, _, naive_bias = verify_qjl_unbiasedness(d=128, n_trials=4000, seed=77)
    assert abs(mean_err) < 0.02, f"QJL estimator bias too large: {mean_err}"
    assert naive_bias > 5.0 * abs(mean_err), f"Expected naive 1-bit to be much more biased than QJL"


def test_compounded_memory_collapse_matches_exact_formula():
    K, V, _, _, h2o_scores = synthesize_long_context_head(seq_len=4096, head_dim=128, seed=42)
    engine = CompoundKVEngine(s_sink=4, b_hh=128, b_rec=60, head_dim=128, seed=142)
    engine.ingest(K, V, h2o_scores)
    expected_bits = (4 + 60) * 16 * 128 + 128 * (128 + 16)
    assert engine.key_memory_bits == expected_bits
    ratio = (4096 * 16 * 128) / engine.key_memory_bits
    assert ratio > 50.0, f"Expected >50x compression at T=4096, got {ratio:.2f}x"


def test_o1_memory_invariance_across_sequence_lengths():
    mems = []
    for T in (1024, 2048, 4096):
        K, V, _, _, h2o_scores = synthesize_long_context_head(seq_len=T, head_dim=128, seed=61)
        engine = CompoundKVEngine(s_sink=4, b_hh=128, b_rec=60, head_dim=128, seed=62)
        engine.ingest(K, V, h2o_scores)
        mems.append(engine.key_memory_bits)
    assert mems[0] == mems[1] == mems[2], f"Memory grew with T: {mems}"


def test_compound_engine_beats_sliding_window_with_high_fidelity():
    summary = run_benchmark(seq_len=4096, head_dim=128, s_sink=4, b_hh=128, b_rec=60, seed=42)
    by_name = {m.name: m for m in summary.methods}
    win = by_name["Sliding-Window Only"]
    comp = by_name["Compound Sink+H2O+QJL-1bit"]
    assert comp.compression_x > 30.0
    assert comp.mean_cosine_sim > 0.95, f"Compound cosine sim too low: {comp.mean_cosine_sim:.5f}"
    assert comp.mean_cosine_sim > win.mean_cosine_sim + 0.15, (
        f"Expected Compound ({comp.mean_cosine_sim:.4f}) to crush Sliding-Window ({win.mean_cosine_sim:.4f})"
    )
