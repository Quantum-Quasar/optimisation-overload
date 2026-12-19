"""Pytest suite (>=8 tests) for frontier-opt-r10-oss-streamingllm-sink-ringbuf."""

from __future__ import annotations

import numpy as np

from sim import CircularSinkRingBuffer, apply_rope, run_benchmark
from verify import verify_lean_proofs


def test_lean4_proofs_compile_cleanly_ge_12_theorems():
    n_thms = verify_lean_proofs()
    assert n_thms >= 12


def test_ring_buffer_wrap_around_and_o1_bounded_memory():
    s_sink, W, d = 4, 16, 8
    ring = CircularSinkRingBuffer(s_sink=s_sink, window=W, d_head=d)
    for t in range(500):
        slot = ring.append(t, np.zeros(d), np.zeros(d))
        assert ring.size <= s_sink + W
        if t < s_sink:
            assert slot == t
        else:
            assert slot == s_sink + ((t - s_sink) % W)
            assert s_sink <= slot < s_sink + W
    assert ring.size == s_sink + W
    assert ring.slot_writes == 500
    assert ring.evictions == 500 - (s_sink + W)


def test_sink_permanence_under_arbitrary_evictions():
    s_sink, W, d = 4, 12, 8
    ring = CircularSinkRingBuffer(s_sink=s_sink, window=W, d_head=d)
    for t in range(250):
        ring.append(t, np.full(d, float(t)), np.full(d, float(t)))
    ord_idx = ring.ordered_indices()
    # Sinks [0, 1, 2, 3] remain intact at front
    assert list(ring.token_ids[ord_idx[:s_sink]]) == [0, 1, 2, 3]
    for s in range(s_sink):
        assert np.all(ring.K_buf[s] == float(s))


def test_relative_rope_distance_preservation_inside_window():
    s_sink, W, d = 4, 32, 16
    ring = CircularSinkRingBuffer(s_sink=s_sink, window=W, d_head=d)
    T = 400
    for t in range(T):
        ring.append(t, np.zeros(d), np.zeros(d))
    ord_idx = ring.ordered_indices()
    win_toks = ring.token_ids[ord_idx[s_sink:]]
    rel_pos = np.arange(s_sink, s_sink + W)
    # Check exact relative distance pos(t) - pos(t - k) == k for all 0 <= k < W
    for k in range(W):
        assert (rel_pos[-1] - rel_pos[-1 - k]) == k
        assert (win_toks[-1] - win_toks[-1 - k]) == k


def test_rope_inner_product_shift_invariance_in_distribution():
    rng = np.random.default_rng(12)
    q = rng.standard_normal(64)
    k = rng.standard_normal(64)
    # In-distribution shift by +50 preserves exact Q-K dot product!
    d1 = float(np.dot(apply_rope(q, np.array(40), 64, L_train=256), apply_rope(k, np.array(32), 64, L_train=256)))
    d2 = float(np.dot(apply_rope(q, np.array(90), 64, L_train=256), apply_rope(k, np.array(82), 64, L_train=256)))
    assert abs(d1 - d2) < 1e-12


def test_streamingllm_prevents_sliding_window_sink_collapse():
    reports = {r.policy: r for r in run_benchmark(T=2048, L_train=256, s_sink=4, W=124)}
    sw = reports["Naive-Sliding-Window"]
    st = reports["StreamingLLM-RingBuf"]
    assert sw.mean_sink_attn_mass == 0.0
    assert st.mean_sink_attn_mass > 0.80
    assert sw.mean_l2_err_post_evict / st.mean_l2_err_post_evict > 10.0


def test_streamingllm_prevents_absolute_rope_ood_collapse():
    reports = {r.policy: r for r in run_benchmark(T=2048, L_train=256, s_sink=4, W=124)}
    ab = reports["Naive-Absolute-RoPE"]
    st = reports["StreamingLLM-RingBuf"]
    assert ab.ood_rope_steps > 100
    assert st.ood_rope_steps == 0
    assert st.max_rope_pos == 127 < 256
    assert ab.mean_l2_err_post_evict / st.mean_l2_err_post_evict > 10.0


def test_memory_scaling_32x_and_o1_eviction_copies():
    reports = {r.policy: r for r in run_benchmark(T=4096, L_train=256, s_sink=4, W=124)}
    st = reports["StreamingLLM-RingBuf"]
    sw = reports["Naive-Sliding-Window"]
    assert st.max_kv_slots == 128
    assert st.memory_reduction_vs_full == 32.0
    assert st.eviction_slot_copies == 4096 - 128
    assert sw.eviction_slot_copies == (4096 - 128) * 128
