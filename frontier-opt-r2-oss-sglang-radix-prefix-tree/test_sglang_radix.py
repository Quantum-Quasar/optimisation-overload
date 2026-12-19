"""Pytest suite for frontier-opt-r2-oss-sglang-radix-prefix-tree."""

from __future__ import annotations

from sim import RadixCache, build_workloads, prefill_attention_and_proj_flops, run_all_benchmarks, run_policy
from verify import verify_lean_proofs


def test_lean4_proofs_compile_cleanly():
    n_thms = verify_lean_proofs()
    assert n_thms >= 8


def test_radix_edge_split_preserves_tokens_and_kv():
    cache = RadixCache(capacity_tokens=64)
    _, _ = cache.insert((10, 20, 30, 40, 50, 60))
    kv_a, node_a = cache.match_prefix((10, 20, 30, 99, 100))
    assert len(kv_a) == 3
    assert node_a.key == (10, 20, 30)
    assert cache.total_splits == 1
    assert cache.total_size == 6

    # Re-matching original full key still recovers all 6 tokens identically
    kv_full, _ = cache.match_prefix((10, 20, 30, 40, 50, 60))
    assert len(kv_full) == 6
    assert kv_full[:3] == kv_a


def test_lock_ref_prevents_eviction_and_cascades_on_unlock():
    cache = RadixCache(capacity_tokens=20)
    cache.insert((1, 2, 3, 4, 5, 6, 7, 8))
    _, prefix_node = cache.match_prefix((1, 2, 3, 4, 99))
    cache.inc_lock_ref(prefix_node)
    assert cache.protected_size == 4 and cache.evictable_size == 4

    # Attempting to evict 20 tokens can only evict the 4 unlocked leaf tokens
    ev = cache.evict(20)
    assert ev == 4
    assert cache.total_size == 4
    assert cache.protected_size == 4

    cache.dec_lock_ref(prefix_node)
    assert cache.protected_size == 0 and cache.evictable_size == 4
    assert cache.evict(20) == 4
    assert cache.total_size == 0


def test_lru_eviction_order_evicts_oldest_leaf_first():
    cache = RadixCache(capacity_tokens=12)
    cache.insert((1, 2, 3, 4))       # older leaf
    cache.insert((10, 20, 30, 40))   # newer leaf
    # Touch (1,2,3,4) so (10,20,30,40) becomes LRU
    cache.match_prefix((1, 2, 3, 4))
    # Insert 6 new tokens -> needs 2 tokens evicted -> must evict (10,20,30,40)
    cache.insert((50, 51, 52, 53, 54, 55))
    kv1, _ = cache.match_prefix((1, 2, 3, 4))
    kv2, _ = cache.match_prefix((10, 20, 30, 40))
    assert len(kv1) == 4
    assert len(kv2) == 0


def test_quadratic_prefill_flops_strictly_reduced_by_prefix_hit():
    f_no_hit = prefill_attention_and_proj_flops(total_len=2048, prefix_hit_len=0)
    f_half_hit = prefill_attention_and_proj_flops(total_len=2048, prefix_hit_len=1024)
    f_deep_hit = prefill_attention_and_proj_flops(total_len=2048, prefix_hit_len=1920)
    assert f_deep_hit < f_half_hit < f_no_hit
    assert f_no_hit / f_deep_hit > 10.0


def test_radix_lpf_beats_fcfs_and_achieves_5x_plus_flop_reduction():
    results = run_all_benchmarks()
    by_key = {(r.workload_name, r.policy): r for r in results}
    for wl in ("multi_turn_agent", "few_shot_batch", "tree_of_thought"):
        lpf = by_key[(wl, "Radix-LPF")]
        fcfs = by_key[(wl, "Radix-FCFS")]
        assert lpf.prefill_flop_reduction >= 5.0
        assert lpf.prefill_flop_reduction > fcfs.prefill_flop_reduction
        assert lpf.evicted_tokens < fcfs.evicted_tokens


def test_deterministic_execution():
    wls = build_workloads()
    cap, reqs = wls["tree_of_thought"]
    r1 = run_policy("tree_of_thought", cap, reqs, "Radix-LPF")
    r2 = run_policy("tree_of_thought", cap, reqs, "Radix-LPF")
    assert r1 == r2
