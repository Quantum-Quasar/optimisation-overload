"""Pytest suite for vLLM Chained Block-Hash APC & CoW Paged KV Deduplication."""

from __future__ import annotations

import pathlib
import subprocess

from sim import (
    APCBlockPool,
    hash_block_tokens,
    hash_block_unchained,
    prefill_flops_gflops,
    run_beam_search_benchmark,
    run_multi_tenant_benchmark,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def test_chained_hash_prefix_determinism_and_separation() -> None:
    b0_a = list(range(16))
    b0_b = [99] + list(range(1, 16))
    b1 = [500 + i for i in range(16)]

    # Identical parent + identical tokens -> identical hash
    h_a1 = hash_block_tokens(hash_block_tokens(None, b0_a), b1)
    h_a2 = hash_block_tokens(hash_block_tokens(None, b0_a), b1)
    assert h_a1 == h_a2

    # Different parent + identical tokens -> distinct chained hash, same unchained hash
    h_b = hash_block_tokens(hash_block_tokens(None, b0_b), b1)
    assert h_a1 != h_b
    assert hash_block_unchained(b1) == hash_block_unchained(b1)


def test_cow_isolation_and_refcount_conservation() -> None:
    pool = APCBlockPool(num_blocks=64, block_size=16, enable_caching=True)
    # 1 full block (16) + 4-token partial tail block
    prompt = list(range(20))
    beam0, hits0, _, _ = pool.allocate_prefix(prompt)
    assert hits0 == 0
    assert len(beam0) == 2
    assert beam0[0].ref_cnt == 1
    assert beam0[1].ref_cnt == 1 and beam0[1].is_writable

    beam1 = pool.fork_sequence(beam0, eager_clone=False)
    assert beam0[0] is beam1[0]
    assert beam0[1] is beam1[1]
    assert beam0[1].ref_cnt == 2
    assert not beam0[1].is_writable

    orig_tail_tokens = list(beam0[1].tokens)
    # Mutating beam1 must CoW-allocate a fresh tail block, leaving beam0 untouched
    pool.cow_append_token(beam1, 999)
    assert pool.cow_copies == 1
    assert beam1[1] is not beam0[1]
    assert beam0[1].tokens == orig_tail_tokens
    assert beam1[1].tokens == orig_tail_tokens + [999]
    assert beam0[1].ref_cnt == 1 and beam0[1].is_writable
    assert beam1[1].ref_cnt == 1 and beam1[1].is_writable
    # Shared full prefix block remains deduplicated with ref_cnt == 2
    assert beam0[0] is beam1[0] and beam0[0].ref_cnt == 2


def test_o1_lru_eviction_prefers_unhashed_then_oldest_cached() -> None:
    pool = APCBlockPool(num_blocks=3, block_size=4, enable_caching=True)
    t_a, _, _, _ = pool.allocate_prefix([1, 2, 3, 4])
    t_b, _, _, _ = pool.allocate_prefix([5, 6, 7, 8])
    t_u, _, _, _ = pool.allocate_prefix([9, 10])  # partial -> unhashed

    pool.free_blocks(t_a)
    pool.free_blocks(t_b)
    pool.free_blocks(t_u)

    # First reuse must take unhashed block without evicting cached entries
    t_new1, _, _, _ = pool.allocate_prefix([11, 12])
    assert t_new1[0].block_id == t_u[0].block_id
    assert pool.evictions == 0

    # Second reuse must evict oldest cached block (t_a), preserving t_b
    t_new2, _, _, _ = pool.allocate_prefix([13, 14])
    assert t_new2[0].block_id == t_a[0].block_id
    assert pool.evictions == 1

    # t_b must still hit in APC cache
    t_hit, hits, _, _ = pool.allocate_prefix([5, 6, 7, 8])
    assert hits == 4
    assert t_hit[0].block_id == t_b[0].block_id


def test_multi_tenant_benchmark_gains_and_probe_complexity() -> None:
    res = run_multi_tenant_benchmark()
    apc = res["vllm_apc_block_hash"]
    dense = res["no_apc_dense"]
    trie = res["naive_trie_lookup"]
    unchained = res["unchained_block_hash"]

    assert apc.cache_hit_rate_pct > 80.0
    assert apc.eliminated_prefill_flops_pct > 80.0
    assert apc.mem_dedup_ratio > 2.5
    assert apc.causal_corruptions == 0
    assert dense.cache_hit_rate_pct == 0.0
    assert trie.total_lookup_ops > 15 * apc.total_lookup_ops
    assert unchained.causal_corruptions >= 1


def test_beam_search_benchmark_cow_dedup_and_isolation() -> None:
    res = run_beam_search_benchmark()
    apc = res["vllm_apc_block_hash"]
    eager = res["no_cow_eager_clone"]

    assert apc.mem_dedup_ratio > 6.0
    assert apc.reader_corruptions == 0
    assert apc.cow_copies == 56
    assert apc.eliminated_prefill_flops_pct == 87.5
    assert eager.mem_dedup_ratio == 1.0
    assert apc.peak_physical_blocks < eager.peak_physical_blocks


def test_prefill_flops_monotonic_in_cache_hits() -> None:
    full = prefill_flops_gflops(2048, 0)
    half = prefill_flops_gflops(2048, 1024)
    all_hit = prefill_flops_gflops(2048, 2048)
    assert full > half > all_hit == 0.0


def test_lean4_proofs_compile_cleanly() -> None:
    res = subprocess.run(
        [LEAN_BIN, str(LAB_DIR / "proofs.lean")],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean 4 failed:\n{res.stdout}\n{res.stderr}"
