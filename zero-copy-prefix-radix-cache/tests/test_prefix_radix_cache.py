"""Unit and exact token-prefix parity tests for `zero-copy-prefix-radix-cache`."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from radix_tree import (
    FlatHashPrefixCache,
    GlobalLockRadixCache,
    KVPagePool,
    NoPrefixCache,
    TenantGuardRadixKV,
    causal_kv_digest,
)
from roofline_model import (
    compute_lock_wait_ms,
    compute_prefill_compute_ms,
    page_internal_fragmentation,
)
from simulator import (
    run_main_comparison,
    run_noisy_neighbor_sweep,
    run_page_granularity_sweep,
    run_qps_contention_sweep,
)


def test_cow_split_exact_token_prefix_parity() -> None:
    """Mid-edge Copy-on-Write split preserves exact token prefix & causal KV digest."""
    cache = TenantGuardRadixKV(max_tokens=4096, page_size=32, num_tenants=4, num_shards=4)
    seq_a = tuple(range(100, 300))  # 200 tokens
    seq_b = tuple(range(100, 215)) + tuple(range(9000, 9085))  # Shares 115 tokens (not multiple of 32)
    seq_c = tuple(range(100, 215)) + tuple(range(9000, 9040)) + tuple(range(7000, 7050))  # Shares 155 tokens

    r1 = cache.lookup_and_insert(0, seq_a, step=1)
    assert r1.matched_tokens == 0
    assert r1.parity_ok

    r2 = cache.lookup_and_insert(0, seq_b, step=2)
    assert r2.matched_tokens == 115
    assert r2.cow_splits == 1
    assert r2.parity_ok
    assert r2.zero_copy_reused_pages > 0

    r3 = cache.lookup_and_insert(0, seq_c, step=3)
    assert r3.matched_tokens == 155
    assert r3.parity_ok


def test_tenant_min_quota_isolation_under_noisy_flood() -> None:
    """Noisy neighbor flooding unique tokens cannot evict compliant tenant's min-quota prefix."""
    cache = TenantGuardRadixKV(
        max_tokens=1024,
        page_size=32,
        num_tenants=2,
        num_shards=4,
        min_quota_tokens_per_tenant=256,
    )
    sys_prefix = tuple(range(10, 230))  # 220 tokens (7 pages <= 8-page quota)
    r_init = cache.lookup_and_insert(0, sys_prefix + tuple(range(500, 530)), step=1)
    assert r_init.parity_ok

    # Tenant 1 floods 20 unique 256-token sequences (5120 tokens >> 1024 cache capacity)
    for step in range(2, 22):
        noisy_seq = tuple(100_000 + step * 1000 + i for i in range(256))
        rn = cache.lookup_and_insert(1, noisy_seq, step=step)
        assert rn.parity_ok
        assert rn.victim_evictions == 0

    # Tenant 0's shared system prompt must still hit 100%
    r_check = cache.lookup_and_insert(0, sys_prefix + tuple(range(800, 830)), step=25)
    assert r_check.parity_ok
    assert r_check.matched_tokens == len(sys_prefix)


def test_global_lru_thrashing_evicts_victim_prefix() -> None:
    """Global LRU without tenant quota protection wipes victim tenant's system prompt."""
    cache = GlobalLockRadixCache(max_tokens=1024, page_size=32)
    sys_prefix = tuple(range(10, 230))
    cache.lookup_and_insert(0, sys_prefix + tuple(range(500, 530)), step=1)

    for step in range(2, 12):
        noisy_seq = tuple(100_000 + step * 1000 + i for i in range(256))
        cache.lookup_and_insert(1, noisy_seq, step=step)

    r_check = cache.lookup_and_insert(0, sys_prefix + tuple(range(800, 830)), step=15)
    assert r_check.parity_ok
    assert r_check.matched_tokens == 0


def test_flat_hash_misses_unaligned_partial_prefix() -> None:
    """Flat hash (256-token blocks) misses shared 220-token system prefix when suffix differs."""
    fh = FlatHashPrefixCache(max_tokens=4096, page_size=32, flat_block_size=256)
    tg = TenantGuardRadixKV(max_tokens=4096, page_size=32, num_tenants=2, num_shards=4)

    shared = tuple(range(1, 221))  # 220 < 256
    s1 = shared + tuple(range(1000, 1200))
    s2 = shared + tuple(range(2000, 2200))

    fh.lookup_and_insert(0, s1, step=1)
    r_fh = fh.lookup_and_insert(0, s2, step=2)

    tg.lookup_and_insert(0, s1, step=1)
    r_tg = tg.lookup_and_insert(0, s2, step=2)

    assert r_fh.parity_ok and r_tg.parity_ok
    assert r_fh.matched_tokens == 0
    assert r_tg.matched_tokens == 220


def test_page_internal_fragmentation_bounds() -> None:
    """Internal fragmentation waste is always in [0, P - 1] and aligns L + waste to P."""
    for p in (16, 32, 64, 128, 256):
        for length in (1, 15, 16, 17, 110, 220, 255, 256, 257, 540):
            w = page_internal_fragmentation(length, p)
            assert 0 <= w <= p - 1
            assert (length + w) % p == 0


def test_roofline_and_lock_contention_monotonicity() -> None:
    """Higher hit rate strictly reduces compute TTFT; sharding prevents lock saturation."""
    t_miss = compute_prefill_compute_ms(540, 0, page_size=32)
    t_hit = compute_prefill_compute_ms(540, 420, page_size=32)
    assert t_hit < t_miss * 0.4

    w_global, rho_g, sat_g = compute_lock_wait_ms(
        qps=260.0, num_shards=1, critical_section_ms=4.3, write_fraction=1.0, lock_free_reads=False
    )
    w_shard, rho_s, sat_s = compute_lock_wait_ms(
        qps=260.0, num_shards=16, critical_section_ms=0.75, write_fraction=0.4, lock_free_reads=True
    )
    assert sat_g and rho_g > 1.0 and w_global >= 500.0
    assert not sat_s and rho_s < 0.05 and w_shard < 1.0


def test_end_to_end_sweeps_parity_and_dominance() -> None:
    """All end-to-end sweeps maintain 0 parity mismatches and TenantGuard dominance."""
    main = run_main_comparison()
    for res in main.values():
        assert res.parity_mismatches == 0
    assert main["tenant_guard_radix_kv"].speedup_vs_no_cache > 3.0
    assert main["tenant_guard_radix_kv"].victim_evictions == 0

    psweep = run_page_granularity_sweep()
    assert psweep[32].compliant_mean_ttft_ms < psweep[16].compliant_mean_ttft_ms
    assert psweep[32].compliant_mean_ttft_ms < psweep[256].compliant_mean_ttft_ms
    assert psweep[256].fragmentation_pct > 25.0

    nnsweep = run_noisy_neighbor_sweep(noisy_fractions=(0.0, 0.30, 0.75))
    assert nnsweep[0.75]["global_lock_radix_lru"].sys_prompt_survival_rate < 0.50
    assert nnsweep[0.75]["tenant_guard_radix_kv"].sys_prompt_survival_rate == 1.0

    qsweep = run_qps_contention_sweep(qps_levels=(50, 180, 260))
    assert qsweep[180]["global_lock_radix_lru"].speedup_vs_no_cache < 1.0
    assert qsweep[260]["global_lock_radix_lru"].lock_saturated
    assert not qsweep[260]["tenant_guard_radix_kv"].lock_saturated
