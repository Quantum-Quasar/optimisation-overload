"""Unit and safety-invariant tests for `paged-attention-prefix-radix-gc/`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import PagedRadixPrefixCacheSim, generate_multitenant_prefix_trace


def test_lockfree_ebr_zero_stw_and_zero_uaf():
    trace = generate_multitenant_prefix_trace(num_requests=180, seed=7)
    sim = PagedRadixPrefixCacheSim(total_slabs=36, blocks_per_slab=32, lock_free_ebr=True, enable_compaction=True)
    m = sim.run_trace(trace, "novel")
    assert m.use_after_free_violations == 0
    assert m.block_conservation_ok
    assert m.max_stw_pause_ms == 0.0
    assert m.prefix_hit_rate > 0.60


def test_slab_compaction_strictly_bounds_external_fragmentation():
    trace = generate_multitenant_prefix_trace(num_requests=240, seed=19)
    sim_c = PagedRadixPrefixCacheSim(total_slabs=48, blocks_per_slab=32, enable_compaction=True, compact_alpha=0.75)
    sim_nc = PagedRadixPrefixCacheSim(total_slabs=48, blocks_per_slab=32, enable_compaction=False)
    mc = sim_c.run_trace(trace, "compacted")
    mnc = sim_nc.run_trace(trace, "uncompacted")
    assert mc.external_fragmentation < 0.15
    assert mnc.external_fragmentation > mc.external_fragmentation * 2.5
    assert mc.used_slabs < mnc.used_slabs


def test_stw_global_lock_incurs_large_gc_pauses():
    trace = generate_multitenant_prefix_trace(num_requests=240, seed=42)
    sim = PagedRadixPrefixCacheSim(total_slabs=48, blocks_per_slab=32, lock_free_ebr=False)
    m = sim.run_trace(trace, "stw")
    assert m.max_stw_pause_ms > 4.0
    assert m.p99_gc_pause_ms > 4.0


def test_eager_free_destroys_prefix_reuse():
    trace = generate_multitenant_prefix_trace(num_requests=160, seed=42)
    sim_e = PagedRadixPrefixCacheSim(total_slabs=48, blocks_per_slab=32, enable_prefix_cache=False)
    sim_p = PagedRadixPrefixCacheSim(total_slabs=48, blocks_per_slab=32, enable_prefix_cache=True)
    me = sim_e.run_trace(trace, "eager")
    mp = sim_p.run_trace(trace, "prefix")
    assert me.prefix_hit_rate == 0.0
    assert mp.prefix_hit_rate > 0.65
    assert me.prefill_compute_blocks / mp.prefill_compute_blocks > 2.5


def test_block_conservation_invariant_across_all_modes():
    trace = generate_multitenant_prefix_trace(num_requests=120, seed=99)
    for prefix in (True, False):
        for ebr in (True, False):
            for compact in (True, False):
                sim = PagedRadixPrefixCacheSim(
                    total_slabs=32, blocks_per_slab=32,
                    enable_prefix_cache=prefix, lock_free_ebr=ebr, enable_compaction=compact,
                )
                m = sim.run_trace(trace, "test")
                assert m.block_conservation_ok
                assert m.use_after_free_violations == 0
