"""Unit and numerical-parity tests for sparse-kv-paged-attention-v4."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from src.allocator import (
    BuddySlabKVAllocator,
    FixedPagedKVAllocator,
    simulate_naive_compaction,
    verify_exact_attention_parity,
)
from src.hardware_model import (
    B200_SXM,
    H100_SXM5,
    evaluate_page_table_and_hbm,
    exact_pagesize_opt,
    single_page_burst_efficiency,
)
from src.traces import (
    generate_agentic_tree_trace,
    generate_rag_128k_trace,
    generate_short_chat_trace,
)


def test_fixed_page_internal_fragmentation_exact_bound():
    """Verify W(L, B_p) <= B_p - 1 and L + W = ceil(L/B_p) * B_p across all remainders."""
    for bp in (1, 8, 16, 32, 64, 256):
        for L in (1, 7, 16, 63, 64, 65, 115, 255, 256, 257, 1029):
            alloc = FixedPagedKVAllocator(page_size=bp)
            alloc.allocate_sequence(0, list(range(L)))
            m = alloc.metrics()
            assert m.internal_frag_tokens <= bp - 1
            assert m.total_logical_tokens + m.internal_frag_tokens == m.total_unshared_allocated_tokens
            assert m.total_unshared_allocated_tokens == ((L + bp - 1) // bp) * bp


def test_buddyslab_worst_case_waste_and_9x_reduction():
    """Verify BuddySlab(64,8) never exceeds 7 tokens internal waste (9x lower than Bp=64)."""
    for L in range(1, 300):
        alloc = BuddySlabKVAllocator(b_super=64, b_slab=8)
        alloc.allocate_sequence(0, list(range(L)))
        m = alloc.metrics()
        assert m.internal_frag_tokens <= 7
        assert m.total_logical_tokens + m.internal_frag_tokens == m.total_unshared_allocated_tokens


def test_buddyslab_zero_copy_radix_subslab_sharing():
    """Verify non-aligned shared prefix P=115 gets 112/115 hits (97.39%) via 1 superpage + 6 buddy slabs."""
    prefix = list(range(100, 215))  # 115 tokens
    s0 = prefix + list(range(1000, 1150))
    s1 = prefix + list(range(2000, 2180))

    buddy = BuddySlabKVAllocator(b_super=64, b_slab=8)
    buddy.allocate_sequence(0, s0, shared_prefix_len=0)
    buddy.allocate_sequence(1, s1, shared_prefix_len=115)
    bm = buddy.metrics()
    assert bm.prefix_tokens_hit == 112
    assert math.isclose(bm.prefix_hit_rate_pct, 100.0 * 112 / 115, rel_tol=1e-9)

    # Compare against Fixed(Bp=64) which only hits 64/115 = 55.65%
    fixed64 = FixedPagedKVAllocator(page_size=64)
    fixed64.allocate_sequence(0, s0, shared_prefix_len=0)
    fixed64.allocate_sequence(1, s1, shared_prefix_len=115)
    fm = fixed64.metrics()
    assert fm.prefix_tokens_hit == 64
    assert bm.prefix_hit_rate_pct > fm.prefix_hit_rate_pct + 40.0


@pytest.mark.parametrize("seq_len", [131, 317, 512, 1029])
def test_exact_fp64_attention_parity(seq_len: int):
    """Bit-exact KV gather and <1e-13 FP64 online Softmax parity for BuddySlab(64,8)."""
    res = verify_exact_attention_parity(seq_len=seq_len, head_dim=128, b_super=64, b_slab=8, seed=42 + seq_len)
    assert res["kv_gather_max_err"] == 0.0
    assert res["attn_max_abs_err"] < 1e-13
    assert res["attn_rel_l2_err"] < 1e-13
    assert res["branch_prefix_hits"] == 112.0


def test_am_gm_exact_pagesize_opt_and_two_tier_dominance():
    """Verify AM-GM lower bound holds for all B_p and BuddySlab(64,8) beats it for L=256, 768."""
    for gpu in (H100_SXM5, B200_SXM):
        for L, beta in ((200.0, 0.75), (768.0, 2.0)):
            opt = exact_pagesize_opt(L, gpu, prefix_branch_weight=beta)
            for bp in (1, 2, 4, 8, 16, 32, 64, 128, 256):
                cost_bp = opt.alpha * bp + opt.gamma / bp
                assert cost_bp >= opt.am_gm_floor_cost - 1e-12
                assert cost_bp >= opt.single_tier_opt_cost - 1e-12
            assert opt.buddyslab_beats_am_gm is True
            assert opt.buddyslab_cost < opt.am_gm_floor_cost


def test_subpage_reclamation_eliminates_zombie_pages():
    """Verify BuddySlab(64,8) achieves 0% zombie waste on slab-aligned eviction vs 87.5% on Fixed(Bp=64)."""
    tokens = list(range(256))
    # Keep only 1st 8-token slab in each 64-token superpage (12.5% live, 87.5% evicted)
    mask = np.zeros(256, dtype=np.int8)
    for blk in range(4):
        mask[blk * 64 : blk * 64 + 8] = 1

    fixed64 = FixedPagedKVAllocator(page_size=64)
    fixed64.allocate_sequence(0, tokens)
    fm = fixed64.metrics(keep_masks={0: mask})
    assert fm.reclaimed_physical_tokens == 0
    assert fm.zombie_page_waste_tokens == 224
    assert math.isclose(fm.zombie_page_waste_pct, 87.5, rel_tol=1e-9)

    buddy = BuddySlabKVAllocator(b_super=64, b_slab=8)
    buddy.allocate_sequence(0, tokens)
    bm = buddy.metrics(keep_masks={0: mask})
    assert bm.reclaimed_physical_tokens == 224
    assert bm.zombie_page_waste_tokens == 0
    assert bm.zombie_page_waste_pct == 0.0
    assert math.isclose(bm.effective_sparse_hbm_savings_pct, 87.5, rel_tol=1e-9)


def test_dead_end_bp1_smem_l2_overflow_and_bw_collapse():
    """Dead End 1: Bp=1 overflows SMEM and L2 at B=256, L=128K and collapses HBM3e burst efficiency."""
    lens = [131_072] * 256
    for gpu in (H100_SXM5, B200_SXM):
        m1 = evaluate_page_table_and_hbm(lens, 1, None, gpu)
        mb = evaluate_page_table_and_hbm(lens, 64, 8, gpu)
        assert m1["smem_overflow"] == 1.0
        assert m1["l2_overflow"] == 1.0
        assert m1["effective_bw_pct"] < 20.0
        assert mb["smem_overflow"] == 0.0
        assert mb["l2_overflow"] == 0.0
        assert mb["effective_bw_pct"] > 91.0
        assert single_page_burst_efficiency(1, gpu) <= 0.20


def test_dead_end_bp256_short_chat_and_compaction_stall():
    """Dead Ends 2 & 3: Bp=256 >35% frag on short chat; naive compaction stalls >18 ms on 128K RAG."""
    sc = generate_short_chat_trace()
    f256 = FixedPagedKVAllocator(page_size=256)
    for s in sc.sequences:
        f256.allocate_sequence(s.seq_id, s.tokens, s.shared_prefix_len)
    m256 = f256.metrics()
    assert m256.internal_frag_pct > 35.0
    assert m256.prefix_hit_rate_pct == 0.0

    rg = generate_rag_128k_trace()
    total_toks = sum(rg.lengths)
    comp_h100 = simulate_naive_compaction(total_toks, H100_SXM5.hbm_bw_tbs)
    comp_b200 = simulate_naive_compaction(total_toks, B200_SXM.hbm_bw_tbs)
    assert comp_h100["p99_stall_ms"] > 40.0
    assert comp_b200["p99_stall_ms"] > 18.0
