"""Unit and numerical parity tests for `flex-attention-block-mask-sparsity`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    FlexMaskConfig,
    eval_alg1_dual_stream_bcsr,
    eval_alg2_adaptive_blocksize,
    eval_dead_end_d1_dense,
    eval_dead_end_d2_single_list_partial,
    eval_dead_end_d3_coarse_1024,
    verify_exact_flex_blockmask_parity,
)


def test_exact_fp64_parity_all_four_topologies():
    p = verify_exact_flex_blockmask_parity(seed=17, seq_len=128, head_dim=32, block_size=16)
    assert len(p) == 4
    for err in p.values():
        assert err < 1e-13


def test_causal_64k_compression_and_speedup():
    cfg = FlexMaskConfig("c", topology="causal", seq_len=65536, param=0)
    a1 = eval_alg1_dual_stream_bcsr(cfg, block_size=128)
    d2 = eval_dead_end_d2_single_list_partial(cfg, block_size=128)
    assert a1.flop_savings_pct > 49.8
    assert a1.mask_compression_x > 8000.0
    assert d2.latency_ms / a1.latency_ms > 1.20


def test_sliding_window_w4096_93pct_flop_savings():
    cfg = FlexMaskConfig("sw", topology="sliding_window", seq_len=65536, param=4096)
    a1 = eval_alg1_dual_stream_bcsr(cfg, block_size=128)
    assert a1.flop_savings_pct > 93.0
    assert a1.speedup_vs_dense > 15.0


def test_doc_packed_d512_adaptive_beats_coarse_d3():
    cfg = FlexMaskConfig("doc", topology="doc_packed", seq_len=32768, param=512)
    a2 = eval_alg2_adaptive_blocksize(cfg)
    d3 = eval_dead_end_d3_coarse_1024(cfg)
    assert a2.block_size <= 128
    assert d3.latency_ms / a2.latency_ms >= 2.5


def test_sliding_window_w512_adaptive_beats_coarse_d3():
    cfg = FlexMaskConfig("sw512", topology="sliding_window", seq_len=32768, param=512)
    a2 = eval_alg2_adaptive_blocksize(cfg)
    d3 = eval_dead_end_d3_coarse_1024(cfg)
    assert d3.latency_ms / a2.latency_ms >= 2.5


def test_three_way_tile_partition_conservation():
    cfg = FlexMaskConfig("plm", topology="prefix_lm", seq_len=65536, param=4096)
    a1 = eval_alg1_dual_stream_bcsr(cfg, block_size=128)
    d1 = eval_dead_end_d1_dense(cfg)
    assert a1.empty_tiles + a1.full_tiles + a1.partial_tiles == a1.total_tiles
    assert d1.mask_mem_mb > 4000.0  # 4.29 GB dense mask at 64K
    assert a1.mask_mem_mb < 1.0
