"""Unit and numerical-parity tests for graph-transformer-sparse-kernels."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest
import scipy.sparse as sp

_LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from graphs import (
    make_citation_sbm_graph,
    make_molecular_3d_graph,
    make_powerlaw_community_graph,
    make_random_er_graph,
)
from hardware_model import (
    B200_SXM,
    H100_SXM5,
    dense_vs_sparse_memory_scaling,
    million_node_hub_imbalance_scaling,
    simulate_coo_atomic_contention,
    simulate_l2_gather_cache,
    simulate_warp_balance_hubsplit,
    simulate_warp_balance_raw_csr,
)
from kernels import (
    FusedGraphTCAttn,
    HubSplitBSRGraphTC,
    csr_sddmm_softmax_spmm_ref,
    csr_spmm_ref,
)
from reordering import analyze_bsr_blocks


@pytest.mark.parametrize(
    "builder",
    [
        lambda: make_powerlaw_community_graph(num_nodes=512, num_communities=16, num_hubs=4, hub_degree=128, seed=1),
        lambda: make_citation_sbm_graph(num_nodes=512, num_communities=16, seed=2),
        lambda: make_molecular_3d_graph(num_nodes=512, atoms_per_molecule=32, seed=3),
        lambda: make_random_er_graph(num_nodes=512, avg_degree=12, seed=4),
    ],
)
def test_exact_fp64_spmm_and_fused_attn_parity(builder):
    spec = builder()
    rng = np.random.default_rng(77)
    x = rng.standard_normal((spec.num_nodes, 24), dtype=np.float64)
    q = rng.standard_normal((spec.num_nodes, 24), dtype=np.float64)
    k = rng.standard_normal((spec.num_nodes, 24), dtype=np.float64)
    v = rng.standard_normal((spec.num_nodes, 24), dtype=np.float64)

    kernel = HubSplitBSRGraphTC.build(spec.csr, density_gate_min_nnz=16, hub_threshold=64, split_chunk_size=32)

    # Disjoint edge partition invariant: bsr_nnz + csr_res.nnz == total nnz
    assert kernel.stats.bsr_nnz + kernel.csr_res.nnz == spec.num_edges

    # Exact SpMM parity
    y_ref = csr_spmm_ref(spec.csr, x)
    y_hs = kernel.spmm(x)
    assert np.max(np.abs(y_ref - y_hs)) < 1e-12

    # Exact Fused SDDMM-Softmax-SpMM parity
    attn_ref = csr_sddmm_softmax_spmm_ref(spec.csr, q, k, v)
    attn_fused = FusedGraphTCAttn(kernel).forward(q, k, v)
    assert np.max(np.abs(attn_ref - attn_fused)) < 1e-12


def test_isolated_nodes_and_non_multiple_of_16_dimensions():
    """Verify exactness when N is not a multiple of 16 and some rows have degree 0."""
    n = 53  # not divisible by 16 or 8
    rows = np.array([0, 0, 1, 2, 17, 17, 17, 52], dtype=np.int32)
    cols = np.array([0, 1, 2, 0, 17, 18, 52, 17], dtype=np.int32)
    vals = np.array([0.5, 1.2, 0.7, 0.9, 1.1, 0.3, 0.8, 0.4], dtype=np.float64)
    csr = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

    rng = np.random.default_rng(99)
    x = rng.standard_normal((n, 16))
    q = rng.standard_normal((n, 16))
    k = rng.standard_normal((n, 16))
    v = rng.standard_normal((n, 16))

    kernel = HubSplitBSRGraphTC.build(csr, density_gate_min_nnz=2, hub_threshold=10, split_chunk_size=2)
    assert np.max(np.abs(csr_spmm_ref(csr, x) - kernel.spmm(x))) < 1e-13
    assert np.max(np.abs(csr_sddmm_softmax_spmm_ref(csr, q, k, v) - FusedGraphTCAttn(kernel).forward(q, k, v))) < 1e-13


def test_hub_split_tile_size_bound():
    spec = make_powerlaw_community_graph(num_nodes=1024, num_communities=32, num_hubs=6, hub_degree=256, seed=11)
    tau = 32
    kernel = HubSplitBSRGraphTC.build(spec.csr, split_chunk_size=tau)
    assert len(kernel.split_tiles) > 0
    for tile in kernel.split_tiles:
        assert 0 < (tile.edge_end - tile.edge_start) <= tau


def test_naive_bsr_falsification_and_reordering_gain():
    spec = make_molecular_3d_graph(num_nodes=1024, atoms_per_molecule=32, seed=21)
    raw_stats = analyze_bsr_blocks(spec.csr, block_r=16, block_c=8, density_gate_min_nnz=16)
    kernel = HubSplitBSRGraphTC.build(spec.csr, block_r=16, block_c=8, density_gate_min_nnz=16)

    # Naive random BSR inflates >6x (actually >50x)
    assert raw_stats.zero_fill_inflation > 6.0
    assert raw_stats.mean_block_density < 0.05

    # Reordered HubSplit-BSR achieves >50% block density & >90% edge coverage
    assert kernel.stats.bsr_kept_density > 0.50
    assert kernel.stats.bsr_edge_coverage > 0.90

    # L2 cache hit rate jumps sharply after reordering
    c_raw = simulate_l2_gather_cache(spec.csr, cache_capacity_nodes=64)
    c_reo = simulate_l2_gather_cache(kernel.a_perm, cache_capacity_nodes=64)
    assert c_reo.hit_rate > c_raw.hit_rate + 0.50


def test_random_er_breaks_at_graceful_fallback():
    spec = make_random_er_graph(num_nodes=1024, avg_degree=12, seed=31)
    kernel = HubSplitBSRGraphTC.build(spec.csr, density_gate_min_nnz=16)
    assert kernel.stats.bsr_blocks_kept == 0
    assert kernel.stats.bsr_edge_coverage == 0.0
    assert kernel.stats.hybrid_storage_entries == spec.num_edges


def test_hardware_crossover_and_memory_wall():
    assert 0.06 < H100_SXM5.bsr_compute_crossover_density < 0.07
    assert abs(B200_SXM.bsr_compute_crossover_density - 0.04) < 1e-9

    mem = {r["num_nodes"]: r for r in dense_vs_sparse_memory_scaling()}
    assert mem[65536]["oom_h100_80gb"] is True
    assert mem[1_000_000]["sparse_graphtc_gb"] < 2.0

    mh = million_node_hub_imbalance_scaling()
    assert mh["makespan_reduction_x"] > 4.0


def test_warp_balance_and_coo_contention():
    spec = make_powerlaw_community_graph(num_nodes=1024, num_communities=32, num_hubs=6, hub_degree=384, seed=41)
    w_raw = simulate_warp_balance_raw_csr(spec.csr, num_warps=256)
    w_hs = simulate_warp_balance_hubsplit(spec.csr, split_chunk_size=32, num_warps=256)
    assert w_hs.warp_efficiency > 3.0 * w_raw.warp_efficiency

    coo = simulate_coo_atomic_contention(spec.csr, warps_in_flight=256)
    assert coo["atomic_serialization_slowdown_x"] > 5.0
