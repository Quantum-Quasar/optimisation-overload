"""Unit and numerical-parity tests for `ring-flash-decoding-split-kv/`."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    IB_NDR_H100,
    NVLINK5_B200,
    compute_local_lse_partial,
    exact_reference_attention,
    finalize_lse,
    fixed_max_unsafe_lse_merge,
    lse_tree_ring_flash_decode,
    merge_lse_exact,
    naive_linear_ring_flash_decode,
    simulate_e2e_decode_step_us,
    simulate_ring_reduction_latency_us,
    simulate_warp_load_balancing,
)


def test_lse_tree_exact_fp64_parity():
    rng = np.random.default_rng(7)
    q = rng.standard_normal((4, 32))
    k = rng.standard_normal((4, 513, 32))
    v = rng.standard_normal((4, 513, 32))
    ref = exact_reference_attention(q, k, v)
    out, rounds = lse_tree_ring_flash_decode(q, k, v, num_ranks=8)
    assert rounds == 3
    assert np.max(np.abs(out - ref)) < 1e-14


def test_lse_tree_handles_empty_chunks_and_non_power_of_two():
    rng = np.random.default_rng(11)
    q = rng.standard_normal((4, 32))
    k = rng.standard_normal((4, 100, 32))
    v = rng.standard_normal((4, 100, 32))
    ref = exact_reference_attention(q, k, v)
    out, rounds = lse_tree_ring_flash_decode(q, k, v, num_ranks=6, chunk_splits=[0, 30, 0, 45, 25, 0])
    assert rounds == 3
    assert np.max(np.abs(out - ref)) < 1e-14


def test_lse_merge_associativity_and_commutativity():
    rng = np.random.default_rng(19)
    q = rng.standard_normal((4, 16))
    k = rng.standard_normal((4, 90, 16)) * 3.0
    v = rng.standard_normal((4, 90, 16))
    p1 = compute_local_lse_partial(q, k[:, :30, :], v[:, :30, :])
    p2 = compute_local_lse_partial(q, k[:, 30:60, :], v[:, 30:60, :])
    p3 = compute_local_lse_partial(q, k[:, 60:, :], v[:, 60:, :])
    left = finalize_lse(merge_lse_exact(merge_lse_exact(p1, p2), p3))
    right = finalize_lse(merge_lse_exact(p1, merge_lse_exact(p2, p3)))
    comm = finalize_lse(merge_lse_exact(p3, merge_lse_exact(p2, p1)))
    assert np.max(np.abs(left - right)) < 1e-14
    assert np.max(np.abs(left - comm)) < 1e-14


def test_fixed_max_unsafe_overflows_under_logit_spikes():
    rng = np.random.default_rng(42)
    q = rng.standard_normal((4, 64))
    k = rng.standard_normal((4, 256, 64))
    v = rng.standard_normal((4, 256, 64))
    k[:, 100, :] = q * 5.0
    unsafe = fixed_max_unsafe_lse_merge(q, k, v, num_ranks=8, use_fp16=True)
    assert not np.all(np.isfinite(unsafe))


def test_tree_reduction_strictly_beats_linear_ring():
    tree = simulate_ring_reduction_latency_us(32, 4, 64, 128, IB_NDR_H100, mode="tree")
    lin = simulate_ring_reduction_latency_us(32, 4, 64, 128, IB_NDR_H100, mode="linear")
    assert tree["rounds"] == 5.0
    assert lin["rounds"] == 31.0
    assert lin["total_us"] / tree["total_us"] > 6.0


def test_warp_steal_eliminates_straggler_imbalance():
    kv = np.array([8192] * 8, dtype=np.int64)
    speeds = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.70, 0.60])
    res = simulate_warp_load_balancing(kv, speeds, num_warps_per_rank=16, micro_tile_tokens=64)
    assert res["steal_imbalance"] < 1.05
    assert res["steal_makespan_us"] < res["static_makespan_us"]
    assert res["makespan_speedup"] > 1.4


def test_e2e_decode_step_improves_on_both_fabrics():
    for spec in (NVLINK5_B200, IB_NDR_H100):
        novel = simulate_e2e_decode_step_us(262144, 32, 4, 64, 8, 128, spec, mode="lse_tree_steal")
        base = simulate_e2e_decode_step_us(262144, 32, 4, 64, 8, 128, spec, mode="linear_ring_static")
        assert novel["total_us"] < base["total_us"]
