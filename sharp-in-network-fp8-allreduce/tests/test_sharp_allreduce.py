"""Unit and numerical-parity tests for `sharp-in-network-fp8-allreduce/`."""

from pathlib import Path
import sys
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

import simulator as sim


def test_sharp_bea_bit_exact_permutation_and_radix_invariance():
    grads = sim.generate_gradient_workload(n_ranks=256, n_elems=128, outlier_sigma=12.0, seed=7)
    rng = np.random.default_rng(99)
    p1 = rng.permutation(256)
    p2 = rng.permutation(256)

    res_r16 = sim.sharp_bea_exact_allreduce(grads, radix=16, output_format="bf16")
    res_r16_p1 = sim.sharp_bea_exact_allreduce(grads, radix=16, order=p1, output_format="bf16")
    res_r4_p2 = sim.sharp_bea_exact_allreduce(grads, radix=4, order=p2, output_format="bf16")

    assert np.array_equal(res_r16.acc_int64, res_r16_p1.acc_int64)
    assert np.array_equal(res_r16.acc_int64, res_r4_p2.acc_int64)
    assert np.array_equal(res_r16.output, res_r16_p1.output)
    assert np.array_equal(res_r16.output, res_r4_p2.output)
    assert not res_r16.overflowed


def test_sharp_bea_certified_error_bound_and_zero_swamping():
    # Adversarial swamping test: 1 rank has +32.0, 255 ranks have +0.01
    n_ranks = 256
    data = np.full((n_ranks, 32), 0.01, dtype=np.float64)
    data[0, :] = 32.0
    exact = np.sum(data, axis=0)  # 34.55

    bea = sim.sharp_bea_exact_allreduce(data, radix=16, output_format="fp64")
    fp8 = sim.naive_fp8_tree_allreduce(data, radix=16)

    assert np.all(np.abs(bea.output - exact) <= bea.theoretical_err_bound + 1e-12)
    assert sim.compute_relative_l2(bea.output, exact) < 1e-4
    # Naive FP8 swamps the 0.01 contributions once partial sum hits 32.0
    assert sim.compute_relative_l2(fp8, exact) > 0.05


def test_f1_and_f2_non_associativity_falsification():
    grads = sim.generate_gradient_workload(n_ranks=512, n_elems=128, outlier_sigma=12.0, seed=42)
    rng = np.random.default_rng(123)
    perm = rng.permutation(512)

    f1_a = sim.naive_fp8_tree_allreduce(grads, radix=16)
    f1_b = sim.naive_fp8_tree_allreduce(grads, radix=16, order=perm)
    f2_a = sim.unaligned_bf16_tree_allreduce(grads, radix=16)
    f2_b = sim.unaligned_bf16_tree_allreduce(grads, radix=16, order=perm)

    assert float(np.max(np.abs(f1_a - f1_b))) > 1.0
    assert float(np.max(np.abs(f2_a - f2_b))) > 0.25


def test_64k_traffic_and_shadow_failover_dominance():
    traffic = sim.compute_wire_traffic_bytes_per_rank(128_000_000)
    assert traffic["reduction_vs_ring_fp8_x"] == pytest.approx(1.939364, rel=1e-4)
    assert traffic["reduction_vs_ring_fp32_x"] == pytest.approx(7.757457, rel=1e-4)

    healthy = sim.compute_healthy_collective_latency_ms(128_000_000)
    assert healthy["sharp_tree_hops"] == 8
    assert healthy["ring_hops"] == 131_070
    assert healthy["speedup_vs_ring_fp8_x"] > 250.0

    failover = sim.simulate_straggler_failover_tail(num_trials=1000, seed=2026)
    assert failover["dual_tree_p99_ms"] < 1.7
    assert failover["p99_speedup_vs_f3_x"] > 7.5
    assert failover["max_speedup_vs_f3_x"] > 200.0


def test_invalid_block_size_raises():
    data = np.zeros((4, 30), dtype=np.float64)
    with pytest.raises(ValueError):
        sim.sharp_bea_exact_allreduce(data, block_size=32)
