"""Unit and numerical-parity tests for mixed-precision-hessian-bitalloc."""

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from simulator import (  # noqa: E402
    BIT_CHOICES,
    build_transformer_hessian_workload,
    evaluate_bit_allocation_methods,
    greedy_counterexample_instance,
    hutch_plus_plus_trace,
    hutchinson_gaussian_trace,
    hutchinson_rademacher_trace,
    quantization_mse_factor,
    solve_mckp_bruteforce,
    solve_mckp_exact_dp,
)


def test_rademacher_exact_zero_variance_on_diagonal_hessian():
    diag_vals = np.linspace(1.0, 50.0, 32)
    h_diag = np.diag(diag_vals)
    exact_tr = float(np.sum(diag_vals))
    rng = np.random.default_rng(7)
    rad_est = hutchinson_rademacher_trace(h_diag, n_probes=1, rng=rng)
    assert abs(rad_est - exact_tr) < 1e-12

    gauss_errs = [
        abs(hutchinson_gaussian_trace(h_diag, n_probes=16, rng=rng) - exact_tr) for _ in range(30)
    ]
    assert np.mean(gauss_errs) > 40.0


def test_hutch_plus_plus_beats_plain_hutchinson_on_spiked_hessian():
    rng = np.random.default_rng(2026)
    n = 64
    u, _ = np.linalg.qr(rng.standard_normal((n, 6)))
    eigs = np.array([500.0, 250.0, 120.0, 60.0, 30.0, 15.0])
    h_mat = (u * eigs) @ u.T + 0.2 * np.eye(n)
    exact_tr = float(np.trace(h_mat))

    err_plain = np.mean([abs(hutchinson_rademacher_trace(h_mat, 30, rng) - exact_tr) for _ in range(25)])
    err_hpp = np.mean([abs(hutch_plus_plus_trace(h_mat, 30, rng) - exact_tr) for _ in range(25)])
    assert err_hpp < 0.05 * err_plain


def test_mckp_dp_matches_bruteforce_zero_gap():
    layers = build_transformer_hessian_workload(n_layers=6)
    sizes = [l.size_units for l in layers]
    costs = [[0.5 * l.hessian_trace * quantization_mse_factor(b) for b in BIT_CHOICES] for l in layers]
    budget = sum(sizes) * 4

    dp_cost, dp_bits = solve_mckp_exact_dp(sizes, costs, BIT_CHOICES, budget)
    bf_cost, _ = solve_mckp_bruteforce(sizes, costs, BIT_CHOICES, budget)
    assert abs(dp_cost - bf_cost) < 1e-12
    assert sum(s * b for s, b in zip(sizes, dp_bits)) <= budget


def test_greedy_suboptimality_counterexample():
    g_cost, dp_cost, g_bits, dp_bits = greedy_counterexample_instance()
    assert g_cost == 170.0
    assert dp_cost == 164.0
    assert dp_cost < g_cost
    assert g_bits == [3, 2, 2]
    assert dp_bits == [2, 3, 3]


def test_layer_and_channel_dp_dominate_uniform_4bit():
    layers = build_transformer_hessian_workload(n_layers=12, groups_per_layer=4)
    res = evaluate_bit_allocation_methods(layers, avg_bits=4.0)

    uni_cost, _ = res["uniform_4bit"]
    layer_cost, layer_avg = res["exact_layer_dp"]
    ch_cost, ch_avg = res["exact_channel_dp"]

    assert layer_avg <= 4.0 + 1e-9
    assert ch_avg <= 4.0 + 1e-9
    assert uni_cost / layer_cost > 2.5
    assert layer_cost / ch_cost > 1.9
    assert uni_cost / ch_cost > 5.0


def test_exact_dp_beats_uniform_4bit_even_at_3p5_bits():
    layers = build_transformer_hessian_workload(n_layers=12, groups_per_layer=4)
    uni_4b, _ = evaluate_bit_allocation_methods(layers, avg_bits=4.0)["uniform_4bit"]
    ch_3p5, avg_3p5 = evaluate_bit_allocation_methods(layers, avg_bits=3.5)["exact_channel_dp"]
    assert avg_3p5 <= 3.5 + 1e-9
    assert ch_3p5 < 0.45 * uni_4b
