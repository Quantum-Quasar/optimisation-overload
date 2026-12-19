"""Unit and convergence tests for `async-grad-compress-powersgd-v2/`."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulator import (
    WANConfig,
    hybrid_powersgd_v2_topk,
    run_optimization_convergence_benchmark,
    simulate_wan_step_times,
    topk_compress,
)


def test_topk_exact_sparsity_and_energy():
    rng = np.random.default_rng(1)
    M = rng.standard_normal((16, 16))
    S = topk_compress(M, k=10)
    assert np.count_nonzero(S) == 10
    assert np.sum((M - S) ** 2) < np.sum(M ** 2)


def test_hybrid_contraction_beats_powersgd_alone():
    rng = np.random.default_rng(2)
    G = rng.standard_normal((32, 32))
    G[0, 0] += 25.0  # heavy outlier
    Q0, _ = np.linalg.qr(rng.standard_normal((32, 2)), mode="reduced")
    _, _, d_lr, d_res, d_hyb = hybrid_powersgd_v2_topk(G, Q0, rank=2, k=16)
    assert d_res > 0.0
    assert d_hyb > d_lr


def test_ef_conservation_and_f2_stall():
    conv = run_optimization_convergence_benchmark(steps=250, seed=2026)
    assert conv["ef_conservation_max_err"] < 1e-11
    assert conv["f2_vs_a1_loss_ratio"] > 7.5
    assert conv["a1_ef_hybrid_final_loss"] < conv["exact_gd_final_loss"] * 1.05


def test_async_bounded_staleness_converges():
    conv = run_optimization_convergence_benchmark(steps=250, seed=2026)
    assert conv["a2_async_ef_final_loss"] < conv["init_loss"] * 0.01
    assert conv["a2_async_ef_final_loss"] < conv["f2_memoryless_final_loss"] * 0.25


def test_wan_100gbe_step_speedup_and_mfu():
    wan = simulate_wan_step_times(WANConfig())
    assert wan["compression_ratio_x"] > 55.0
    assert wan["f1_mfu"] < 0.08
    assert wan["a2_mfu"] > 0.75
    assert wan["a2_speedup_vs_f1"] > 14.0
