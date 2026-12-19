"""Unit and numerical parity tests for batch-size-critical-noise-scale."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import estimate_two_scale_gns, quantize_pow2_batch, run_all, run_gns_controller


def test_two_scale_gns_exact_linear_inversion():
    # Exact noiseless recovery: E[||G_B||^2] = G2 + S / B
    true_g2 = 2.5
    true_s = 320.0
    b_small, b_big = 32, 64
    g_small_sq = true_g2 + true_s / b_small
    g_big_sq = true_g2 + true_s / b_big
    s_hat, g2_hat = estimate_two_scale_gns(g_small_sq, g_big_sq, b_small, b_big)
    assert abs(s_hat - true_s) < 1e-11
    assert abs(g2_hat - true_g2) < 1e-11
    assert abs((s_hat / g2_hat) - 128.0) < 1e-11


def test_pow2_batch_quantizer_clamps_bounds():
    assert quantize_pow2_batch(1.0, b_min=16, b_max=2048) == 16
    assert quantize_pow2_batch(99999.0, b_min=16, b_max=2048) == 2048
    assert quantize_pow2_batch(100.0, b_min=16, b_max=2048) == 128


def test_novel_controllers_beat_fixed_midbatch_pareto():
    res = run_all(seed=42)
    mid = res["Fixed-MidBatch-256"]
    assert res["Online-GNS-CritBatch-Controller"].pareto_cost < mid.pareto_cost
    assert res["Pareto-Cost-GNS-Controller"].pareto_cost < mid.pareto_cost


def test_megabatch_crosses_sample_efficiency_cliff():
    res = run_all(seed=42)
    assert res["MegaBatch-Past-Cliff"].total_examples > res["Online-GNS-CritBatch-Controller"].total_examples * 3.0


def test_tinybatch_starves_wallclock_throughput():
    res = run_all(seed=42)
    assert res["TinyBatch-Starved-Throughput"].total_wall_time_s > res["Online-GNS-CritBatch-Controller"].total_wall_time_s * 3.0


def test_unsmoothed_gns_thrashes_vs_ema():
    res = run_all(seed=42)
    assert res["Unsmoothed-SingleStep-GNS"].batch_switches > res["Online-GNS-CritBatch-Controller"].batch_switches * 3


def test_deterministic_reproducibility():
    r1 = run_gns_controller("Online-GNS-CritBatch-Controller", seed=17)
    r2 = run_gns_controller("Online-GNS-CritBatch-Controller", seed=17)
    assert r1.total_examples == r2.total_examples
    assert r1.pareto_cost == r2.pareto_cost
