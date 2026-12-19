"""Unit and parity tests for warmup-stable-decay-wsd-schedule."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import run_multi_horizon_benchmark


def test_wsd_compute_reuse_exact_accounting():
    res = run_multi_horizon_benchmark(horizons=(200, 400, 800, 1600), dim=128, seed=42)
    assert res["Independent-Cosine-Per-Horizon"].total_compute_steps == 3000
    # 0.80 * 1600 + 0.20 * 3000 = 1280 + 600 = 1880
    assert res["WSD-SqrtDecay-Branch"].total_compute_steps == 1880
    # 0.85 * 1600 + 0.15 * 3000 = 1360 + 450 = 1810
    assert res["WSD-EMA-Hybrid-Cooldown"].total_compute_steps == 1810


def test_wsd_beats_cosine_across_horizons():
    res = run_multi_horizon_benchmark(horizons=(200, 400, 800, 1600), dim=256, seed=42)
    assert res["WSD-SqrtDecay-Branch"].mean_loss_ratio_vs_cosine < 0.95
    assert res["WSD-EMA-Hybrid-Cooldown"].mean_loss_ratio_vs_cosine < 0.92


def test_constant_lr_retains_high_noise_floor():
    res = run_multi_horizon_benchmark(horizons=(200, 400, 800, 1600), dim=256, seed=42)
    assert res["Constant-LR-NoDecay"].mean_loss_ratio_vs_cosine > 1.75


def test_ultrashort_decay_cliff_under_anneals():
    res = run_multi_horizon_benchmark(horizons=(200, 400, 800, 1600), dim=256, seed=42)
    assert res["UltraShort-Decay-Cliff"].mean_loss_ratio_vs_cosine > 1.35


def test_cosine_rewarm_degrades_vs_wsd():
    res = run_multi_horizon_benchmark(horizons=(200, 400, 800, 1600), dim=256, seed=42)
    assert res["Cosine-Rewarm-Continuation"].mean_loss_ratio_vs_cosine > res["WSD-SqrtDecay-Branch"].mean_loss_ratio_vs_cosine


def test_deterministic_reproducibility():
    r1 = run_multi_horizon_benchmark(horizons=(200, 400), dim=64, seed=7)
    r2 = run_multi_horizon_benchmark(horizons=(200, 400), dim=64, seed=7)
    assert r1["WSD-SqrtDecay-Branch"].horizon_losses == r2["WSD-SqrtDecay-Branch"].horizon_losses
