"""Thorough pytest suite for `speculative-draft-tree-adaptive-depth` (Wave 25)."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    ALPHAS,
    AR_CONFIG,
    BATCH_SIZES,
    DEFAULT_ROOFLINE,
    FIXED_GAMMA5_CONFIG,
    STATIC_WIDE_TREE_CONFIG,
    TreeConfig,
    alpha_to_entropy,
    entropy_to_alpha,
    expected_tokens_per_step,
    run_batch_alpha_grid,
    run_mixed_entropy_trace,
    select_adapt_tree_config,
    step_latency_ms,
    throughput_tok_per_s,
    verify_exact_rejection_sampling,
)


def test_exact_rejection_sampling_zero_loss_tvd() -> None:
    """Exact speculative rejection sampling preserves target distribution to FP64 precision."""
    max_tvd = verify_exact_rejection_sampling(num_trials=200, vocab_size=128, seed=42)
    assert max_tvd < 1e-13


def test_expected_tokens_monotonicity_in_alpha_and_depth() -> None:
    """Expected accepted tokens increase monotonically with alpha and depth gamma."""
    for g in (1, 2, 4, 6):
        cfg = TreeConfig(f"c{g}", gamma=g, fanout=1, total_nodes=g + 1)
        vals = [expected_tokens_per_step(a, cfg) for a in ALPHAS]
        assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))

    for a in ALPHAS:
        vals_d = [
            expected_tokens_per_step(a, TreeConfig(f"c{g}", gamma=g, fanout=1, total_nodes=g + 1))
            for g in range(0, 7)
        ]
        assert all(vals_d[i] < vals_d[i + 1] for i in range(len(vals_d) - 1))


def test_entropy_alpha_roundtrip_monotonicity() -> None:
    """Higher draft entropy maps monotonically to lower expected acceptance rate."""
    entropies = [0.1, 0.5, 1.0, 2.0, 3.5]
    alphas = [entropy_to_alpha(h) for h in entropies]
    assert all(alphas[i] > alphas[i + 1] for i in range(len(alphas) - 1))
    for a in (0.3, 0.5, 0.7, 0.9):
        assert abs(entropy_to_alpha(alpha_to_entropy(a)) - a) < 1e-12


def test_adapt_tree_zero_regression_across_full_grid() -> None:
    """AdaptTree-SpecDec never regresses below AR, Fixed-Depth gamma=5, or Static Wide Tree."""
    grid = run_batch_alpha_grid(BATCH_SIZES, ALPHAS, DEFAULT_ROOFLINE)
    for (b, a), cell in grid.items():
        assert cell.adapt_speedup >= 1.0 - 1e-9, f"Regression at B={b}, alpha={a}"
        assert cell.adapt_tps + 1e-6 >= cell.fixed5_tps
        assert cell.adapt_tps + 1e-6 >= cell.wide_tps


def test_static_wide_tree_high_batch_compute_inversion() -> None:
    """Static Wide Tree (K=32) hits the H100 compute wall and inverts below AR at B>=32."""
    grid = run_batch_alpha_grid(BATCH_SIZES, ALPHAS, DEFAULT_ROOFLINE)
    assert grid[(1, 0.7)].wide_speedup > 3.2
    assert grid[(16, 0.3)].wide_speedup < 1.0
    assert grid[(32, 0.7)].wide_speedup < 0.80
    assert grid[(128, 0.7)].wide_speedup < 0.25


def test_fixed_gamma5_high_batch_inversion_and_adapt_contraction() -> None:
    """Fixed-Depth gamma=5 inverts below AR at high B while AdaptTree contracts cleanly."""
    grid = run_batch_alpha_grid(BATCH_SIZES, ALPHAS, DEFAULT_ROOFLINE)
    assert grid[(64, 0.3)].fixed5_speedup < 0.80
    assert grid[(128, 0.5)].fixed5_speedup < 0.65
    assert grid[(128, 0.7)].fixed5_speedup < 0.95

    cfg_b1 = select_adapt_tree_config(1, alpha_to_entropy(0.7))
    cfg_b128 = select_adapt_tree_config(128, alpha_to_entropy(0.7))
    assert cfg_b1.total_nodes > cfg_b128.total_nodes
    assert cfg_b1.gamma > cfg_b128.gamma


def test_extreme_batch_low_alpha_falls_back_to_ar() -> None:
    """Under extreme compute saturation and very low confidence, AdaptTree falls back to AR (gamma=0)."""
    cfg = select_adapt_tree_config(batch_size=256, entropy=alpha_to_entropy(0.15))
    assert cfg.gamma == 0 and cfg.total_nodes == 1
    tps_ad = throughput_tok_per_s(256, 0.15, cfg)[0]
    tps_ar = throughput_tok_per_s(256, 0.15, AR_CONFIG)[0]
    assert abs(tps_ad - tps_ar) < 1e-9


def test_mixed_entropy_trace_dominance_all_batches() -> None:
    """On bimodal easy/hard token traces, AdaptTree dominates across every batch size B=1..128."""
    mix = run_mixed_entropy_trace(BATCH_SIZES, num_steps=200, seed=42)
    for b in BATCH_SIZES:
        m = mix[b]
        assert m.adapt_speedup >= m.fixed5_speedup
        assert m.adapt_speedup >= m.wide_speedup
        assert m.adapt_speedup >= 1.0
    assert mix[1].mean_tree_nodes > mix[64].mean_tree_nodes > mix[128].mean_tree_nodes
    assert step_latency_ms(128, STATIC_WIDE_TREE_CONFIG) > 4.0 * step_latency_ms(128, FIXED_GAMMA5_CONFIG)
