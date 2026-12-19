"""Unit and numerical-parity tests for `sparse-landmark-anchor-attention`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    build_block_landmarks,
    evaluate_needle_benchmark,
    verify_cauchy_schwarz_upper_bound,
)


def test_cauchy_schwarz_upper_bound_exact() -> None:
    cs = verify_cauchy_schwarz_upper_bound(seed=17)
    assert cs["min_cauchy_schwarz_slack"] >= -1e-12
    assert cs["full_select_max_err"] < 1e-13


def test_block_landmark_shapes_and_nonneg_radii() -> None:
    rng = np.random.default_rng(3)
    k = rng.standard_normal((1024, 32), dtype=np.float64)
    means, outliers, radii = build_block_landmarks(k, block_size=64)
    assert means.shape == (16, 32)
    assert outliers.shape == (16, 32)
    assert radii.shape == (16,)
    assert np.all(radii > 0.0)


def test_novel_algorithms_exceed_99_5_recall_at_16x_lower_flops() -> None:
    res = evaluate_needle_benchmark(seq_len=16_384, block_size=64, d=64, n_trials=200, seed=42)
    for key in ("alg1", "alg2"):
        assert res[key].flop_reduction >= 16.0
        assert res[key].needle_recall_pct >= 99.5
        assert res[key].mean_output_l2_err < 0.05


def test_mean_pool_only_falsified_by_needle_dilution() -> None:
    res = evaluate_needle_benchmark(seq_len=16_384, block_size=64, d=64, n_trials=100, seed=42)
    assert res["d1"].needle_recall_pct < 60.0
    assert res["alg1"].needle_recall_pct - res["d1"].needle_recall_pct >= 35.0


def test_fixed_stride_falsified_misses_15_of_16_needles() -> None:
    res = evaluate_needle_benchmark(seq_len=16_384, block_size=64, d=64, n_trials=200, seed=42)
    assert res["d2"].needle_recall_pct < 15.0
    assert res["d2"].flop_reduction == 16.0


def test_cauchy_schwarz_pruner_cheaper_than_dual_anchor() -> None:
    res = evaluate_needle_benchmark(seq_len=16_384, block_size=64, d=64, n_trials=50, seed=42)
    assert res["alg2"].flop_reduction > res["alg1"].flop_reduction
