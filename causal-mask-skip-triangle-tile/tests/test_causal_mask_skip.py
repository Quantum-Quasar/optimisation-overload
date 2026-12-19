"""Unit and numerical-parity tests for `causal-mask-skip-triangle-tile`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    eval_dead_end_d2_contiguous_chunks,
    eval_dead_end_d3_uniform_mask_lower,
    eval_dense_compute_then_mask,
    eval_lpt_diagonal_worksteal,
    eval_symmetric_pair_folding,
    run_all_benchmarks,
    verify_exact_causal_tile_skip_parity,
)


def test_exact_fp64_causal_tile_skip_parity() -> None:
    p = verify_exact_causal_tile_skip_parity(seed=101)
    assert p["causal_skip_max_err"] < 1e-13
    assert p["tiles_executed"] == 36.0


def test_symmetric_pair_folding_exact_balance_when_2s_divides_t() -> None:
    # T = 264 = 2 * 132 SMs => every SM gets exact 1 pair of cost (T + 1 + 2*alpha) => imbalance == 1.0!
    m = eval_symmetric_pair_folding(num_tiles_t=264, num_sms=132, alpha_mask=0.15)
    assert abs(m.imbalance_ratio - 1.0) < 1e-12
    assert m.speedup_vs_dense >= 2.25


def test_lpt_handles_ragged_variable_length_batches() -> None:
    # Ragged batch of 4 sequences with T in {16, 64, 128, 256}
    ragged_rows = (
        list(range(1, 17))
        + list(range(1, 65))
        + list(range(1, 129))
        + list(range(1, 257))
    )
    m = eval_lpt_diagonal_worksteal(ragged_rows, num_sms=64, alpha_mask=0.15, num_tiles_t=len(ragged_rows))
    assert m.imbalance_ratio < 1.15


def test_dead_end_d2_contiguous_chunks_nearly_2x_imbalanced() -> None:
    d2 = eval_dead_end_d2_contiguous_chunks(num_tiles_t=1024, num_sms=132)
    assert d2.imbalance_ratio >= 1.90
    assert d2.speedup_vs_dense < 1.25


def test_dead_end_d3_uniform_mask_loses_over_12pct_vs_alg1() -> None:
    d1 = eval_dense_compute_then_mask(1024, 132, alpha_mask=0.15)
    a1 = eval_symmetric_pair_folding(1024, 132, alpha_mask=0.15, dense_makespan=d1.makespan_work_units)
    d3 = eval_dead_end_d3_uniform_mask_lower(1024, 132, alpha_mask=0.15, dense_makespan=d1.makespan_work_units)
    assert a1.speedup_vs_dense / d3.speedup_vs_dense >= 1.13


def test_all_benchmarks_deterministic() -> None:
    assert run_all_benchmarks() == run_all_benchmarks()
