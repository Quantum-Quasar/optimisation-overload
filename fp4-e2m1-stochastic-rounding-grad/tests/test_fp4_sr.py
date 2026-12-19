"""Unit and numerical-parity tests for `fp4-e2m1-stochastic-rounding-grad`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    FP4_E2M1_POS,
    _fp4_e2m1_sr_norm,
    generate_grad_accum_workload,
    run_alg1_block_sr_accum,
    run_alg2_stratified_sr_vr,
    run_all_benchmarks,
    run_d1_block_rtn_deterministic,
    run_d2_pertensor_sr_noblock,
    run_d3_naive_clip99_rtn,
)


def test_fp4_e2m1_grid_exact() -> None:
    expected = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    assert np.array_equal(FP4_E2M1_POS, expected)


def test_sr_unbiasedness_and_exact_quarter_bound() -> None:
    rng = np.random.default_rng(77)
    x = np.full(20000, 2.5, dtype=np.float64)  # exact midpoint of [2.0, 3.0], Delta = 1.0
    u = rng.random(size=x.shape)
    q, delta = _fp4_e2m1_sr_norm(x, u)
    assert abs(float(np.mean(q)) - 2.5) < 0.02
    emp_var = float(np.var(q))
    assert emp_var <= float(np.mean(delta ** 2)) / 4.0 + 0.01


def test_antithetic_sr_variance_reduction() -> None:
    micro_grads, small_mask = generate_grad_accum_workload("bwd_mlp_small_signal_t64", 7241)
    a1 = run_alg1_block_sr_accum(micro_grads, small_mask)
    a2 = run_alg2_stratified_sr_vr(micro_grads, small_mask)
    assert a2.emp_var_per_elem < a1.emp_var_per_elem * 0.05
    assert a2.accum_sqnr_db > a1.accum_sqnr_db + 15.0


def test_rtn_dead_zone_stagnation_falsified() -> None:
    micro_grads, small_mask = generate_grad_accum_workload("bwd_layernorm_spike_t64", 7242)
    a2 = run_alg2_stratified_sr_vr(micro_grads, small_mask)
    d1 = run_d1_block_rtn_deterministic(micro_grads, small_mask)
    assert d1.small_grad_rel_bias > 0.90
    assert a2.small_grad_rel_bias < 0.25


def test_pertensor_sr_outlier_blowup_falsified() -> None:
    micro_grads, small_mask = generate_grad_accum_workload("bwd_moe_router_sparse_t64", 7243)
    a1 = run_alg1_block_sr_accum(micro_grads, small_mask)
    d2 = run_d2_pertensor_sr_noblock(micro_grads, small_mask)
    d3 = run_d3_naive_clip99_rtn(micro_grads, small_mask)
    assert a1.accum_sqnr_db > d2.accum_sqnr_db + 7.0
    assert a1.accum_sqnr_db > d3.accum_sqnr_db + 10.0


def test_deterministic_benchmarks() -> None:
    r1 = run_all_benchmarks()
    r2 = run_all_benchmarks()
    for a, b in zip(r1, r2):
        assert a["alg1"].accum_sqnr_db == b["alg1"].accum_sqnr_db
        assert a["alg2"].accum_sqnr_db == b["alg2"].accum_sqnr_db
